import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from models.encoders import BoxEncoder, ContainerEncoder
from models.decoders import PositionDecoder, SelectionDecoder, OrientationDecoder

class PolicyNetwork(nn.Module):
    def __init__(self,
                 box_d_model=128, box_n_head=4, box_num_encoder_layers=2,
                 cont_original_dim_l=100, cont_original_dim_w=100, 
                 cont_patch_size_l=5, cont_patch_size_w=5,         
                 cont_feature_dim=7, cont_d_model=128, cont_n_head=4,
                 cont_num_encoder_layers=2,
                 pos_d_model=128, pos_n_head=8, pos_num_decoder_layers=2,
                 sel_d_model=128, sel_n_head=8, sel_num_decoder_layers=2,
                 orient_d_model=128, orient_n_head=8, orient_num_decoder_layers=2,
                 dim_feedforward=512, dropout=0.1):
        super(PolicyNetwork, self).__init__()
        self.patch_size_l = cont_patch_size_l
        self.patch_size_w = cont_patch_size_w
        self.num_patches_l = cont_original_dim_l // cont_patch_size_l
        self.num_patches_w = cont_original_dim_w // cont_patch_size_w

        # --- Instantiate Encoders ---
        self.box_encoder = BoxEncoder(
            d_model=box_d_model, n_head=box_n_head,
            num_encoder_layers=box_num_encoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout
        )
        
        self.container_encoder = ContainerEncoder(
            original_dim_l=cont_original_dim_l, original_dim_w=cont_original_dim_w,
            patch_size_l=cont_patch_size_l, patch_size_w=cont_patch_size_w,
            feature_dim=cont_feature_dim, d_model=cont_d_model, n_head=cont_n_head,
            num_encoder_layers=cont_num_encoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout
        )

        # --- Instantiate Decoders ---
        self.position_decoder = PositionDecoder(
            d_model=pos_d_model, n_head=pos_n_head,
            num_layers=pos_num_decoder_layers, dim_feedforward=dim_feedforward, dropout=dropout
        )
        self.selection_decoder = SelectionDecoder(
            d_model=sel_d_model, n_head=sel_n_head,
            num_layers=sel_num_decoder_layers, dim_feedforward=dim_feedforward, dropout=dropout
        )
        self.orientation_decoder = OrientationDecoder( 
            d_model=orient_d_model, n_head=orient_n_head,
            num_layers=orient_num_decoder_layers, dim_feedforward=dim_feedforward, dropout=dropout
        )

        # --- Initialize Weights ---
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, original_container_state, unpacked_box_state,
                action_mask=None, forced_actions=None, deterministic_selection=False, num_active_bins=None,
                pre_bin_mask=None, pre_box_mask=None, pre_orient_mask=None, valid_lw_mask=None):
        
        B = original_container_state.shape[0]
        device = original_container_state.device
        L, W = original_container_state.shape[2], original_container_state.shape[3]
        num_boxes = unpacked_box_state.shape[1]
        num_orient = 2

        # =====================================================================
        # PHASE 1: ENCODING
        # =====================================================================
        box_encoding = self.box_encoder(unpacked_box_state)

        # MASK-AWARE ARGMAX: compute which pixels have at least one valid box placement
        # This is passed to the encoder so the patch representative is always a placeable coord.
        valid_mask = None
        if valid_lw_mask is not None:
            # Training mode: caller already computed the full valid map (K, L, W) per step
            vm = valid_lw_mask  # (B, K, L, W)
            valid_mask = vm.view(vm.shape[0] * vm.shape[1], vm.shape[2], vm.shape[3]).to(device)
        elif action_mask is not None:
            if action_mask.dim() == 6:
                # Inference standard: (B, Boxes, Orient, K, L, W)
                vm = action_mask.any(dim=1).any(dim=1) # -> (B, K, L, W)
                valid_mask = vm.view(vm.shape[0] * vm.shape[1], vm.shape[2], vm.shape[3]).to(device)
            elif action_mask.dim() == 5:
                # Inference flattened: (B, box*2, K, L, W)
                vm = action_mask.any(dim=1)  # (B, K, L, W)
                valid_mask = vm.view(vm.shape[0] * vm.shape[1], vm.shape[2], vm.shape[3]).to(device)

        bin_summary_tokens, patch_sequence, ij_global = self.container_encoder(
            original_container_state, valid_mask=valid_mask
        )

        forced_bin, forced_pos, forced_box, forced_orient = None, None, None, None
        if forced_actions is not None:
            if len(forced_actions) == 4:
                forced_bin, forced_pos, forced_box, forced_orient = forced_actions
            else:
                forced_pos, forced_box, forced_orient = forced_actions

        # =====================================================================
        # PHASE 2: ACTION DECODING
        # =====================================================================

        # --- STEP 1: Select Bin (a_c) ---
        bin_mask = pre_bin_mask
        action_mask_gpu = None
        if action_mask is not None:
            if action_mask.dim() == 6:
                # Standard 6D (B, Box, Orient, Bin, L, W) -> Flatten 50x2 to 100
                B_m, Box_m, Orient_m, Bin_m, L_m, W_m = action_mask.shape
                action_mask_5d = action_mask.view(B_m, Box_m * Orient_m, Bin_m, L_m, W_m)
                bin_mask = action_mask_5d.any(dim=1).any(dim=-1).any(dim=-1).to(device)
                action_mask_gpu = action_mask_5d.to(device)
            elif action_mask.dim() == 5:
                # DirectML optimized 5D (B, Box*Orient, Bin, L, W)
                action_mask_gpu = action_mask.to(device)
                if bin_mask is None:
                    bin_mask = action_mask_gpu.any(dim=1).any(dim=-1).any(dim=-1)
            elif action_mask.dim() == 4:
                # Training mode (Sliced 4D mask: B, Bins, L, W)
                action_mask_gpu = action_mask.to(device)
                if bin_mask is None:
                    bin_mask = action_mask_gpu.any(dim=-1).any(dim=-1)

        # Evers Baseline: Auto-Pilot Bin Selection
        if forced_bin is not None:
            chosen_bin_idx = forced_bin
        else:
            # Find the first bin that has any valid moves
            if bin_mask is not None:
                # argmax returns the first index where bin_mask is True (1.0)
                chosen_bin_idx = torch.argmax(bin_mask.float(), dim=1)
            else:
                chosen_bin_idx = torch.zeros(B, dtype=torch.long, device=device)

        # --- THE SPEED HACK: Scatter-free slice data to ONLY the chosen bin ---
        b_idx = torch.arange(B, device=device)
        num_bins = patch_sequence.shape[1]
        bin_one_hot = (torch.arange(num_bins, device=device) == chosen_bin_idx.unsqueeze(-1)).float()
        sliced_patch_sequence = (patch_sequence * bin_one_hot.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        sliced_ij_global = ij_global[b_idx, chosen_bin_idx, :, :]           

        # --- STEP 2: Select Position Patch (a_p) ---
        pos_mask = None
        if action_mask_gpu is not None:
            if action_mask_gpu.dim() == 5:
                # Inference: (B, Boxes*Orients, Bins, L, W)
                mask_for_bin = action_mask_gpu[b_idx, :, chosen_bin_idx, :, :]
                valid_lw = mask_for_bin.any(dim=1) 
            else:
                # Training: Mask is already sliced to (B, Bins, L, W)
                valid_lw = action_mask_gpu[b_idx, chosen_bin_idx, :, :]
            
            valid_patches = valid_lw.view(B, self.num_patches_l, self.patch_size_l, self.num_patches_w, self.patch_size_w)
            valid_patches = valid_patches.any(dim=2).any(dim=3) 
            pos_mask = valid_patches.view(B, -1) 

        chosen_pos_idx, log_prob_pos, position_embedding, pos_probs = self.position_decoder(
            sliced_patch_sequence=sliced_patch_sequence,
            box_encoding=box_encoding,
            pos_mask=pos_mask,
            forced_pos_idx=forced_pos,
            deterministic=deterministic_selection
        )

        chosen_pos_coord = sliced_ij_global[b_idx, chosen_pos_idx].long()

        # --- STEP 3: Select Box (a_s) ---
        box_mask = pre_box_mask
        
        # If we have a mask (either 5D from inference or pre-calculated from training),
        # we must ensure the box_encoding matches its size.
        if action_mask_gpu is not None:
            if action_mask_gpu.dim() == 5:
                # Inference Mode
                chosen_l = chosen_pos_coord[:, 1]
                chosen_w = chosen_pos_coord[:, 2]
                mask_for_coord_flat = action_mask_gpu[b_idx, :, chosen_bin_idx, chosen_l, chosen_w]
                num_boxes_in_mask = mask_for_coord_flat.shape[1] // num_orient
                mask_for_coord = mask_for_coord_flat.view(B, num_boxes_in_mask, num_orient)
                box_mask = mask_for_coord.any(dim=2) 
            else:
                # Training Mode (box_mask is already pre_box_mask)
                num_boxes_in_mask = box_mask.shape[1]
        else:
            # No mask, use all 50 slots
            num_boxes_in_mask = num_boxes

        # SLICE BRAIN TO MATCH MASK:
        # This prevents the "49 vs 50" crash when boxes are packed.
        box_encoding_sliced = box_encoding[:, :num_boxes_in_mask, :]
        unpacked_box_state_sliced = unpacked_box_state[:, :num_boxes_in_mask, :]

        chosen_box_idx, log_prob_box, box_orientation_embedding, box_probs = self.selection_decoder(
            box_encoding=box_encoding_sliced,
            position_embedding=position_embedding,
            unpacked_box_state=unpacked_box_state_sliced,
            box_mask=box_mask,
            forced_box_idx=forced_box,
            deterministic=deterministic_selection
        )

        # --- STEP 4: Select Orientation (a_o) ---
        orient_mask = pre_orient_mask
        if action_mask_gpu is not None and action_mask_gpu.dim() == 5:
            orient_mask = mask_for_coord[b_idx, chosen_box_idx, :] 
        
        chosen_orient_idx, log_prob_orient, orient_probs = self.orientation_decoder(
            box_orientation_embedding=box_orientation_embedding,
            position_embedding=position_embedding,
            orient_mask=orient_mask,
            forced_orient_idx=forced_orient,
            deterministic=deterministic_selection
        )

        return (chosen_pos_idx, chosen_box_idx, chosen_orient_idx, chosen_pos_coord), \
               (log_prob_pos, log_prob_box, log_prob_orient), \
               (pos_probs, box_probs, orient_probs)
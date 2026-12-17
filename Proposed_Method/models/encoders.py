import torch
import torch.nn as nn
import math

class BoxEncoder(nn.Module):
    def __init__(self, d_model=128, n_head=4, num_encoder_layers=2, dim_feedforward=512, dropout=0.1, max_families=5):
        super(BoxEncoder, self).__init__()
        self.d_model = d_model
        self.max_families = max_families
        self.embed_l = nn.Linear(1, d_model)
        self.embed_w = nn.Linear(1, d_model)
        self.embed_h = nn.Linear(1, d_model)
        self.embed_weight = nn.Linear(1, d_model)
        
        # DirectML scatter-free embedding: using Linear layer instead of nn.Embedding
        self.embed_family = nn.Linear(max_families, d_model, bias=False)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='relu' 
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

    def forward(self, unpacked_box_state):
        import torch.nn.functional as F
        l_embed = self.embed_l(unpacked_box_state[..., 0].unsqueeze(-1))
        w_embed = self.embed_w(unpacked_box_state[..., 1].unsqueeze(-1))
        h_embed = self.embed_h(unpacked_box_state[..., 2].unsqueeze(-1))
        weight_embed = self.embed_weight(unpacked_box_state[..., 3].unsqueeze(-1))
        
        family_idx = unpacked_box_state[..., 4].long()
        # DirectML scatter-free embedding extraction (bypassing F.one_hot scatter bug)
        classes = torch.arange(self.max_families, device=family_idx.device)
        family_one_hot = (family_idx.unsqueeze(-1) == classes).float()
        
        family_embed = self.embed_family(family_one_hot)
        
        stacked_embeddings = torch.stack([l_embed, w_embed, h_embed, weight_embed, family_embed], dim=2)
        avg_embeddings = torch.mean(stacked_embeddings, dim=2)
        box_encoding = self.transformer_encoder(avg_embeddings)
        return box_encoding


class FixedPositionalEncoding(nn.Module):
    def __init__(self, d_model, num_patches_l, num_patches_w):
        super(FixedPositionalEncoding, self).__init__()
        self.d_model = d_model
        pe_l_part = torch.zeros(num_patches_l, d_model)
        pe_w_part = torch.zeros(num_patches_w, d_model)

        position_l = torch.arange(0, num_patches_l, dtype=torch.float).unsqueeze(1)
        position_w = torch.arange(0, num_patches_w, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe_l_part[:, 0::2] = torch.sin(position_l * div_term)
        pe_l_part[:, 1::2] = torch.cos(position_l * div_term)[:, :pe_l_part[:, 1::2].size(1)] if d_model % 2 != 0 else torch.cos(position_l * div_term)
        pe_w_part[:, 0::2] = torch.sin(position_w * div_term)
        pe_w_part[:, 1::2] = torch.cos(position_w * div_term)[:, :pe_w_part[:, 1::2].size(1)] if d_model % 2 != 0 else torch.cos(position_w * div_term)

        combined_pe = pe_l_part.unsqueeze(1) + pe_w_part.unsqueeze(0) 
        flat_pe = combined_pe.view(-1, d_model).unsqueeze(0) 
        self.register_buffer('pe', flat_pe, persistent=False)

    def forward(self):
        return self.pe

class ContainerEncoder(nn.Module):
    def __init__(self, original_dim_l, original_dim_w, patch_size_l=5, patch_size_w=5,
                 feature_dim=7, d_model=128, n_head=4, num_encoder_layers=2,
                 dim_feedforward=512, dropout=0.1):
        super(ContainerEncoder, self).__init__()
        self.patch_size_l = patch_size_l
        self.patch_size_w = patch_size_w
        self.feature_dim = feature_dim
        self.d_model = d_model

        self.num_patches_l = original_dim_l // patch_size_l
        self.num_patches_w = original_dim_w // patch_size_w
        self.max_families = 5

        # Feature Embeddings
        self.embed_patch = nn.Linear(feature_dim, d_model)
        self.embed_mk = nn.Linear(self.max_families, d_model)
        self.embed_gk = nn.Linear(3, d_model)
        
        # Bin Summary Projection
        self.project_bin_summary = nn.Linear(d_model * 3, d_model)
        
        self.positional_encoding = FixedPositionalEncoding(d_model, self.num_patches_l, self.num_patches_w)

        # We encode the BINS themselves to let the network understand global state
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.bin_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def _downsample(self, container_state, valid_mask=None):
        # [Intact from your original code - DirectML optimized]
        B, K, L, W, F = container_state.shape
        num_patches_l, num_patches_w = self.num_patches_l, self.num_patches_w

        state_BK = container_state.view(B * K, L, W, F)
        patches = state_BK.view(B * K, num_patches_l, self.patch_size_l, num_patches_w, self.patch_size_w, F)
        patches = patches.permute(0, 1, 3, 2, 4, 5) 

        products = patches[..., 1] * patches[..., 2]
        products_flat = products.reshape(B * K, num_patches_l, num_patches_w, -1)

        # MASK-AWARE ARGMAX: suppress invalid pixels (no box fits) before selecting representative
        # valid_mask is (B*K, L, W), True where at least one box/orientation can be placed
        if valid_mask is not None:
            vm = valid_mask.view(B * K, num_patches_l, self.patch_size_l, num_patches_w, self.patch_size_w)
            vm = vm.permute(0, 1, 3, 2, 4)  # (BK, NPL, NPW, pl, pw)
            vm_flat = vm.reshape(B * K, num_patches_l, num_patches_w, -1)  # (BK, NPL, NPW, pl*pw)
            # Only mask where the patch HAS valid pixels; if patch is completely dead, keep original scores
            patch_has_valid = vm_flat.any(dim=-1, keepdim=True)  # (BK, NPL, NPW, 1)
            masked_products = torch.where(vm_flat, products_flat,
                                          torch.full_like(products_flat, -1e9))
            products_flat = torch.where(patch_has_valid, masked_products, products_flat)

        flat_idx = torch.argmax(products_flat, dim=-1)
        i_patch = torch.div(flat_idx, self.patch_size_w, rounding_mode='trunc')
        j_patch = flat_idx % self.patch_size_w

        i_base = torch.arange(num_patches_l, device=container_state.device).view(1, num_patches_l, 1)
        j_base = torch.arange(num_patches_w, device=container_state.device).view(1, 1, num_patches_w)
        i_global_BK = i_base * self.patch_size_l + i_patch
        j_global_BK = j_base * self.patch_size_w + j_patch

        bk_idx = torch.arange(B * K, device=container_state.device).view(B * K, 1, 1).expand_as(i_global_BK)
        features_BK = state_BK[bk_idx, i_global_BK, j_global_BK, :]

        features_reshaped = features_BK.view(B, K, num_patches_l, num_patches_w, F)
        i_global = i_global_BK.view(B, K, num_patches_l, num_patches_w)
        j_global = j_global_BK.view(B, K, num_patches_l, num_patches_w)
        k_idx = torch.arange(K, device=container_state.device).view(1, K, 1, 1).expand(B, K, num_patches_l, num_patches_w)

        k_flat = k_idx.reshape(B, K, -1)
        i_flat = i_global.reshape(B, K, -1)
        j_flat = j_global.reshape(B, K, -1)
        ij_global = torch.stack([k_flat, i_flat, j_flat], dim=-1) # (B, K, num_patches, 3)

        return features_reshaped, ij_global

    def forward(self, container_state, mk_state, gk_state, valid_mask=None):
        # 1. Downsample to patches
        downsampled_features, ij_global = self._downsample(container_state, valid_mask=valid_mask) # (B, K, NPL, NPW, F)
        B, K, NPL, NPW, _ = downsampled_features.shape

        # 2. Embed Spatial Patches
        patch_embeds = self.embed_patch(downsampled_features) # (B, K, NPL, NPW, d_model)
        
        # 3. Create Global Bin Summaries (The Speed Hack)
        spatial_summary = patch_embeds.mean(dim=(2, 3)) # (B, K, d_model)
        mk_embed = self.embed_mk(mk_state) # (B, K, d_model)
        gk_embed = self.embed_gk(gk_state) # (B, K, d_model)

        bin_summary_tokens = self.project_bin_summary(torch.cat([spatial_summary, mk_embed, gk_embed], dim=-1))
        
        # Let bins "attend" to each other so the network understands global family distribution
        bin_summary_tokens = self.bin_transformer(bin_summary_tokens) # (B, K, d_model)

        # 4. Prepare spatial patches and INJECT global bin context
        # This ensures every "pixel" the agent looks at knows the bin's Family and CoG status.
        patch_sequence = patch_embeds.view(B, K, NPL * NPW, self.d_model)
        pos_enc = self.positional_encoding() # (1, NPL*NPW, d_model)
        
        # Add Positional Encoding + Global Bin Summary (Families/CoG) to every patch
        # bin_summary_tokens is (B, K, d_model) -> unsqueeze to (B, K, 1, d_model) for broadcasting
        patch_sequence = patch_sequence + pos_enc.unsqueeze(1) + bin_summary_tokens.unsqueeze(2)

        return bin_summary_tokens, patch_sequence, ij_global
import torch
import torch.nn as nn
from torch.distributions import Categorical

def get_box_orientations_vectorized(box_dims_batch):
    l, w, h = box_dims_batch[:, 0:1], box_dims_batch[:, 1:2], box_dims_batch[:, 2:3]
    return torch.cat([torch.cat([l, w, h], dim=1).unsqueeze(1), torch.cat([w, l, h], dim=1).unsqueeze(1)], dim=1)

# Container Selection Decoder (a_c)
class ContainerDecoder(nn.Module):
    def __init__(self, d_model=128, n_head=4, num_layers=1, dim_feedforward=512, dropout=0.1):
        super(ContainerDecoder, self).__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_logits = nn.Linear(d_model, 1)

    def forward(self, bin_summary_tokens, box_encoding, bin_mask=None, forced_bin_idx=None, deterministic=False):
        # Query the bins using the overall inventory state
        global_box_context = box_encoding.mean(dim=1, keepdim=True) # (B, 1, d_model)
        
        out = self.transformer(tgt=bin_summary_tokens, memory=global_box_context)
        logits = self.fc_logits(out).squeeze(-1) # (B, K)

        if bin_mask is not None:
            logits = torch.where(bin_mask.to(logits.device), logits, torch.tensor(-1e9, device=logits.device))

        probs = torch.softmax(logits, dim=-1)

        if forced_bin_idx is not None:
            chosen_bin = forced_bin_idx.long().to(probs.device)
        elif deterministic:
            chosen_bin = torch.argmax(probs, dim=1)
        else:
            chosen_bin = Categorical(probs=probs).sample()

        # Scatter-free log_prob calculation for DirectML
        safe_probs = torch.clamp(probs, min=1e-9)
        log_probs_all = torch.log(safe_probs)
        chosen_one_hot = (torch.arange(probs.shape[-1], device=probs.device) == chosen_bin.unsqueeze(-1)).float()
        log_prob = (log_probs_all * chosen_one_hot).sum(dim=-1)

        return chosen_bin, log_prob, probs


class PositionDecoder(nn.Module):
    def __init__(self, d_model=128, n_head=8, num_layers=2, dim_feedforward=512, dropout=0.1):
        super(PositionDecoder, self).__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_logits = nn.Linear(d_model, 1)

    def forward(self, sliced_patch_sequence, box_encoding, pos_mask=None, forced_pos_idx=None, deterministic=False):
        # Input is ONLY the 400 patches of the chosen bin!
        out = self.transformer(tgt=sliced_patch_sequence, memory=box_encoding)
        logits = self.fc_logits(out).squeeze(-1) # (B, 400)

        if pos_mask is not None:
            logits = torch.where(pos_mask.to(logits.device), logits, torch.tensor(-1e9, device=logits.device))

        probs = torch.softmax(logits, dim=-1)

        if forced_pos_idx is not None:
            chosen_pos = forced_pos_idx.long().to(probs.device)
        elif deterministic:
            chosen_pos = torch.argmax(probs, dim=1)
        else:
            chosen_pos = Categorical(probs=probs).sample()

        # Scatter-free log_prob calculation for DirectML
        safe_probs = torch.clamp(probs, min=1e-9)
        log_probs_all = torch.log(safe_probs)
        chosen_one_hot = (torch.arange(probs.shape[-1], device=probs.device) == chosen_pos.unsqueeze(-1)).float()
        log_prob = (log_probs_all * chosen_one_hot).sum(dim=-1)
        
        # DirectML scatter-free embedding extraction
        seq_len = sliced_patch_sequence.shape[1]
        pos_one_hot = (torch.arange(seq_len, device=chosen_pos.device) == chosen_pos.unsqueeze(-1)).float()
        pos_embedding = (sliced_patch_sequence * pos_one_hot.unsqueeze(-1)).sum(dim=1)

        return chosen_pos, log_prob, pos_embedding, probs


class SelectionDecoder(nn.Module): 
    def __init__(self, d_model=128, n_head=8, num_layers=2, dim_feedforward=512, dropout=0.1):
        super(SelectionDecoder, self).__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_logits = nn.Linear(d_model, 1)
        
        self.embed_dim = nn.Linear(3, d_model)

    def forward(self, box_encoding, position_embedding, unpacked_box_state, box_mask=None, forced_box_idx=None, deterministic=False):
        out = self.transformer(tgt=box_encoding, memory=position_embedding.unsqueeze(1))
        logits = self.fc_logits(out).squeeze(-1)
        
        if box_mask is not None:
            logits = torch.where(box_mask.to(logits.device), logits, torch.tensor(-1e9, device=logits.device))

        probs = torch.softmax(logits, dim=-1)

        if forced_box_idx is not None:
            chosen_box = forced_box_idx.long().to(probs.device)
        elif deterministic:
            chosen_box = torch.argmax(probs, dim=1)
        else:
            chosen_box = Categorical(probs=probs).sample()

        # Scatter-free log_prob calculation for DirectML
        safe_probs = torch.clamp(probs, min=1e-9)
        log_probs_all = torch.log(safe_probs)
        chosen_one_hot = (torch.arange(probs.shape[-1], device=probs.device) == chosen_box.unsqueeze(-1)).float()
        log_prob = (log_probs_all * chosen_one_hot).sum(dim=-1)

        # Get orientation embedding
        seq_len = unpacked_box_state.shape[1]
        box_one_hot = (torch.arange(seq_len, device=chosen_box.device) == chosen_box.unsqueeze(-1)).float()
        selected_box_dims = (unpacked_box_state * box_one_hot.unsqueeze(-1)).sum(dim=1)
        all_orients = get_box_orientations_vectorized(selected_box_dims[:, :3]) # (B, 2, 3)
        box_orientation_embedding = self.embed_dim(all_orients) # (B, 2, d_model)

        return chosen_box, log_prob, box_orientation_embedding, probs


class OrientationDecoder(nn.Module): 
    def __init__(self, d_model=128, n_head=8, num_layers=2, dim_feedforward=512, dropout=0.1):
        super(OrientationDecoder, self).__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_logits = nn.Linear(d_model, 1)

    def forward(self, box_orientation_embedding, position_embedding, orient_mask=None, forced_orient_idx=None, deterministic=False):
        out = self.transformer(tgt=box_orientation_embedding, memory=position_embedding.unsqueeze(1))
        logits = self.fc_logits(out).squeeze(-1)

        if orient_mask is not None:
            logits = torch.where(orient_mask.to(logits.device), logits, torch.tensor(-1e9, device=logits.device))

        probs = torch.softmax(logits, dim=-1)

        if forced_orient_idx is not None:
            chosen_orient = forced_orient_idx.long().to(probs.device)
        elif deterministic:
            chosen_orient = torch.argmax(probs, dim=1)
        else:
            chosen_orient = Categorical(probs=probs).sample()

        # Scatter-free log_prob calculation for DirectML
        safe_probs = torch.clamp(probs, min=1e-9)
        log_probs_all = torch.log(safe_probs)
        chosen_one_hot = (torch.arange(probs.shape[-1], device=probs.device) == chosen_orient.unsqueeze(-1)).float()
        log_prob = (log_probs_all * chosen_one_hot).sum(dim=-1)
        return chosen_orient, log_prob, probs
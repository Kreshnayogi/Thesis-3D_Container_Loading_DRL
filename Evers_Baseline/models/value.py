import torch
import torch.nn as nn
from models.encoders import BoxEncoder, ContainerEncoder

class ValueNetwork(nn.Module):
    def __init__(self,
        box_d_model: int = 128, box_n_head: int = 4, box_num_encoder_layers: int = 2,
        cont_original_dim_l: int = 100, cont_original_dim_w: int = 100, # Updated to l
        cont_patch_size_l: int = 5,  cont_patch_size_w: int = 5,        # Updated to l
        cont_feature_dim: int = 7,    cont_d_model: int = 128,
        cont_n_head: int = 4,         cont_num_encoder_layers: int = 2,
        dec_d_model: int = 128, dec_n_head: int = 8, dec_num_layers: int = 1,
        dim_feedforward: int = 512, dropout: float = 0.1,
    ):
        super(ValueNetwork, self).__init__()

        self.box_encoder = BoxEncoder(
            d_model=box_d_model, n_head=box_n_head,
            num_encoder_layers=box_num_encoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
        )

        self.container_encoder = ContainerEncoder(
            original_dim_l=cont_original_dim_l, original_dim_w=cont_original_dim_w,
            patch_size_l=cont_patch_size_l, patch_size_w=cont_patch_size_w,
            feature_dim=cont_feature_dim, d_model=cont_d_model, n_head=cont_n_head,
            num_encoder_layers=cont_num_encoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
        )

        self.value_token = nn.Parameter(torch.zeros(1, 1, dec_d_model))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dec_d_model, nhead=dec_n_head, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_num_layers)

        self.mlp_head = nn.Sequential(
            nn.Linear(dec_d_model, dec_d_model // 2),
            nn.ReLU(),
            nn.Linear(dec_d_model // 2, 1)
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, container_state, box_state, num_active_bins=None):
        B = container_state.size(0)
        
        box_tokens = self.box_encoder(box_state) # (B, num_boxes, d_model)
        
        # THE SPEED HACK: Value net only needs the Bin Summaries, not the patches!
        # Evers Baseline: spatial only, no mk/gk passed in
        bin_summary_tokens, _, _ = self.container_encoder(container_state) 

        # Memory is incredibly small: 50 boxes + 10 bin summaries = 60 tokens total.
        memory = torch.cat([box_tokens, bin_summary_tokens], dim=1) 

        query = self.value_token.expand(B, -1, -1)
        dec_output = self.decoder(query, memory)
        value = self.mlp_head(dec_output.squeeze(1)).squeeze(-1)
        
        return value.view(-1)
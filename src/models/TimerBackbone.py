"""Timer backbone adapted from THUML's official implementation.

Source: https://github.com/thuml/Large-Time-Series-Model
Upstream license: MIT (see THIRD_PARTY_NOTICES.md).
"""

import torch
from torch import nn

from layers.Embed import PatchEmbedding
from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.patch_embedding = PatchEmbedding(
            configs.d_model,
            configs.patch_len,
            configs.patch_len,
            0,
            configs.dropout,
        )
        self.decoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            True,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=True,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        self.proj = nn.Linear(configs.d_model, configs.patch_len, bias=True)

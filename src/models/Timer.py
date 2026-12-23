"""Official-architecture Timer forecaster adapter model.

Adapted from https://github.com/thuml/Large-Time-Series-Model (MIT).
"""

import torch
from torch import nn

from models import TimerBackbone


class Model(nn.Module):
    """Timer decoder-only, channel-independent forecasting architecture."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.patch_len = configs.patch_len
        self.output_attention = configs.output_attention
        self.backbone = TimerBackbone.Model(configs)

        # Preserve the official public layer names for checkpoints and observers.
        self.decoder = self.backbone.decoder
        self.proj = self.backbone.proj
        self.enc_embedding = self.backbone.patch_embedding

    def forecast(self, x_enc):
        batch_size, _, num_channels = x_enc.shape
        means = x_enc.mean(1, keepdim=True).detach()
        normalized = x_enc - means
        stdev = torch.sqrt(
            torch.var(normalized, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        normalized = normalized / stdev

        embedded, _ = self.enc_embedding(normalized.permute(0, 2, 1))
        decoded, attentions = self.decoder(embedded)
        decoded = self.proj(decoded)
        decoded = decoded.reshape(batch_size, num_channels, -1).transpose(1, 2)
        decoded = decoded * stdev + means
        if self.output_attention:
            return decoded, attentions
        return decoded

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.task_name != "forecast":
            raise NotImplementedError("This integration currently supports Timer forecasting only.")
        return self.forecast(x_enc)

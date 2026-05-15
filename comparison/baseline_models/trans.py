import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class IntervalTransformer(nn.Module):
    def __init__(
        self,
        n_features,
        window_size,
        d_model=128,
        n_heads=8,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max(window_size + 1, 32))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )
        with torch.no_grad():
            self.head[-1].bias[0] = -1.0
            self.head[-1].bias[1] = 1.0

    def forward(self, x):
        h = self.input_proj(x)
        h = self.pos_encoder(h)
        h = self.encoder(h)
        h = self.norm(h)
        out = self.head(h.mean(dim=1))
        lower = torch.minimum(out[:, 0], out[:, 1])
        upper = torch.maximum(out[:, 0], out[:, 1])
        return torch.stack([lower, upper], dim=1)

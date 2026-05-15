from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from KAN import KAN  # noqa: E402
from mamba_ssm import Mamba  # noqa: E402


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model: int, time_dim: int):
        super().__init__()
        self.proj = nn.Linear(time_dim, d_model, bias=False)

    def forward(self, x_mark: torch.Tensor) -> torch.Tensor:
        return self.proj(x_mark)


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(self.token_conv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.token_conv(x.permute(0, 2, 1)).transpose(1, 2)


class Frets(nn.Module):
    def __init__(self, embed_size=64, hidden_size=64, enc_in=1, seq_len=12):
        super().__init__()
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.feature_size = enc_in
        self.seq_len = seq_len
        self.channel_independence = 0
        self.sparsity_threshold = 0.01
        self.scale = 0.02
        self.embeddings = nn.Parameter(torch.randn(1, self.embed_size))
        self.r1 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.i1 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.rb1 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.ib1 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.r2 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.i2 = nn.Parameter(self.scale * torch.randn(self.embed_size, self.embed_size))
        self.rb2 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.ib2 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.fc = nn.Sequential(
            nn.Linear(self.seq_len * self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
        )

    def token_emb(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = x.unsqueeze(3)
        return x * self.embeddings

    def fre_mlp(self, x, r, i, rb, ib):
        o1_real = F.relu(
            torch.einsum("bijd,dd->bijd", x.real, r)
            - torch.einsum("bijd,dd->bijd", x.imag, i)
            + rb
        )
        o1_imag = F.relu(
            torch.einsum("bijd,dd->bijd", x.imag, r)
            + torch.einsum("bijd,dd->bijd", x.real, i)
            + ib
        )
        y = torch.stack([o1_real, o1_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        return torch.view_as_complex(y)

    def mlp_temporal(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.fft.rfft(x, dim=2, norm="ortho")
        y = self.fre_mlp(x, self.r2, self.i2, self.rb2, self.ib2)
        return torch.fft.irfft(y, n=self.seq_len, dim=2, norm="ortho")

    def mlp_channel(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1, 3)
        x = torch.fft.rfft(x, dim=2, norm="ortho")
        y = self.fre_mlp(x, self.r1, self.i1, self.rb1, self.ib1)
        x = torch.fft.irfft(y, n=self.feature_size, dim=2, norm="ortho")
        return x.permute(0, 2, 1, 3)

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        b, _, n = x_enc.shape
        x = self.token_emb(x_enc)
        bias = x
        if self.channel_independence == 0:
            x = self.mlp_channel(x)
        x = self.mlp_temporal(x)
        x = x + bias
        return self.fc(x.reshape(b, n, -1)).squeeze(1)


class KANFusion(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.kan = KAN([d_model * 2, d_model, d_model])

    def forward(self, h_m: torch.Tensor, h_f: torch.Tensor) -> torch.Tensor:
        return self.kan(torch.cat([h_m, h_f], dim=-1))


class SEAttentionSequenceEncoder(nn.Module):
    def __init__(self, n_features: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, n_features // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, n_features, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(x.transpose(1, 2)).squeeze(-1)
        weights = self.mlp(pooled).unsqueeze(1)
        return x * weights


class SelfAttentionSequenceEncoder(nn.Module):
    def __init__(self, n_features: int, num_heads: int = 1):
        super().__init__()
        self.norm = nn.LayerNorm(n_features)
        self.attn = nn.MultiheadAttention(embed_dim=n_features, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        out, _ = self.attn(normed, normed, normed, need_weights=False)
        return x + out


class ChannelSpatialAttentionSequenceEncoder(nn.Module):
    def __init__(self, n_features: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, n_features // reduction)
        self.channel_mlp = nn.Sequential(
            nn.Linear(n_features, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, n_features, bias=False),
        )
        self.spatial_conv = nn.Conv1d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = x.mean(dim=1)
        max_pool = x.max(dim=1).values
        channel_attn = torch.sigmoid(self.channel_mlp(avg_pool) + self.channel_mlp(max_pool)).unsqueeze(1)
        x = x * channel_attn

        avg_spatial = x.mean(dim=2, keepdim=True)
        max_spatial = x.max(dim=2, keepdim=True).values
        spatial_input = torch.cat([avg_spatial, max_spatial], dim=2).transpose(1, 2)
        spatial_attn = torch.sigmoid(self.spatial_conv(spatial_input)).transpose(1, 2)
        return x * spatial_attn


class ARMVectorProjector(nn.Module):
    def __init__(self, seq_len: int, n_features: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(seq_len * n_features, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.proj(seq.reshape(seq.shape[0], -1))


def build_arm_replacement(arm_variant: str, n_features: int) -> nn.Module:
    if arm_variant == "se":
        return SEAttentionSequenceEncoder(n_features=n_features)
    if arm_variant == "self_attention":
        return SelfAttentionSequenceEncoder(n_features=n_features, num_heads=1)
    if arm_variant == "channel_spatial":
        return ChannelSpatialAttentionSequenceEncoder(n_features=n_features)
    raise ValueError(f"Unknown arm_variant: {arm_variant}")


class ProposedARM(nn.Module):
    def __init__(
        self,
        n_features: int,
        seq_len: int = 12,
        time_dim: int = 4,
        d_model: int = 128,
        d_state: int = 16,
        frets_embed_size: int = 64,
        frets_hidden_size: int = 64,
        target_idx: int = -1,
        dropout: float = 0.1,
        arm_variant: str = "se",
    ):
        super().__init__()
        self.target_idx = target_idx
        self.arm_variant = arm_variant
        self.arm_encoder = build_arm_replacement(arm_variant=arm_variant, n_features=n_features)
        self.arm_to_vec = ARMVectorProjector(seq_len=seq_len, n_features=n_features, d_model=d_model)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

        self.value_embedding = TokenEmbedding(n_features, d_model)
        self.time_embedding = TimeFeatureEmbedding(d_model, time_dim)
        self.input_norm = nn.LayerNorm(d_model)

        self.mamba1 = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1, use_fast_path=False)
        self.mamba2 = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1, use_fast_path=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.frets = Frets(embed_size=frets_embed_size, hidden_size=frets_hidden_size, enc_in=1, seq_len=seq_len)
        self.frets_proj = nn.Linear(frets_hidden_size, d_model)
        self.fusion = KANFusion(d_model)
        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 2)
        nn.init.constant_(self.fc2.bias[0], -1.0)
        nn.init.constant_(self.fc2.bias[1], 1.0)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor | None = None) -> torch.Tensor:
        raw_x = x
        arm_seq = self.arm_encoder(raw_x)

        x = self.value_embedding(arm_seq)
        if x_mark is not None:
            x = x + self.time_embedding(x_mark)
        x = self.input_norm(x)

        residual = x
        x = self.norm1(x)
        x = self.mamba1(x)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.mamba2(x)
        x = self.dropout(x)
        x = x + residual

        h_m = x[:, -1, :]
        h_arm = self.arm_to_vec(arm_seq)
        gate = self.gate(torch.cat([h_m, h_arm], dim=-1))
        h_m = h_m + gate * h_arm

        target_seq = raw_x[:, :, -1:] if self.target_idx == -1 else raw_x[:, :, self.target_idx:self.target_idx + 1]
        h_f = self.frets_proj(self.frets(target_seq))

        x = self.fusion(h_m, h_f)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        lower, upper = x[:, 0], x[:, 1]
        mask = upper < lower
        lower[mask], upper[mask] = upper[mask], lower[mask]
        return torch.stack([lower, upper], dim=1)

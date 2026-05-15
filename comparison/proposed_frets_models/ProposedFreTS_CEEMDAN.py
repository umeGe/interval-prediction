from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PyEMD import CEEMDAN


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


class AmbientRepresentationModule(nn.Module):
    def __init__(self, window_size: int, input_size: int, dim: int = 1, use_activate: bool = True):
        super().__init__()
        self.dim = dim
        self.use_activate = use_activate
        self.weight = nn.Parameter(torch.zeros(window_size, input_size))
        nn.init.uniform_(self.weight, a=0.01, b=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_activate:
            x = torch.relu(x)
        out = x * self.weight
        if self.dim != -1:
            out = out.softmax(dim=self.dim)
        return out


class ARMSequenceEncoder(nn.Module):
    def __init__(self, seq_len: int, n_features: int):
        super().__init__()
        self.arm_t = AmbientRepresentationModule(seq_len, n_features, dim=1, use_activate=True)
        self.arm_f = AmbientRepresentationModule(seq_len, n_features, dim=2, use_activate=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_t = self.arm_t(x)
        out_f = self.arm_f(x)
        return (x + out_t + out_f) / 3.0


class ARMVectorProjector(nn.Module):
    def __init__(self, seq_len: int, n_features: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(seq_len * n_features, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, arm_seq: torch.Tensor) -> torch.Tensor:
        return self.proj(arm_seq.reshape(arm_seq.shape[0], -1))


class KANFusion(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.kan = KAN([d_model * 2, d_model, d_model])

    def forward(self, h_m: torch.Tensor, h_f: torch.Tensor) -> torch.Tensor:
        return self.kan(torch.cat([h_m, h_f], dim=-1))


class CEEMDANEncoder(nn.Module):
    def __init__(self, seq_len: int, hidden_size: int, max_imfs: int = 4, trials: int = 20, epsilon: float = 0.05):
        super().__init__()
        self.seq_len = seq_len
        self.max_imfs = max_imfs
        self.engine = CEEMDAN(trials=trials, epsilon=epsilon, parallel=False)
        self.proj = nn.Sequential(
            nn.Linear(seq_len * (max_imfs + 1), hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        batch = x.squeeze(-1).detach().cpu().numpy()
        feature_rows = []
        for series in batch:
            imfs = self.engine.ceemdan(series.astype(np.float64), max_imf=self.max_imfs)
            if imfs.ndim == 1:
                imfs = imfs[np.newaxis, :]
            imfs = imfs[: self.max_imfs]
            padded_imfs = np.zeros((self.max_imfs, self.seq_len), dtype=np.float32)
            cols = min(imfs.shape[1], self.seq_len)
            padded_imfs[: imfs.shape[0], :cols] = imfs[:, :cols].astype(np.float32)
            residual = series.astype(np.float32) - padded_imfs.sum(axis=0)
            feature_rows.append(np.concatenate([padded_imfs.reshape(-1), residual], axis=0))
        features = torch.from_numpy(np.stack(feature_rows, axis=0)).to(device=device, dtype=x.dtype)
        return self.proj(features)


class ProposedFreTS_CEEMDAN(nn.Module):
    def __init__(
        self,
        n_features: int,
        seq_len: int = 12,
        time_dim: int = 4,
        d_model: int = 128,
        d_state: int = 16,
        frets_hidden_size: int = 64,
        target_idx: int = -1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.target_idx = target_idx
        self.arm_encoder = ARMSequenceEncoder(seq_len=seq_len, n_features=n_features)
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

        self.frets_replacement = CEEMDANEncoder(seq_len=seq_len, hidden_size=frets_hidden_size)
        self.frets_proj = nn.Linear(frets_hidden_size, d_model)
        self.fusion = KANFusion(d_model)
        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 2)
        nn.init.constant_(self.fc2.bias[0], -1.0)
        nn.init.constant_(self.fc2.bias[1], 1.0)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor | None = None, frets_hidden: torch.Tensor | None = None) -> torch.Tensor:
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

        if frets_hidden is None:
            target_seq = raw_x[:, :, -1:] if self.target_idx == -1 else raw_x[:, :, self.target_idx:self.target_idx + 1]
            frets_hidden = self.frets_replacement(target_seq)
        h_f = self.frets_proj(frets_hidden)

        x = self.fusion(h_m, h_f)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        lower = torch.minimum(x[:, 0], x[:, 1])
        upper = torch.maximum(x[:, 0], x[:, 1])
        return torch.stack([lower, upper], dim=1)

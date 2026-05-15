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
        o1_real = F.relu(torch.einsum("bijd,dd->bijd", x.real, r) - torch.einsum("bijd,dd->bijd", x.imag, i) + rb)
        o1_imag = F.relu(torch.einsum("bijd,dd->bijd", x.imag, r) + torch.einsum("bijd,dd->bijd", x.real, i) + ib)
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
    def __init__(self, seq_len: int, n_features: int, use_concat_reduce: bool):
        super().__init__()
        self.arm_t = AmbientRepresentationModule(seq_len, n_features, dim=1, use_activate=True)
        self.arm_f = AmbientRepresentationModule(seq_len, n_features, dim=2, use_activate=True)
        self.use_concat_reduce = use_concat_reduce
        self.reduce = nn.Linear(n_features * 3, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_t = self.arm_t(x)
        out_f = self.arm_f(x)
        if self.use_concat_reduce:
            return self.reduce(torch.cat([x, x * out_t, x * out_f], dim=-1))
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


class ProposedModuleAblation(nn.Module):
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
        module_variant: str = "mamba",
    ):
        super().__init__()
        if module_variant not in {"mamba", "mamba_frets", "mamba_arm_concat", "mamba_arm_means"}:
            raise ValueError(f"Unknown module_variant: {module_variant}")
        self.target_idx = target_idx
        self.module_variant = module_variant
        self.use_frets = module_variant == "mamba_frets"
        self.use_arm = module_variant in {"mamba_arm_concat", "mamba_arm_means"}

        if self.use_arm:
            self.arm_encoder = ARMSequenceEncoder(seq_len=seq_len, n_features=n_features, use_concat_reduce=module_variant == "mamba_arm_concat")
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

        if self.use_frets:
            self.frets = Frets(embed_size=frets_embed_size, hidden_size=frets_hidden_size, enc_in=1, seq_len=seq_len)
            self.frets_proj = nn.Linear(frets_hidden_size, d_model)
            self.fusion = KANFusion(d_model)

        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 2)
        nn.init.constant_(self.fc2.bias[0], -1.0)
        nn.init.constant_(self.fc2.bias[1], 1.0)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor | None = None) -> torch.Tensor:
        raw_x = x
        mamba_input = self.arm_encoder(raw_x) if self.use_arm else raw_x
        x = self.value_embedding(mamba_input)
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
        if self.use_arm:
            h_arm = self.arm_to_vec(mamba_input)
            gate = self.gate(torch.cat([h_m, h_arm], dim=-1))
            h_m = h_m + gate * h_arm

        if self.use_frets:
            target_seq = raw_x[:, :, -1:] if self.target_idx == -1 else raw_x[:, :, self.target_idx:self.target_idx + 1]
            h_f = self.frets_proj(self.frets(target_seq))
            h_m = self.fusion(h_m, h_f)

        x = torch.relu(self.fc1(h_m))
        x = self.fc2(x)
        lower, upper = x[:, 0], x[:, 1]
        mask = upper < lower
        lower[mask], upper[mask] = upper[mask], lower[mask]
        return torch.stack([lower, upper], dim=1)

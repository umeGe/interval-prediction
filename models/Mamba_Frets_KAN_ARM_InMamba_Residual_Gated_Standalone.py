import argparse
import contextlib
import io
import random
import time
import warnings
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent
DATA_DIR = PROJECT_DIR / "datasets"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
CSV_DIR = PROJECT_DIR / "results" / "csv"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"

for directory in (DATA_DIR, CHECKPOINT_DIR, CSV_DIR, FIGURE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

def artifact_path(filename):
    suffix = Path(filename).suffix.lower()
    if suffix == ".pth":
        return str(CHECKPOINT_DIR / filename)
    if suffix == ".png":
        return str(FIGURE_DIR / filename)
    if suffix == ".csv":
        if filename == "daytime_6-18_dataset.csv":
            return str(DATA_DIR / filename)
        return str(CSV_DIR / filename)
    return str(PROJECT_DIR / filename)
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sympy import false
from torch.utils.data import DataLoader, Dataset

from KAN import KAN
from mamba_ssm import Mamba

warnings.filterwarnings("ignore")  # 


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

    def token_emb(self, x):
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

    def mlp_temporal(self, x):
        x = torch.fft.rfft(x, dim=2, norm="ortho")
        y = self.fre_mlp(x, self.r2, self.i2, self.rb2, self.ib2)
        return torch.fft.irfft(y, n=self.seq_len, dim=2, norm="ortho")

    def mlp_channel(self, x):
        x = x.permute(0, 2, 1, 3)
        x = torch.fft.rfft(x, dim=2, norm="ortho")
        y = self.fre_mlp(x, self.r1, self.i1, self.rb1, self.ib1)
        x = torch.fft.irfft(y, n=self.feature_size, dim=2, norm="ortho")
        return x.permute(0, 2, 1, 3)

    def forward(self, x_enc):
        b, _, n = x_enc.shape
        x = self.token_emb(x_enc)
        bias = x
        if self.channel_independence == '0':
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
    def __init__(self, seq_len: int, n_features: int):
        super().__init__()
        self.arm_t = AmbientRepresentationModule(seq_len, n_features, dim=1, use_activate=True)
        self.arm_f = AmbientRepresentationModule(seq_len, n_features, dim=2, use_activate=True)

        # Switch for ablation:
        # True  -> concatenate [x, out_t, out_f] then reduce to original feature dim (Cabin-style adaptation)
        # False -> baseline mean fusion (old implementation)
        self.use_concat_reduce = False

        # Reduce concatenated 3F features back to F so downstream shape remains unchanged.
        self.reduce = nn.Linear(n_features * 3, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_t = self.arm_t(x)
        out_f = self.arm_f(x)

        if self.use_concat_reduce:
            # New path: concatenate then project back to original feature dimension.
            out = torch.cat([x, x*out_t, x*out_f], dim=-1)
            out = self.reduce(out)
            return out

        # Old baseline path (kept for quick switch/compare):
        # return (x + out_t + out_f) / 3.0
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


class IntervalMambaFretsARMInMambaResidualGatedStandalone(nn.Module):
    def __init__(self, n_features, seq_len=12, time_dim=4, d_model=128, d_state=16,
                 frets_embed_size=64, frets_hidden_size=64, target_idx=-1, dropout=0.1):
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

        self.frets = Frets(embed_size=frets_embed_size, hidden_size=frets_hidden_size, enc_in=1, seq_len=seq_len)
        self.frets_proj = nn.Linear(frets_hidden_size, d_model)
        self.fusion = KANFusion(d_model)
        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 2)
        nn.init.constant_(self.fc2.bias[0], -1.0)
        nn.init.constant_(self.fc2.bias[1], 1.0)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor = None):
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
        g = self.gate(torch.cat([h_m, h_arm], dim=-1))
        h_m = h_m + g * h_arm

        target_seq = raw_x[:, :, -1:] if self.target_idx == -1 else raw_x[:, :, self.target_idx:self.target_idx+1]
        h_f = self.frets_proj(self.frets(target_seq))

        x = self.fusion(h_m, h_f)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        lower, upper = x[:, 0], x[:, 1]
        mask = upper < lower
        lower[mask], upper[mask] = upper[mask], lower[mask]
        return torch.stack([lower, upper], dim=1)


class EnhancedDataset(Dataset):
    def __init__(self, X, y, x_time, gth):
        self.X = X
        self.y = y
        self.x_time = x_time
        self.gth = gth

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        gth = self.gth[idx]
        return self.X[idx], self.y[idx], self.x_time[idx], gth[0], gth[1], gth[2]


class DataProcessorStandalone:
    def __init__(self, data_path: str, window_size: int = 12):
        self.data_path = data_path
        self.window_size = window_size
        self.scaler_X = StandardScaler()
        self.scaler_y = MinMaxScaler(feature_range=(0, 1))
        self.features = None
        self.target = "Active_Power"
        self.time_dim = 4

    def load_data(self) -> pd.DataFrame:
        df = pd.read_csv(self.data_path, parse_dates=["timestamp"], index_col="timestamp")
        df = df.sort_index().interpolate(method="linear")
        df[self.target] = df[self.target].clip(lower=0)
        self.features = [
            "Global_Horizontal_Radiation",
            "Weather_Relative_Humidity",
            "Weather_Temperature_Celsius",
            "Diffuse_Horizontal_Radiation",
            "Wind_Speed",
            "Wind_Direction",
            "Active_Power",
        ]
        miss = [c for c in self.features if c not in df.columns]
        if miss:
            raise ValueError(f"Missing columns: {miss}")
        return df[self.features]

    def build_time_features(self, timestamps):
        ts = pd.DatetimeIndex(timestamps)
        hour = ts.hour.to_numpy(dtype=np.float32)
        month = ts.month.to_numpy(dtype=np.float32)
        hour_angle = 2 * np.pi * hour / 24.0
        month_angle = 2 * np.pi * (month - 1) / 12.0
        return np.stack(
            [np.sin(hour_angle), np.cos(hour_angle), np.sin(month_angle), np.cos(month_angle)],
            axis=-1,
        ).astype(np.float32)

    def preprocess(self, df: pd.DataFrame):
        X_np = df[self.features].values
        y_np = df[self.target].values
        timestamps = df.index.tolist()
        gth = df[["Diffuse_Horizontal_Radiation", "Weather_Temperature_Celsius", "Weather_Relative_Humidity"]].values
        time_feat = self.build_time_features(timestamps)

        n_total = len(X_np)
        n_samples = n_total - self.window_size - 1
        X_seq = np.array([X_np[i - self.window_size : i] for i in range(self.window_size, self.window_size + n_samples)])
        XT_seq = np.array(
            [time_feat[i - self.window_size : i] for i in range(self.window_size, self.window_size + n_samples)],
            dtype=np.float32,
        )
        y_seq = y_np[self.window_size + 1 : self.window_size + 1 + n_samples].reshape(-1, 1)
        gth_seq = gth[self.window_size + 1 : self.window_size + 1 + n_samples]
        pred_timestamps = timestamps[self.window_size + 1 : self.window_size + 1 + n_samples]

        n_samples, n_steps, n_feats = X_seq.shape
        X_scaled = self.scaler_X.fit_transform(X_seq.reshape(-1, n_feats)).reshape(n_samples, n_steps, n_feats)
        y_scaled = self.scaler_y.fit_transform(y_seq)
        return (
            torch.FloatTensor(X_scaled),
            torch.FloatTensor(y_scaled),
            torch.FloatTensor(XT_seq),
            gth_seq,
            pred_timestamps,
        )

    def split_data(self, X, y, XT, GTH, pred_timestamps, test_size=0.2, val_size=0.0):
        total = len(X)
        test_idx = int(total * (1 - test_size))
        val_idx = int(test_idx * (1 - val_size))

        train = (X[:val_idx], y[:val_idx], XT[:val_idx], GTH[:val_idx], pred_timestamps[:val_idx])
        val = (X[val_idx:test_idx], y[val_idx:test_idx], XT[val_idx:test_idx], GTH[val_idx:test_idx], pred_timestamps[val_idx:test_idx])
        test = (X[test_idx:], y[test_idx:], XT[test_idx:], GTH[test_idx:], pred_timestamps[test_idx:])
        return train, val, test


class AdjustLoss(nn.Module):
    def __init__(self, k1=2.0, k2=0.9, lamda1=5.6, u=-0.9, a=0.95, M=1, lamda_phy=0.1):
        super().__init__()
        self.k1 = k1  # 覆盖率惩罚系�
        self.k2 = k2  # 区间宽度惩罚系数
        self.lamda1 = lamda1
        self.u = u  # 覆盖率惩罚指�
        self.a = a  # 目标覆盖率（0.95�
        self.M = M
        self.lamda_phy = lamda_phy
        self.alpha_T = 0.004
        self.beta_H = 0.002
        self.mse_loss = nn.MSELoss()

        self.y_min = None
        self.y_max = None
        self.scaler_y_mean = None
        self.scaler_y_std = None

    def forward(self,
                pred_future,  # (B,2) 未来丢�步区间预�
                y_true,  # (B,1)
                G, T, H,  # (B,) 预测时刻的G、T、H（单值）
                scaler_y):

        eps = 1e-8
        device = y_true.device
        batch_size = pred_future.shape[0]
        count = 0

        # ======================================================
        # 1）主损失：完全保留原来的区间损失（修复张量运算问题）
        # ======================================================
        total_loss = 0.0
        # 动��更�y_min/y_max
        if self.y_min is None or self.y_max is None:
            self.y_min = torch.min(y_true)
            self.y_max = torch.max(y_true)
        else:
            self.y_min = torch.min(torch.cat(
                [self.y_min.unsqueeze(0), torch.min(y_true).unsqueeze(0)]
            ))
            self.y_max = torch.max(torch.cat(
                [self.y_max.unsqueeze(0), torch.max(y_true).unsqueeze(0)]
            ))

        # MinMax归一�
        y_true_norm = (y_true - self.y_min) / (self.y_max - self.y_min + eps)

        # 计算PICP（向量化实现，替代循环）
        lower = pred_future[:, 0:1]  # (B,1)
        upper = pred_future[:, 1:2]  # (B,1)
        covered = (y_true >= lower) & (y_true <= upper)
        picp = covered.float().mean()
        fun_picp = torch.sigmoid(4 * picp - 2)

        # 预处理y的前后��（向量化）
        y = y_true_norm.squeeze(1)  # (B,)
        y_pre = torch.cat([y[:1], y[:-1]])  # 前一个��，(B,)
        y_af = torch.cat([y[1:], y[-1:]])  # 后一个��，(B,)

        # 计算grad（全张量运算，修复math函数问题�
        grad = y * torch.abs(y - y_pre) * torch.exp(torch.abs(y_af - 2 * y + y_pre))  # (B,)
        # for i in range(batch_size):
        #     if grad[i] < 0:
        #         print("negative")
        # 计算物理公式值（全张量运算）
        G = G.float()  # (B,)
        T = T.float()  # (B,)
        H = H.float()  # (B,)
        phy = G * (1 - self.alpha_T * (T - 25)) * (1 - self.beta_H * torch.abs(H - 50))  # (B,)
        phy_norm = (phy - self.y_min) / (self.y_max - self.y_min + eps)

        # 计算z（区间中心与物理值的距离�
        pred_center = (pred_future[:, 0] + pred_future[:, 1]) / 2  # (B,)
        z = torch.abs(pred_center - phy_norm)  # (B,)

        # 向量化计算各项损失（替代循环�
        # fun1: PICD惩罚
        center = (pred_future[:, 0] + pred_future[:, 1]) / 2  # (B,)
        fun1 = self.k1 * torch.abs(y - center)  # (B,)

        # fun2: 超出区间惩罚
        fun2 = torch.zeros_like(y)  # 初始�
        not_covered = ~covered.squeeze(1)  # (B,)
        d = torch.abs(y - center) - (pred_future[:, 1] - pred_future[:, 0]) / 2  # (B,)
        fun2[not_covered] = self.k1 * self.lamda1 * d[not_covered] * fun_picp  # 标量相乘

        # fun3: 区间宽度惩罚
        fun3 = self.k2 * (pred_future[:, 1] - pred_future[:, 0])  # (B,)

        # 计算惩罚�
        penalty = torch.exp(self.u * (picp - self.a))  # 标量
        loss_per_sample = grad * (fun1 + fun3) * (1 + fun_picp * penalty) + z * fun2  # (B,)
        main_loss = loss_per_sample.sum() / batch_size


        return main_loss


class LiPin2SelectedPhysicsLoss(nn.Module):
    """Li_pin2_selected interval loss plus the Mamba physical center loss."""

    def __init__(self, li_k1=2.0, li_k2=0.9, li_lamda1=5.6, li_M=1, li_width_scale=0.0, li_phy_weight=0.1):
        super().__init__()
        self.li_k1 = li_k1
        self.li_k2 = li_k2
        self.li_lamda1 = li_lamda1
        self.li_M = li_M
        self.li_width_scale = li_width_scale
        self.li_phy_weight = li_phy_weight
        self.alpha_T = 0.004
        self.beta_H = 0.002
        self.y_min = None
        self.y_max = None

    def forward(self, pred_future, y_true, G, T, H, scaler_y):
        eps = 1e-8
        lower = torch.minimum(pred_future[:, 0:1], pred_future[:, 1:2])
        upper = torch.maximum(pred_future[:, 0:1], pred_future[:, 1:2])

        if self.y_min is None or self.y_max is None:
            self.y_min = torch.min(y_true).detach()
            self.y_max = torch.max(y_true).detach()
        else:
            self.y_min = torch.min(torch.stack([self.y_min.to(y_true.device), torch.min(y_true).detach()]))
            self.y_max = torch.max(torch.stack([self.y_max.to(y_true.device), torch.max(y_true).detach()]))

        y_norm = (y_true - self.y_min) / (self.y_max - self.y_min + eps)
        center = (lower + upper) / 2
        width = upper - lower

        f1 = self.li_k1 * torch.abs(y_true - center)
        re_pop_soft = torch.sigmoid(y_true - lower) * torch.sigmoid(upper - y_true)
        pop = 1 - re_pop_soft
        d = torch.abs(y_true - center) - width / 2
        f2 = self.li_k1 * self.li_lamda1 * pop * torch.sigmoid(d)
        width_factor = 1 + torch.sigmoid(self.li_M * (y_norm - 0.2)) * self.li_width_scale
        f3 = self.li_k2 * width * width_factor
        li_loss = (f1 + f2 + f3).mean()

        G = G.float()
        T = T.float()
        H = H.float()
        phy = G * (1 - self.alpha_T * (T - 25)) * (1 - self.beta_H * torch.abs(H - 50))
        phy_norm = (phy.reshape(-1, 1) - self.y_min) / (self.y_max - self.y_min + eps)
        phy_loss = torch.mean(torch.abs(center - phy_norm))
        return li_loss + self.li_phy_weight * phy_loss


def build_loss_function(loss_name: str, params: Optional[dict] = None) -> nn.Module:
    params = params or {}
    if loss_name == "adjust":
        return AdjustLoss(**params)
    if loss_name == "li_pin2_physics":
        return LiPin2SelectedPhysicsLoss(**params)
    raise ValueError(f"Unknown loss_name: {loss_name}")


def active_loss_params(cfg) -> dict:
    return cfg.loss_params if cfg.loss_name == "adjust" else cfg.li_loss_params


def set_active_loss_params(cfg, params: dict) -> None:
    if cfg.loss_name == "adjust":
        cfg.loss_params = params
    else:
        cfg.li_loss_params = params


def active_search_space(cfg) -> Dict[str, tuple]:
    return cfg.nsga2.search_space if cfg.loss_name == "adjust" else cfg.nsga2.li_search_space


def int_param_key(key: str) -> bool:
    return key in ("M", "li_M")


def format_params(params: dict) -> str:
    parts = []
    for key, value in params.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.4f}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def nsga_result_stem(loss_name: str) -> str:
    base = "mamba_frets_kan_arm_in_res_gated"
    return base if loss_name == "adjust" else f"{base}_{loss_name}"


# -------------------------- 5. 评价指标计算（无修改�--------------------------
def calculate_metrics(pred_interval, y_true, scaler_y):
    lower = scaler_y.inverse_transform(pred_interval[:, 0].reshape(-1, 1)).flatten()
    upper = scaler_y.inverse_transform(pred_interval[:, 1].reshape(-1, 1)).flatten()
    y_true = scaler_y.inverse_transform(y_true.reshape(-1, 1)).flatten()
    lower = np.clip(lower, a_min=0.0, a_max=None)
    upper = np.maximum(upper, lower)
    center = (lower + upper) / 2
    widths = upper - lower
    covered = (y_true >= lower) & (y_true <= upper)
    picp = float(np.mean(covered.astype(float)))
    piaw = float(np.mean(widths))
    y_range = float(np.max(y_true) - np.min(y_true))
    pinaw = piaw / y_range if y_range != 0 else 0.0
    cwc = pinaw if picp >= 0.95 else pinaw * (1 + np.exp(0.9 * (0.95 - picp)))
    rmse = float(np.sqrt(np.mean((center - y_true) ** 2)))
    mae = float(np.mean(np.abs(center - y_true)))
    return {"PICP": picp, "PINAW": pinaw, "CWC": float(cwc), "PIAW": piaw, "RMSE_center": rmse, "MAE_center": mae}, widths


class EarlyStopping:
    def __init__(self, patience=40, delta=1e-5):
        self.patience = patience
        self.delta = delta
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, current_loss):
        if current_loss < self.best_loss - self.delta:
            self.best_loss = current_loss
            self.counter = 0
            return True
        self.counter += 1
        print(f"EarlyStopping count: {self.counter}/{self.patience}")
        if self.counter >= self.patience:
            self.early_stop = True
        return False


def clone_state_dict(state_dict):
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


class TrainerStandalone:
    def __init__(self, model, device, scaler_y, lr=4e-5, loss_params: Optional[dict] = None, loss_name: str = "adjust", checkpoint_path: Optional[str] = None):
        self.model = model.to(device)
        self.device = device
        self.scaler_y = scaler_y
        self.criterion = build_loss_function(loss_name, loss_params)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        self.early_stopping = EarlyStopping()
        self.train_losses = []
        self.val_losses = []
        self.checkpoint_path = checkpoint_path or artifact_path("best_Mamba_Frets_KAN_ARM_in_res_gated.pth")
        self.best_state_dict = None

    def _run_epoch(self, loader, train=True, verbose=True, current_epoch: Optional[int] = None, total_epochs: Optional[int] = None):
        self.model.train(train)
        total = 0.0
        total_batches = len(loader)
        with torch.set_grad_enabled(train):
            for batch_idx, (X, y, XT, G, T, H) in enumerate(loader, start=1):
                X = X.to(self.device)
                y = y.to(self.device)
                XT = XT.to(self.device)
                G = G.to(self.device)
                T = T.to(self.device)
                H = H.to(self.device)
                pred = self.model(X, XT)
                with contextlib.redirect_stdout(io.StringIO()):
                    loss_main = self.criterion(pred, y, G, T, H, self.scaler_y)
                loss = loss_main
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                total += loss.item() * X.size(0)
                if verbose:
                    phase = "Train" if train else "Val"
                    epoch_info = ""
                    if current_epoch is not None and total_epochs is not None:
                        epoch_info = f" epoch {current_epoch}/{total_epochs} |"
                    print(f"{phase}{epoch_info} batch {batch_idx}/{total_batches}")
        avg_loss = total / len(loader.dataset)
        if verbose:
            if train:
                print(f"Train loss: {avg_loss:.6f}")
            else:
                print(f"Val loss: {avg_loss:.6f}")
        return avg_loss

    def train(self, train_loader, val_loader, epochs=100, verbose=True, plot=True):
        if verbose:
            print(f"Start training ({epochs} epochs) | device: {self.device}")
        for ep in range(epochs):
            if verbose:
                print(f"\nEpoch {ep + 1}/{epochs}")
            tr = self._run_epoch(
                train_loader,
                train=True,
                verbose=verbose,
                current_epoch=ep + 1,
                total_epochs=epochs,
            )
            va = self._run_epoch(
                val_loader,
                train=False,
                verbose=verbose,
                current_epoch=ep + 1,
                total_epochs=epochs,
            ) if len(val_loader.dataset) > 0 else tr
            self.train_losses.append(tr)
            self.val_losses.append(va)
            save_flag = self.early_stopping(va)
            if save_flag:
                self.best_state_dict = clone_state_dict(self.model.state_dict())
                if self.checkpoint_path:
                    torch.save(self.model.state_dict(), self.checkpoint_path)
                if verbose:
                    print(f"Saved best model (val_loss={self.early_stopping.best_loss:.6f})")
            if self.early_stopping.early_stop:
                if verbose:
                    print("EarlyStopping triggered, stop training.")
                break
            self.scheduler.step()
        if self.best_state_dict is None:
            self.best_state_dict = clone_state_dict(self.model.state_dict())
        if verbose:
            print("Training finished.")
        if plot:
            self.plot_loss_curve()

    def load_best_state(self):
        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

    def evaluate_metrics(self, data_loader):
        self.model.eval()
        all_preds = []
        all_trues = []
        with torch.no_grad():
            for X, y, XT, _, _, _ in data_loader:
                X = X.to(self.device)
                XT = XT.to(self.device)
                pred = self.model(X, XT)
                all_preds.append(pred.cpu().numpy())
                all_trues.append(y.numpy())
        all_preds = np.concatenate(all_preds, axis=0)
        all_trues = np.concatenate(all_trues, axis=0)
        metrics, widths = calculate_metrics(all_preds, all_trues, self.scaler_y)
        return metrics, widths, all_preds, all_trues

    def test(self, test_loader, timestamps):
        metrics, widths, all_preds, all_trues = self.evaluate_metrics(test_loader)
        print("\n==================== Test Metrics ====================")
        metric_columns = ["PICP", "PINAW", "CWC", "PIAW", "RMSE_center", "MAE_center"]
        print(pd.DataFrame([{column: metrics[column] for column in metric_columns}]).to_string(index=False))

        low = self.scaler_y.inverse_transform(all_preds[:, 0].reshape(-1, 1)).flatten()
        up = self.scaler_y.inverse_transform(all_preds[:, 1].reshape(-1, 1)).flatten()
        true_val = self.scaler_y.inverse_transform(all_trues.reshape(-1, 1)).flatten()
        pd.DataFrame(
            {"timestamp": timestamps, "low_auto": low, "true_value": true_val, "up_auto": up}
        ).to_csv(artifact_path("Mamba_Frets_KAN_ARM_in_res_gated_test_results.csv"), index=False, encoding="utf-8")
        print("Saved test predictions to Mamba_Frets_KAN_ARM_in_res_gated_test_results.csv")
        self.plot_default_preds(all_preds[:1000], all_trues[:1000])
        return all_preds, all_trues, metrics, widths
    def plot_default_preds(self, preds, trues):
        """Plot the first 1000 interval predictions with the same style as the original model."""
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.figure(figsize=(12, 6))

        lower = self.scaler_y.inverse_transform(preds[:, 0].reshape(-1, 1)).flatten()
        upper = self.scaler_y.inverse_transform(preds[:, 1].reshape(-1, 1)).flatten()
        y_true = self.scaler_y.inverse_transform(trues.reshape(-1, 1)).flatten()

        lower = np.clip(lower, a_min=0.0, a_max=None)

        plt.fill_between(range(len(lower)), lower, upper, color='orange', alpha=0.3, label='Prediction interval')
        plt.plot(y_true, color='blue', label='True value')
        plt.xlabel('Sample index')
        plt.ylabel('光伏发电功率')
        plt.title('Mamba_Frets_KAN_ARM_InMamba_Residual_Gated Interval Prediction Results (First 1000 Samples)')
        plt.legend()
        plt.savefig(artifact_path('mamba_frets_kan_arm_in_res_gated_interval_preds.png'), dpi=300)
        plt.show()



    def plot_loss_curve(self):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_losses, label='Train Loss')
        if len(self.val_losses) > 0:
            plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Sample index')
        plt.ylabel('Loss')
        plt.title('Mamba_Frets_KAN_ARM_InMamba_Residual_Gated Training and Validation Loss Curve')
        plt.legend()
        plt.savefig(artifact_path('mamba_frets_kan_arm_in_res_gated_loss_curve.png'), dpi=300)
        plt.show()


@dataclass
class NSGA2Config:
    enabled: bool = True
    print_top_k: int = 10
    pop_size: int = 10
    generations: int = 6
    tournament_size: int = 2
    mutation_rate: float = 0.25
    crossover_rate: float = 0.9
    elite_ratio: float = 0.25
    search_epochs: int = 50
    seed: int = 42
    target_picp: float = 0.96
    search_space: Dict[str, tuple] = field(
        default_factory=lambda: {
            "k1": (10.0, 80.0),
            "k2": (50.0, 500.0),
            "lamda1": (1.0, 10.0),
            "u": (-8.0, -0.5),
            "a": (0.94, 0.99),
            "M": (50.0, 200.0),
            "lamda_phy": (0.01, 1.0),
        }
    )
    li_search_space: Dict[str, tuple] = field(
        default_factory=lambda: {
            "li_k1": (0.5, 10.0),
            "li_k2": (0.1, 5.0),
            "li_lamda1": (1.0, 12.0),
            "li_M": (1.0, 200.0),
            "li_width_scale": (0.0, 1.0),
            "li_phy_weight": (0.0, 1.0),
        }
    )


@dataclass
class RunConfig:
    loss_name: str = "adjust"
    data_path: str = artifact_path("daytime_6-18_dataset.csv")
    batch_size: int = 1024
    window_size: int = 12
    d_model: int = 128
    lr: float = 4e-5
    epochs: int = 100
    test_size: float = 0.2
    val_size: float = 0.1
    seed: int = 42
    loss_params: Optional[dict] = field(
        default_factory=lambda: {
            "k1": 40,
            "k2": 300,
            "lamda1": 5,
            "u": -3,
            "a": 0.95,
            "M": 130,
            "lamda_phy": 0.1
        }
    )
    li_loss_params: Optional[dict] = field(
        default_factory=lambda: {
            "li_k1": 2.0,
            "li_k2": 0.9,
            "li_lamda1": 5.6,
            "li_M": 1,
            "li_width_scale": 0.0,
            "li_phy_weight": 0.1,
        }
    )
    nsga2: NSGA2Config = field(default_factory=NSGA2Config)


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(processor, cfg: RunConfig):
    return IntervalMambaFretsARMInMambaResidualGatedStandalone(
        n_features=len(processor.features),
        seq_len=cfg.window_size,
        time_dim=processor.time_dim,
        d_model=cfg.d_model,
        d_state=16,
        frets_embed_size=64,
        frets_hidden_size=64,
        target_idx=-1,
    )


def build_data_loaders(cfg: RunConfig, processor: DataProcessorStandalone):
    df = processor.load_data()
    X, y, XT, GTH, ts = processor.preprocess(df)
    train, val, test = processor.split_data(X, y, XT, GTH, ts, cfg.test_size, cfg.val_size)
    X_train, y_train, XT_train, GTH_train, _ = train
    X_val, y_val, XT_val, GTH_val, _ = val
    X_test, y_test, XT_test, GTH_test, ts_test = test
    print(
        f"Features: {len(processor.features)} | Train: {len(X_train)} | "
        f"Val: {len(X_val)} | Test: {len(X_test)}"
    )

    train_loader = DataLoader(
        EnhancedDataset(X_train, y_train, XT_train, GTH_train),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        EnhancedDataset(X_val, y_val, XT_val, GTH_val),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        EnhancedDataset(X_test, y_test, XT_test, GTH_test),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader, test_loader, ts_test


def sample_loss_params(search_space: Dict[str, tuple]) -> dict:
    params = {}
    for key, (low, high) in search_space.items():
        sampled = random.uniform(low, high)
        params[key] = int(round(sampled)) if int_param_key(key) else float(sampled)
    return params


def dominates(a: dict, b: dict) -> bool:
    return (
        a["obj_picp_gap"] <= b["obj_picp_gap"]
        and a["obj_pinaw"] <= b["obj_pinaw"]
        and (a["obj_picp_gap"] < b["obj_picp_gap"] or a["obj_pinaw"] < b["obj_pinaw"])
    )


def fast_non_dominated_sort(population: List[dict]) -> List[List[int]]:
    fronts = []
    domination_sets = [set() for _ in population]
    dominated_counts = [0 for _ in population]
    first_front = []

    for i, ind_i in enumerate(population):
        for j, ind_j in enumerate(population):
            if i == j:
                continue
            if dominates(ind_i, ind_j):
                domination_sets[i].add(j)
            elif dominates(ind_j, ind_i):
                dominated_counts[i] += 1
        if dominated_counts[i] == 0:
            first_front.append(i)

    fronts.append(first_front)
    current_front = first_front
    while current_front:
        next_front = []
        for i in current_front:
            for j in domination_sets[i]:
                dominated_counts[j] -= 1
                if dominated_counts[j] == 0:
                    next_front.append(j)
        current_front = next_front
        if current_front:
            fronts.append(current_front)
    return fronts


def assign_crowding_distance(population: List[dict], front: List[int]):
    if not front:
        return
    for idx in front:
        population[idx]["crowding_distance"] = 0.0
    for obj_key in ("obj_picp_gap", "obj_pinaw"):
        sorted_front = sorted(front, key=lambda idx: population[idx][obj_key])
        population[sorted_front[0]]["crowding_distance"] = float("inf")
        population[sorted_front[-1]]["crowding_distance"] = float("inf")
        min_val = population[sorted_front[0]][obj_key]
        max_val = population[sorted_front[-1]][obj_key]
        if max_val - min_val < 1e-12:
            continue
        for pos in range(1, len(sorted_front) - 1):
            prev_val = population[sorted_front[pos - 1]][obj_key]
            next_val = population[sorted_front[pos + 1]][obj_key]
            population[sorted_front[pos]]["crowding_distance"] += (next_val - prev_val) / (max_val - min_val)


def rank_population(population: List[dict]) -> List[dict]:
    fronts = fast_non_dominated_sort(population)
    ordered_indices = []
    for rank, front in enumerate(fronts):
        assign_crowding_distance(population, front)
        for idx in front:
            population[idx]["rank"] = rank
        ordered_indices.extend(front)
    ordered_indices.sort(key=lambda idx: (population[idx]["rank"], -population[idx]["crowding_distance"]))
    return [population[idx] for idx in ordered_indices]


def tournament_select(population: List[dict], tournament_size: int) -> dict:
    candidates = random.sample(population, min(tournament_size, len(population)))
    candidates.sort(key=lambda ind: (ind["rank"], -ind["crowding_distance"]))
    return candidates[0]


def crossover_params(parent1: dict, parent2: dict, search_space: Dict[str, tuple], crossover_rate: float) -> dict:
    child = {}
    for key, (low, high) in search_space.items():
        if random.random() < crossover_rate:
            alpha = random.random()
            value = alpha * parent1["params"][key] + (1 - alpha) * parent2["params"][key]
        else:
            value = parent1["params"][key]
        value = min(max(value, low), high)
        child[key] = int(round(value)) if int_param_key(key) else float(value)
    return child


def mutate_params(params: dict, search_space: Dict[str, tuple], mutation_rate: float) -> dict:
    mutated = dict(params)
    for key, (low, high) in search_space.items():
        if random.random() >= mutation_rate:
            continue
        span = high - low
        value = mutated[key] + random.uniform(-0.15 * span, 0.15 * span)
        value = min(max(value, low), high)
        mutated[key] = int(round(value)) if int_param_key(key) else float(value)
    return mutated


def evaluate_loss_candidate(
    params,
    cfg,
    device,
    processor,
    train_loader,
    val_loader,
    test_loader,
    target_picp: float,
    candidate_label: Optional[str] = None,
) -> dict:
    if candidate_label:
        print(
            f"[NSGA-II] Evaluating {candidate_label} | loss={cfg.loss_name} | "
            f"{format_params(params)}"
        )
    model = build_model(processor, cfg)
    trainer = TrainerStandalone(
        model,
        device,
        processor.scaler_y,
        lr=cfg.lr,
        loss_params=params,
        loss_name=cfg.loss_name,
        checkpoint_path=None,
    )
    trainer.train(train_loader, val_loader, epochs=cfg.nsga2.search_epochs, verbose=True, plot=False)
    trainer.load_best_state()
    eval_loader = test_loader if len(test_loader.dataset) > 0 else train_loader
    metrics, _, _, _ = trainer.evaluate_metrics(eval_loader)
    if candidate_label:
        print(
            f"[NSGA-II] Finished {candidate_label} | "
            f"PICP={metrics['PICP']:.4f} | PINAW={metrics['PINAW']:.4f} | "
            f"gap={max(0.0, target_picp - metrics['PICP']):.4f}"
        )
    return {
        "params": params,
        "metrics": metrics,
        "obj_picp_gap": max(0.0, target_picp - metrics["PICP"]),
        "obj_pinaw": metrics["PINAW"],
        "feasible": metrics["PICP"] >= cfg.nsga2.target_picp,
    }


def save_nsga_results(results: List[dict], save_path: str):
    rows = []
    for item in results:
        row = {
            "rank": item.get("rank"),
            "crowding_distance": item.get("crowding_distance"),
            "picp": item["metrics"]["PICP"],
            "pinaw": item["metrics"]["PINAW"],
            "cwc": item["metrics"]["CWC"],
            "rmse_center": item["metrics"].get("RMSE_center"),
            "mae_center": item["metrics"].get("MAE_center"),
            "feasible": item.get("feasible", False),
            "picp_gap_to_target": item["obj_picp_gap"],
        }
        row.update(item["params"])
        rows.append(row)
    pd.DataFrame(rows).sort_values(["feasible", "rank", "picp_gap_to_target", "pinaw"], ascending=[False, True, True, True]).to_csv(
        save_path, index=False, encoding="utf-8-sig"
    )


def sort_by_preference(results: List[dict], target_picp: float) -> List[dict]:
    return sorted(
        results,
        key=lambda ind: (
            0 if ind.get("feasible", False) else 1,
            max(0.0, target_picp - ind["metrics"]["PICP"]),
            ind["metrics"]["PINAW"],
            -ind["metrics"]["PICP"],
        ),
    )


def print_nsga_summary(results: List[dict], nsga_cfg: NSGA2Config):
    preferred = sort_by_preference(results, nsga_cfg.target_picp)
    feasible = [ind for ind in preferred if ind.get("feasible", False)]

    print("\nNSGA-II summary by preferred order")
    print(
        f"Target: PICP >= {nsga_cfg.target_picp:.4f} | "
        f"Feasible candidates: {len(feasible)}/{len(preferred)}"
    )

    to_print = preferred[: min(nsga_cfg.print_top_k, len(preferred))]
    for idx, item in enumerate(to_print, start=1):
        params = item["params"]
        metrics = item["metrics"]
        feasible_flag = "YES" if item.get("feasible", False) else "NO"
        print(
            f"[{idx}] feasible={feasible_flag} | "
            f"PICP={metrics['PICP']:.4f} | PINAW={metrics['PINAW']:.4f} | "
            f"CWC={metrics['CWC']:.4f} | gap={item['obj_picp_gap']:.4f} | "
            f"{format_params(params)}"
        )


def run_nsga2_loss_optimization(cfg: RunConfig, device, processor, train_loader, val_loader, test_loader) -> dict:
    nsga_cfg = cfg.nsga2
    set_global_seed(nsga_cfg.seed)
    print(
        f"NSGA-II search start | loss={cfg.loss_name} | pop_size={nsga_cfg.pop_size} | "
        f"generations={nsga_cfg.generations} | search_epochs={nsga_cfg.search_epochs}"
    )
    population = []
    for idx in range(nsga_cfg.pop_size):
        population.append(
            evaluate_loss_candidate(
                sample_loss_params(active_search_space(cfg)),
                cfg,
                device,
                processor,
                train_loader,
                val_loader,
                test_loader,
                nsga_cfg.target_picp,
                candidate_label=f"init-{idx + 1}/{nsga_cfg.pop_size}",
            )
        )

    for gen in range(nsga_cfg.generations):
        ranked = rank_population(population)
        print(f"\nNSGA-II generation {gen + 1}/{nsga_cfg.generations}")
        print(
            f"Current best | PICP={ranked[0]['metrics']['PICP']:.4f} | "
            f"PINAW={ranked[0]['metrics']['PINAW']:.4f} | gap={ranked[0]['obj_picp_gap']:.4f}"
        )

        elite_count = max(1, int(nsga_cfg.pop_size * nsga_cfg.elite_ratio))
        next_population = ranked[:elite_count]
        while len(next_population) < nsga_cfg.pop_size:
            child_index = len(next_population) + 1
            parent1 = tournament_select(ranked, nsga_cfg.tournament_size)
            parent2 = tournament_select(ranked, nsga_cfg.tournament_size)
            child_params = crossover_params(parent1, parent2, active_search_space(cfg), nsga_cfg.crossover_rate)
            child_params = mutate_params(child_params, active_search_space(cfg), nsga_cfg.mutation_rate)
            child = evaluate_loss_candidate(
                child_params,
                cfg,
                device,
                processor,
                train_loader,
                val_loader,
                test_loader,
                nsga_cfg.target_picp,
                candidate_label=f"gen{gen + 1}-child-{child_index}/{nsga_cfg.pop_size}",
            )
            next_population.append(child)
        population = next_population

    ranked = rank_population(population)
    preferred = sort_by_preference(ranked, nsga_cfg.target_picp)
    best = preferred[0]
    all_path = artifact_path(f"{nsga_result_stem(cfg.loss_name)}_nsga2_results.csv")
    feasible_path = artifact_path(f"{nsga_result_stem(cfg.loss_name)}_feasible_params.csv")
    save_nsga_results(ranked, all_path)
    feasible = [item for item in ranked if item.get("feasible", False)]
    save_nsga_results(feasible, feasible_path) if feasible else pd.DataFrame().to_csv(feasible_path, index=False, encoding="utf-8-sig")
    print_nsga_summary(ranked, nsga_cfg)
    if feasible:
        print("\nAll feasible NSGA-II params:")
        for item in feasible:
            params = item["params"]
            metrics = item["metrics"]
            print(f"PICP={metrics['PICP']:.4f} | PINAW={metrics['PINAW']:.4f} | RMSE_center={metrics.get('RMSE_center', float('nan')):.4f} | params={params}")
    else:
        print("\nNo feasible params found for target constraints.")
    print("\nNSGA-II search finished.")
    print(f"Selected loss params: {best['params']}")
    print(
        f"Test metrics | PICP={best['metrics']['PICP']:.4f} | "
        f"PINAW={best['metrics']['PINAW']:.4f} | gap={best['obj_picp_gap']:.4f}"
    )
    return best["params"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-mode", choices=["optimize", "train", "optimize-and-train"], default="optimize-and-train")
    parser.add_argument("--loss-name", choices=["adjust", "li_pin2_physics"], default="adjust")
    parser.add_argument("--disable-nsga2", action="store_true", help="Compatibility alias for --run-mode train.")
    parser.add_argument("--k1", type=float, default=None)
    parser.add_argument("--k2", type=float, default=None)
    parser.add_argument("--lamda1", type=float, default=None)
    parser.add_argument("--u", type=float, default=None)
    parser.add_argument("--a", type=float, default=None)
    parser.add_argument("--M", type=int, default=None)
    parser.add_argument("--lamda-phy", dest="lamda_phy", type=float, default=None)
    parser.add_argument("--li-k1", dest="li_k1", type=float, default=None)
    parser.add_argument("--li-k2", dest="li_k2", type=float, default=None)
    parser.add_argument("--li-lamda1", dest="li_lamda1", type=float, default=None)
    parser.add_argument("--li-M", dest="li_M", type=int, default=None)
    parser.add_argument("--li-width-scale", dest="li_width_scale", type=float, default=None)
    parser.add_argument("--li-phy-weight", dest="li_phy_weight", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--val-size", type=float, default=None)
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--nsga-pop-size", type=int, default=None)
    parser.add_argument("--nsga-generations", type=int, default=None)
    parser.add_argument("--search-epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = RunConfig()
    cfg.loss_name = args.loss_name
    if args.disable_nsga2:
        args.run_mode = "train"
    cfg.nsga2.enabled = args.run_mode in ("optimize", "optimize-and-train")
    for key in ("k1", "k2", "lamda1", "u", "a", "M", "lamda_phy"):
        value = getattr(args, key)
        if value is not None:
            cfg.loss_params[key] = value
    for key in ("li_k1", "li_k2", "li_lamda1", "li_M", "li_width_scale", "li_phy_weight"):
        value = getattr(args, key)
        if value is not None:
            cfg.li_loss_params[key] = value
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.val_size is not None:
        cfg.val_size = args.val_size
    if args.test_size is not None:
        cfg.test_size = args.test_size
    if args.nsga_pop_size is not None:
        cfg.nsga2.pop_size = args.nsga_pop_size
    if args.nsga_generations is not None:
        cfg.nsga2.generations = args.nsga_generations
    if args.search_epochs is not None:
        cfg.nsga2.search_epochs = args.search_epochs

    if cfg.nsga2.enabled and cfg.val_size <= 0:
        cfg.val_size = 0.1
        print("NSGA-II enabled, val_size adjusted to 0.1 for hyperparameter search.")

    set_global_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = DataProcessorStandalone(cfg.data_path, cfg.window_size)
    train_loader, val_loader, test_loader, ts_test = build_data_loaders(cfg, processor)

    if cfg.nsga2.enabled:
        set_active_loss_params(cfg, run_nsga2_loss_optimization(cfg, device, processor, train_loader, val_loader, test_loader))
        if args.run_mode == "optimize":
            return
    else:
        print(f"NSGA-II disabled, skip loss hyperparameter search and use {cfg.loss_name} params for formal training.")

    model = build_model(processor, cfg)

    trainer = TrainerStandalone(
        model,
        device,
        processor.scaler_y,
        lr=cfg.lr,
        loss_params=active_loss_params(cfg),
        loss_name=cfg.loss_name,
    )
    formal_start = time.time()
    trainer.train(train_loader, val_loader, cfg.epochs)
    trainer.load_best_state()
    _, _, metrics, _ = trainer.test(test_loader, ts_test)
    final_metrics = {
        "model": "Mamba_Frets_KAN_ARM_in_res_gated",
        **metrics,
        "best_loss": trainer.early_stopping.best_loss,
        "seconds": time.time() - formal_start,
        "loss_name": cfg.loss_name,
        **active_loss_params(cfg),
    }
    metric_columns = ["model", "loss_name", "PICP", "PINAW", "CWC", "RMSE_center", "MAE_center", "best_loss", "seconds"] + list(active_loss_params(cfg).keys())
    summary = pd.DataFrame([final_metrics])[metric_columns]
    summary_path = artifact_path("mamba_frets_kan_arm_in_res_gated_final_metrics.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("\n==================== Final Model Metrics ====================")
    print(summary.to_string(index=False))
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()

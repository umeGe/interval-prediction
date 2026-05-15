import argparse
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
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler, StandardScaler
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
            out = torch.cat([x, out_t, out_f], dim=-1)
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


class IntervalMambaFretsARMOutMambaResidualStandalone(nn.Module):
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
        x = self.value_embedding(x)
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
        arm_seq = self.arm_encoder(raw_x)
        h_arm = self.arm_to_vec(arm_seq)
        gate = self.gate(torch.cat([h_m, h_arm], dim=-1))
        h_m = h_m + gate * h_arm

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
        count = covered.sum().item()
        picp = count / batch_size
        fun_picp = torch.sigmoid(torch.tensor(4 * picp - 2, device=device))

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
        fun2[not_covered] = self.k1 * self.lamda1 * d[not_covered] * fun_picp.item()  # 标量相乘

        # fun3: 区间宽度惩罚
        fun3 = self.k2 * (pred_future[:, 1] - pred_future[:, 0])  # (B,)

        # 计算惩罚�
        penalty = torch.exp(torch.tensor(self.u * (picp - self.a), device=device))  # 标量
        loss_per_sample = grad * (fun1 + fun3) * (1 + fun_picp.item() * penalty) + z * fun2  # (B,)
        main_loss = loss_per_sample.sum() / batch_size

        print(f"本批次picp {picp:.4f}")

        return main_loss



# -------------------------- 5. 评价指标计算（无修改�--------------------------
def calculate_metrics(pred_interval, y_true, scaler_y):
    lower = scaler_y.inverse_transform(pred_interval[:, 0].reshape(-1, 1)).flatten()
    upper = scaler_y.inverse_transform(pred_interval[:, 1].reshape(-1, 1)).flatten()
    y_true = scaler_y.inverse_transform(y_true.reshape(-1, 1)).flatten()
    lower = np.clip(lower, a_min=0.0, a_max=None)
    widths = upper - lower
    covered = (y_true >= lower) & (y_true <= upper)
    picp = float(np.mean(covered.astype(float)))
    piaw = float(np.mean(widths))
    y_range = float(np.max(y_true) - np.min(y_true))
    pinaw = piaw / y_range if y_range != 0 else 0.0
    cwc = pinaw if picp >= 0.95 else pinaw * (1 + np.exp(0.9 * (0.95 - picp)))
    return {"PICP": picp, "PINAW": pinaw, "CWC": float(cwc), "PIAW": piaw}, widths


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


class TrainerStandalone:
    def __init__(self, model, device, scaler_y, lr=4e-5, loss_params: Optional[dict] = None):
        self.model = model.to(device)
        self.device = device
        self.scaler_y = scaler_y
        self.criterion = AdjustLoss(**loss_params) if loss_params else AdjustLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        self.early_stopping = EarlyStopping()
        self.train_losses = []
        self.val_losses = []

    def _run_epoch(self, loader, train=True):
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
                batch_picp = ((y >= pred[:, 0:1]) & (y <= pred[:, 1:2])).float().mean().item()
                loss_main = self.criterion(pred, y, G, T, H, self.scaler_y)
                loss = loss_main
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                total += loss.item() * X.size(0)
                phase = "Train" if train else "Val"
                print(
                    f"{phase} batch {batch_idx}/{total_batches} | "
                    f"picp={batch_picp:.4f}"
                )
        avg_loss = total / len(loader.dataset)
        if train:
            print(f"Train loss: {avg_loss:.6f}")
        else:
            print(f"Val loss: {avg_loss:.6f}")
        return avg_loss

    def train(self, train_loader, val_loader, epochs=100):
        print(f"Start training ({epochs} epochs) | device: {self.device}")
        for ep in range(epochs):
            print(f"\nEpoch {ep + 1}/{epochs}")
            tr = self._run_epoch(train_loader, train=True)
            va = self._run_epoch(val_loader, train=False) if len(val_loader.dataset) > 0 else tr
            self.train_losses.append(tr)
            self.val_losses.append(va)
            save_flag = self.early_stopping(va)
            if save_flag:
                torch.save(self.model.state_dict(), artifact_path("best_Mamba_Frets_KAN_ARM_out_res.pth"))
                print(f"Saved best model (loss={self.early_stopping.best_loss:.6f})")
            if self.early_stopping.early_stop:
                print("EarlyStopping triggered, stop training.")
                break
            self.scheduler.step()
        print("Training finished.")
        self.plot_loss_curve()

    def test(self, test_loader, timestamps):
        self.model.eval()
        all_preds = []
        all_trues = []
        with torch.no_grad():
            for X, y, XT, _, _, _ in test_loader:
                X = X.to(self.device)
                XT = XT.to(self.device)
                pred = self.model(X, XT)
                all_preds.append(pred.cpu().numpy())
                all_trues.append(y.numpy())
        all_preds = np.concatenate(all_preds, axis=0)
        all_trues = np.concatenate(all_trues, axis=0)
        metrics, widths = calculate_metrics(all_preds, all_trues, self.scaler_y)
        print("\n==================== Test Metrics ====================")
        print(f"PICP: {metrics['PICP']:.4f} (target: 0.95)")
        print(f"PINAW: {metrics['PINAW']:.4f} (lower is better)")
        print(f"CWC: {metrics['CWC']:.4f}")

        low = self.scaler_y.inverse_transform(all_preds[:, 0].reshape(-1, 1)).flatten()
        up = self.scaler_y.inverse_transform(all_preds[:, 1].reshape(-1, 1)).flatten()
        true_val = self.scaler_y.inverse_transform(all_trues.reshape(-1, 1)).flatten()
        pd.DataFrame(
            {"timestamp": timestamps, "low_auto": low, "true_value": true_val, "up_auto": up}
        ).to_csv(artifact_path("Mamba_Frets_KAN_ARM_out_res_test_results.csv"), index=False, encoding="utf-8")
        print("Saved test predictions to Mamba_Frets_KAN_ARM_out_res_test_results.csv")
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
        plt.title('Mamba_Frets_KAN_ARM_OutMamba_Residual Interval Prediction Results (First 1000 Samples)')
        plt.legend()
        plt.savefig(artifact_path('mamba_frets_kan_arm_out_res_interval_preds.png'), dpi=300)
        plt.show()



    def plot_loss_curve(self):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_losses, label='Train Loss')
        if len(self.val_losses) > 0:
            plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Sample index')
        plt.ylabel('Loss')
        plt.title('Mamba_Frets_KAN_ARM_OutMamba_Residual Training and Validation Loss Curve')
        plt.legend()
        plt.savefig(artifact_path('mamba_frets_kan_arm_out_res_loss_curve.png'), dpi=300)
        plt.show()


@dataclass
class RunConfig:
    run_mode: str = "train"
    data_path: str = artifact_path("daytime_6-18_dataset.csv")
    batch_size: int = 1024
    window_size: int = 12
    d_model: int = 128
    lr: float = 4e-5
    epochs: int = 100
    test_size: float = 0.2
    val_size: float = 0.0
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


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description="Train or test Mamba_Frets_KAN_ARM_OutMamba_Residual.")
    parser.add_argument("--run-mode", choices=["train", "test"], default="train")
    parser.add_argument("--data-path", default=artifact_path("daytime_6-18_dataset.csv"))
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.0)
    parser.add_argument("--k1", type=float, default=40)
    parser.add_argument("--k2", type=float, default=300)
    parser.add_argument("--lamda1", type=float, default=5)
    parser.add_argument("--u", type=float, default=-3)
    parser.add_argument("--a", type=float, default=0.95)
    parser.add_argument("--M", type=int, default=130)
    parser.add_argument("--lamda-phy", dest="lamda_phy", type=float, default=0.1)
    args = parser.parse_args()
    return RunConfig(
        run_mode=args.run_mode,
        data_path=args.data_path,
        batch_size=args.batch_size,
        window_size=args.window_size,
        d_model=args.d_model,
        lr=args.lr,
        epochs=args.epochs,
        test_size=args.test_size,
        val_size=args.val_size,
        loss_params={
            "k1": args.k1,
            "k2": args.k2,
            "lamda1": args.lamda1,
            "u": args.u,
            "a": args.a,
            "M": args.M,
            "lamda_phy": args.lamda_phy,
        },
    )


def main():
    cfg = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = DataProcessorStandalone(cfg.data_path, cfg.window_size)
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

    model = IntervalMambaFretsARMOutMambaResidualStandalone(
        n_features=len(processor.features),
        seq_len=cfg.window_size,
        time_dim=processor.time_dim,
        d_model=cfg.d_model,
        d_state=16,
        frets_embed_size=64,
        frets_hidden_size=64,
        target_idx=-1,
    )

    trainer = TrainerStandalone(
        model,
        device,
        processor.scaler_y,
        lr=cfg.lr,
        loss_params=cfg.loss_params,
    )
    if cfg.run_mode == "train":
        trainer.train(train_loader, val_loader, cfg.epochs)

    model.load_state_dict(torch.load(artifact_path("best_Mamba_Frets_KAN_ARM_out_res.pth"), map_location=device))
    _, _, metrics, _ = trainer.test(test_loader, ts_test)
    print(metrics)


if __name__ == "__main__":
    main()

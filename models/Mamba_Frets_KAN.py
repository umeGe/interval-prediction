import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler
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
warnings.filterwarnings("ignore")  # 


from mamba_ssm import Mamba
from KAN import KAN
import torch
import torch.nn as nn


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, time_dim):
        super().__init__()
        self.proj = nn.Linear(time_dim, d_model, bias=False)

    def forward(self, x_mark):
        return self.proj(x_mark)


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode='circular',
            bias=False
        )
        nn.init.kaiming_normal_(self.token_conv.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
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
        b, t, n = x_enc.shape
        x = self.token_emb(x_enc)
        bias = x
        if self.channel_independence == 0:
            x = self.mlp_channel(x)
        x = self.mlp_temporal(x)
        x = x + bias
        return self.fc(x.reshape(b, n, -1)).squeeze(1)


class KANFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.kan = KAN([d_model * 2, d_model, d_model])

    def forward(self, h_m, h_f):
        return self.kan(torch.cat([h_m, h_f], dim=-1))


class IntervalMamba(nn.Module):
    """
    标准 Mamba 结构�
    输入: (B, T, F)
    输出: (B, 2)
    """

    def __init__(self,
                 n_features,
                 seq_len=12,
                 time_dim=4,
                 d_model=64,
                 d_state=16,
                 frets_embed_size=64,
                 frets_hidden_size=64,
                 target_idx=-1,
                 dropout=0.1):
        super().__init__()
        self.target_idx = target_idx

        # 🔹 输入映射
        self.value_embedding = TokenEmbedding(n_features, d_model)
        self.time_embedding = TimeFeatureEmbedding(d_model, time_dim)
        self.input_norm = nn.LayerNorm(d_model)

        # 🔹 两层 Mamba（你要求的）
        self.mamba1 = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1,use_fast_path=False)
        self.mamba2 = Mamba(d_model=d_model, d_state=d_state, d_conv=2, expand=1,use_fast_path=False)

        # 🔹 LayerNorm
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.frets = Frets(
            embed_size=frets_embed_size,
            hidden_size=frets_hidden_size,
            enc_in=1,
            seq_len=seq_len
        )
        self.frets_proj = nn.Linear(frets_hidden_size, d_model)
        self.fusion = KANFusion(d_model)

        # 🔹 输出头（只用朢�后时间步�
        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 2)

        # 防止区间反转
        nn.init.constant_(self.fc2.bias[0], -1.0)
        nn.init.constant_(self.fc2.bias[1], 1.0)

    def forward(self, x, x_mark=None):
        """
        x: (B, T, F)
        """
        raw_x = x

        # =========================
        # 1️⃣ 输入投影
        # =========================
        x = self.value_embedding(x)   # (B, T, D)
        if x_mark is not None:
            x = x + self.time_embedding(x_mark)
        x = self.input_norm(x)

        # =========================
        # 2️⃣ Mamba Block 1
        # =========================
        residual = x
        x = self.norm1(x)
        x = self.mamba1(x)
        x = self.dropout(x)
        x = x + residual   # residual

        # =========================
        # 3️⃣ Mamba Block 2
        # =========================
        residual = x
        x = self.norm2(x)
        x = self.mamba2(x)
        x = self.dropout(x)
        x = x + residual

        # =========================
        # �此时仍然�(B, T, D)
        # =========================

        # =========================
        # 4️⃣ 取最后时间步（关键）
        # =========================
        h_m = x[:, -1, :]   # (B, D)
        if self.target_idx == -1:
            target_seq = raw_x[:, :, -1:]
        else:
            target_seq = raw_x[:, :, self.target_idx:self.target_idx + 1]
        h_f = self.frets(target_seq)
        h_f = self.frets_proj(h_f)
        x = self.fusion(h_m, h_f)

        # =========================
        # 5️⃣ FC 输出区间
        # =========================
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        # =========================
        # 6️⃣ 保证上下界顺�
        # =========================
        lower = x[:, 0]
        upper = x[:, 1]
        mask = upper < lower
        lower[mask], upper[mask] = upper[mask], lower[mask]

        return torch.stack([lower, upper], dim=1)


# -------------------------- 2. 数据处理器（修改：保存预测时刻的GTH�--------------------------
class TimeSeriesProcessor:
    def __init__(self, data_path, window_size=6):
        self.data_path = data_path
        self.window_size = window_size  # 6步滑动窗�
        self.scaler_X = StandardScaler()  # 特征归一�
        self.scaler_y = MinMaxScaler(feature_range=(0, 1))  # 核心修改：目标��归丢�化到0~1
        self.features = None  # 特征列名
        self.target = 'Active_Power'  # 目标列名
        self.timestamps = None  # 存储扢�有时间戳
        self.original_gth_data = None  # 保存原始的G、T、H数据（未归一�

    def load_data(self):
        """加载数据并预处理（修正特征筛选��辑�"""
        df = pd.read_csv(self.data_path, parse_dates=['timestamp'], index_col='timestamp')
        df = df.sort_index()
        df = df.interpolate(method='linear')  # 插��填充缺失��
        df[self.target] = df[self.target].clip(lower=0)  # 功率非负

        # 修正1：去掉Active_Power多余的单引号，确保列名匹�
        selected_features = [
            "Global_Horizontal_Radiation",
            "Weather_Relative_Humidity",
            "Weather_Temperature_Celsius",
            "Diffuse_Horizontal_Radiation",
            "Wind_Speed",
            "Wind_Direction",
            "Active_Power"  # 关键修正：去掉多余的单引�
        ]

        # 修正2：检查��中的特征是否都在df中，避免KeyError
        missing_cols = [col for col in selected_features if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # 修正3：先筛��df的列，再赋��给self.features（self.features初始为None，不能直接下标）
        df = df[selected_features]  # 只保留��中�列特�
        self.features = selected_features  # 赋��特征列表（不再用None下标�
        self.timestamps = df.index.tolist()  # 保存时间�

        print(
            f"数据加载完成 | 特征� {len(self.features)} | 特征列表: {self.features} | 时间范围: {self.timestamps[0]} ~ {self.timestamps[-1]}")
        return df

    def preprocess(self, df):
        """构建滑动窗口样本：使用t窗口特征预测t+1时刻目标（修改：保存预测时刻的GTH�"""
        # 1. 提前转为NumPy数组（避免循环内iloc�
        X_np = df[self.features].values  # 形状�n_total, n_features)
        y_np = df[self.target].values  # 形状�n_total,)

        # 保存原始的G、T、H数据（未归一化）
        # 特征列索引：
        # Diffuse_Horizontal_Radiation: 3 (G)
        # Weather_Temperature_Celsius: 2 (T)
        # Weather_Relative_Humidity: 1 (H)
        self.original_gth_data = df[['Diffuse_Horizontal_Radiation',
                                     'Weather_Temperature_Celsius',
                                     'Weather_Relative_Humidity']].values

        # 关键修改：如果self.timestamps是列表，直接使用列表本身
        timestamps_list = self.timestamps

        # 2. 计算样本数量并批量生成输入窗口（X�
        n_total = len(X_np)
        n_samples = n_total - self.window_size - 1  # 有效样本�

        # 批量切片生成扢�有输入窗口（t-window ~ t�
        X_seq = np.array([
            X_np[i - self.window_size: i]
            for i in range(self.window_size, self.window_size + n_samples)
        ])

        # 关键修改：提�*预测时刻（t+1�* 的GTH数据
        # 输入窗口�[i-window, i)，预测的�i+1 时刻的功率，对应i+1时刻的GTH
        self.prediction_gth = self.original_gth_data[self.window_size + 1: self.window_size + 1 + n_samples]

        # 3. 批量提取目标值（y）：i+1 时刻的功�
        y_seq = y_np[self.window_size + 1: self.window_size + 1 + n_samples].reshape(-1, 1)

        # 4. 特征归一�
        n_samples, n_steps, n_feats = X_seq.shape
        X_reshaped = X_seq.reshape(-1, n_feats)
        X_scaled_reshaped = self.scaler_X.fit_transform(X_reshaped)
        X_scaled = X_scaled_reshaped.reshape(n_samples, n_steps, n_feats)

        # 5. 目标归一�
        y_scaled = self.scaler_y.fit_transform(y_seq)

        # 6. 转换为张�
        X_tensor = torch.FloatTensor(X_scaled)
        y_tensor = torch.FloatTensor(y_scaled)

        # 7. 记录预测时间戳（列表切片�
        self.pred_timestamps = timestamps_list[self.window_size + 1: self.window_size + 1 + n_samples]

        print(f"样本构建完成 | 总样本数: {len(X_tensor)} | 预测时间戳长� {len(self.pred_timestamps)}")
        return X_tensor, y_tensor

    def split_data(self, X, y, test_size=0.2, val_size=0.1):
        """划分数据集（按时间顺序分割）"""
        total = len(X)
        test_idx = int(total * (1 - test_size))
        val_idx = int(test_idx * (1 - val_size))

        X_train, y_train = X[:val_idx], y[:val_idx]
        X_val, y_val = X[val_idx:test_idx], y[val_idx:test_idx]
        X_test, y_test = X[test_idx:], y[test_idx:]

        # 关键修改：分�*预测时刻**的GTH数据
        self.train_gth = self.prediction_gth[:val_idx]
        self.val_gth = self.prediction_gth[val_idx:test_idx]
        self.test_gth = self.prediction_gth[test_idx:]

        # 测试集对应的预测时间�
        self.test_pred_timestamps = self.pred_timestamps[test_idx:]
        print(f"测试集预测时间范� {self.test_pred_timestamps[0]} ~ {self.test_pred_timestamps[-1]}")
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def find_test_sample_idx(self, target_datetime_strs):
        """查找目标时间戳在测试集中的索�"""
        target_timestamps = [pd.to_datetime(ts) for ts in target_datetime_strs]
        sample_idxs = []
        for target_ts in target_timestamps:
            try:
                idx = self.test_pred_timestamps.index(target_ts)
                sample_idxs.append(idx)
                print(f"找到目标时间 {target_ts} 对应的测试集索引: {idx}")
            except ValueError:
                sample_idxs.append(None)
                print(f"未找到目标时�{target_ts}（不在测试集范围内）")
        return sample_idxs

    def inverse_transform_y(self, y_scaled):
        """反归丢�化目标��"""
        return self.scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()

    def get_original_gth_by_batch(self, batch_indices, data_type='train'):
        """根据批次索引获取对应�*预测时刻**G、T、H数据"""
        if data_type == 'train':
            gth_data = self.train_gth[batch_indices]
        elif data_type == 'val':
            gth_data = self.val_gth[batch_indices]
        elif data_type == 'test':
            gth_data = self.test_gth[batch_indices]
        else:
            raise ValueError("data_type must be 'train', 'val', or 'test'")

        # G: Diffuse_Horizontal_Radiation, T: Temperature, H: Humidity
        G = gth_data[:, 0]
        T = gth_data[:, 1]
        H = gth_data[:, 2]
        return G, T, H


# -------------------------- 3. 数据集类（修改：返回预测时刻的GTH�--------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, gth_data):
        self.X = X
        self.y = y
        self.gth_data = gth_data  # 预测时刻的GTH数据 (n_samples, 3)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = self.X[idx]  # (window_size, n_features)
        y = self.y[idx]  # (1,)
        gth = self.gth_data[idx]  # (3,) 预测时刻的G、T、H

        # 拆分G、T、H
        G = gth[0]
        T = gth[1]
        H = gth[2]

        return X, y, G, T, H


# -------------------------- 4. 损失函数（修改：适配单��GTH + 修复语法错误�--------------------------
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
    """计算PICP、PINAW、CWC指标（反归一化后），并返回每个样本的区间宽度"""
    # 反归丢��
    lower = scaler_y.inverse_transform(pred_interval[:, 0].reshape(-1, 1)).flatten()
    upper = scaler_y.inverse_transform(pred_interval[:, 1].reshape(-1, 1)).flatten()
    y_true = scaler_y.inverse_transform(y_true.reshape(-1, 1)).flatten()

    # 关键修改：仅计算指标时约束下界≥0
    lower = np.clip(lower, a_min=0.0, a_max=None)

    # 计算每个样本的区间宽度（反归丢�化后，实际功率单位）
    interval_widths = upper - lower  # 新增：每个样本的区间宽度数组

    # 1. PICP（覆盖率�
    covered = (y_true >= lower) & (y_true <= upper)
    picp = np.mean(covered.astype(float))

    # 2. PIAW（平均区间宽度）
    piaw = np.mean(interval_widths)  # 修改：直接用每个样本的宽度计算均�

    # 3. PINAW（归丢�化区间宽度）
    y_range = np.max(y_true) - np.min(y_true)
    pinaw = piaw / y_range if y_range != 0 else 0.0

    # 4. CWC（综合指标，参��原逻辑�
    if picp >= 0.95:
        cwc = pinaw
    else:
        penalty = np.exp(0.9 * (0.95 - picp))
        cwc = pinaw * (1 + penalty)

    metrics = {"PICP": picp, "PINAW": pinaw, "CWC": cwc, "PIAW": piaw}  # 新增PIAW（平均宽度）
    return metrics, interval_widths  # 修改：返回指标字�+ 每个样本的宽度数�


# -------------------------- 6. 训练器（适配预测时刻的GTH�--------------------------
class EarlyStopping:
    def __init__(self, patience=50, delta=1e-6):
        """
        patience: 连续多少轮无提升就停�
        delta: 朢�小改善幅度，小于这个算没提升
        """
        self.patience = patience
        self.delta = delta
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, current_loss):
        # loss 有明显改�
        if current_loss < self.best_loss - self.delta:
            self.best_loss = current_loss
            self.counter = 0
            return True  # 表示霢�要保存模�
        # loss 没改�
        else:
            self.counter += 1
            print(f"EarlyStopping计数: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return False


class IntervalTrainer:
    def __init__(self, model, device, scaler_y, processor, lr=0.001, loss_params=None):
        self.model = model.to(device)
        self.device = device
        self.scaler_y = scaler_y
        self.processor = processor  # 新增：保存数据处理器
        self.early_stopping = EarlyStopping(
            patience=40,  # 你可以改�0�0
            delta=1e-5
        )
        # 初始化新损失函数（使用指定参数）
        self.criterion = AdjustLoss(**loss_params) if loss_params else AdjustLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        self.train_losses = []
        self.val_losses = []

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        for X, y, G, T, H in train_loader:  # 接收预测时刻的GTH
            X = X.to(self.device)
            y = y.to(self.device)
            G = G.to(self.device)
            T = T.to(self.device)
            H = H.to(self.device)

            pred_future = self.model(X)

            loss = self.criterion(
                pred_future,
                y,
                G, T, H,  # 传入预测时刻的GTH
                self.scaler_y
            )

            self.optimizer.zero_grad()  # 新增：清空梯�
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * X.size(0)

        avg_loss = total_loss / len(train_loader.dataset)
        self.train_losses.append(avg_loss)  # 保存训练损失
        print(f"训练集损� {avg_loss:.6f}")
        return avg_loss

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X, y, G, T, H in val_loader:  # 接收预测时刻的GTH
                X, y = X.to(self.device), y.to(self.device)
                G, T, H = G.to(self.device), T.to(self.device), H.to(self.device)

                pred_interval = self.model(X)
                loss = self.criterion(pred_interval, y, G, T, H, self.scaler_y)  # 传入GTH
                total_loss += loss.item() * X.size(0)

        avg_loss = total_loss / len(val_loader.dataset)
        self.val_losses.append(avg_loss)  # 保存验证损失
        print(f"验证集损� {avg_loss:.6f}")
        return avg_loss

    def train(self, train_loader, val_loader, epochs=50):
        print(f"弢�始训练（{epochs}轮）| 设备: {self.device}")

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            # 训练
            train_loss = self.train_epoch(train_loader)

            # 验证
            if len(val_loader.dataset) > 0:
                val_loss = self.validate(val_loader)
                # EarlyStopping判断（使用验证损失）
                save_flag = self.early_stopping(val_loss)
            else:
                # 无验证集时使用训练损�
                save_flag = self.early_stopping(train_loss)

            if save_flag:
                torch.save(self.model.state_dict(), artifact_path("best_Mamba_Frets_KAN_model.pth"))
                print(f"Saved best model (loss={self.early_stopping.best_loss:.6f})")

            # 如果触发早停
            if self.early_stopping.early_stop:
                print("\n�EarlyStopping触发，训练提前结束！")
                break

            # 学习率更�
            self.scheduler.step()

        print("\\nTraining finished")
        self.plot_loss_curve()

    def plot_loss_curve(self):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_losses, label='训练损失')
        if len(self.val_losses) > 0:
            plt.plot(self.val_losses, label='验证损失')
        plt.xlabel('Epoch')
        plt.ylabel('Adjusted loss')
        plt.title('Training and validation loss')
        plt.legend()
        plt.savefig(artifact_path('mamba_frets_kan_loss_curve.png'), dpi=300)
        plt.show()

    def test(self, test_loader, processor, target_datetime_strs=None):
        self.model.eval()
        all_preds = []
        all_trues = []
        with torch.no_grad():
            for X, y, G, T, H in test_loader:  # 接收预测时刻的GTH
                X, y = X.to(self.device), y.to(self.device)
                pred_future = self.model(X)  # 修正：模型只返回丢�个��

                all_preds.append(pred_future.cpu().numpy())
                all_trues.append(y.cpu().numpy())

        all_preds = np.concatenate(all_preds, axis=0)
        all_trues = np.concatenate(all_trues, axis=0)

        # 计算评价指标 + 每个样本的区间宽�
        metrics, interval_widths = calculate_metrics(all_preds, all_trues, self.scaler_y)

        # 输出评价指标
        print("\n==================== 测试集评价指�====================")
        print(f"PICP: {metrics['PICP']:.4f} (target: 0.95)")
        print(f"PINAW（归丢�化区间宽度）: {metrics['PINAW']:.4f}（越小越好）")

        # 反归丢��
        low = self.scaler_y.inverse_transform(all_preds[:, 0].reshape(-1, 1)).flatten()
        up = self.scaler_y.inverse_transform(all_preds[:, 1].reshape(-1, 1)).flatten()
        true_val = self.scaler_y.inverse_transform(all_trues.reshape(-1, 1)).flatten()

        # 构建 DataFrame
        test_timestamps = processor.test_pred_timestamps
        width_df = pd.DataFrame({
            'timestamp': test_timestamps,
            'low_auto': low,
            'true_value': true_val,
            'up_auto': up,
        })
        width_df.to_csv(artifact_path('Mamba_Frets_KAN_test_results.csv'), index=False, encoding='utf-8')
        print("\n扢�有样本的区间宽度及中心距离已保存� Mamba_Frets_KAN_test_results.csv")

        # 绘制预测结果
        self.plot_default_preds(all_preds[:1000], all_trues[:1000])

        return all_preds, all_trues, interval_widths

    def plot_default_preds(self, preds, trues):
        """绘制�000个样本的区间预测结果（仅绘图时约束下界≥0�"""
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.figure(figsize=(12, 6))

        # 反归丢��
        lower = self.scaler_y.inverse_transform(preds[:, 0].reshape(-1, 1)).flatten()
        upper = self.scaler_y.inverse_transform(preds[:, 1].reshape(-1, 1)).flatten()
        y_true = self.scaler_y.inverse_transform(trues.reshape(-1, 1)).flatten()

        # 关键修改：仅绘图时约束下界≥0
        lower = np.clip(lower, a_min=0.0, a_max=None)

        plt.fill_between(range(len(lower)), lower, upper, color='orange', alpha=0.3, label='预测区间')
        plt.plot(y_true, color='blue', label='True value')
        plt.xlabel('样本索引')
        plt.ylabel('光伏发电功率')
        plt.title('Training and validation loss')
        plt.legend()
        plt.savefig(artifact_path('mamba_frets_kan_interval_preds.png'), dpi=300)
        plt.show()


# -------------------------- 7. 主函数（修改：传入预测时刻的GTH�--------------------------
class EnhancedTimeSeriesProcessor(TimeSeriesProcessor):
    def __init__(self, data_path, window_size=6):
        super().__init__(data_path, window_size)
        self.time_dim = 4

    def build_time_features(self, timestamps):
        ts = pd.DatetimeIndex(timestamps)
        hour = ts.hour.to_numpy(dtype=np.float32)
        month = ts.month.to_numpy(dtype=np.float32)

        hour_angle = 2 * np.pi * hour / 24.0
        month_angle = 2 * np.pi * (month - 1) / 12.0

        return np.stack([
            np.sin(hour_angle),
            np.cos(hour_angle),
            np.sin(month_angle),
            np.cos(month_angle),
        ], axis=-1).astype(np.float32)

    def preprocess(self, df):
        X_np = df[self.features].values
        y_np = df[self.target].values

        self.original_gth_data = df[['Diffuse_Horizontal_Radiation',
                                     'Weather_Temperature_Celsius',
                                     'Weather_Relative_Humidity']].values

        timestamps_list = self.timestamps
        all_time_features = self.build_time_features(timestamps_list)

        n_total = len(X_np)
        n_samples = n_total - self.window_size - 1

        X_seq = np.array([
            X_np[i - self.window_size: i]
            for i in range(self.window_size, self.window_size + n_samples)
        ])
        X_time_seq = np.array([
            all_time_features[i - self.window_size: i]
            for i in range(self.window_size, self.window_size + n_samples)
        ], dtype=np.float32)

        self.prediction_gth = self.original_gth_data[self.window_size + 1: self.window_size + 1 + n_samples]
        y_seq = y_np[self.window_size + 1: self.window_size + 1 + n_samples].reshape(-1, 1)

        n_samples, n_steps, n_feats = X_seq.shape
        X_reshaped = X_seq.reshape(-1, n_feats)
        X_scaled_reshaped = self.scaler_X.fit_transform(X_reshaped)
        X_scaled = X_scaled_reshaped.reshape(n_samples, n_steps, n_feats)

        y_scaled = self.scaler_y.fit_transform(y_seq)

        X_tensor = torch.FloatTensor(X_scaled)
        y_tensor = torch.FloatTensor(y_scaled)
        X_time_tensor = torch.FloatTensor(X_time_seq)

        self.pred_timestamps = timestamps_list[self.window_size + 1: self.window_size + 1 + n_samples]

        print(f"Enhanced samples ready | total samples: {len(X_tensor)} | prediction timestamps: {len(self.pred_timestamps)}")
        return X_tensor, y_tensor, X_time_tensor

    def split_data(self, X, y, X_time, test_size=0.2, val_size=0.1):
        total = len(X)
        test_idx = int(total * (1 - test_size))
        val_idx = int(test_idx * (1 - val_size))

        X_train, y_train = X[:val_idx], y[:val_idx]
        X_val, y_val = X[val_idx:test_idx], y[val_idx:test_idx]
        X_test, y_test = X[test_idx:], y[test_idx:]

        X_time_train = X_time[:val_idx]
        X_time_val = X_time[val_idx:test_idx]
        X_time_test = X_time[test_idx:]

        self.train_gth = self.prediction_gth[:val_idx]
        self.val_gth = self.prediction_gth[val_idx:test_idx]
        self.test_gth = self.prediction_gth[test_idx:]

        self.test_pred_timestamps = self.pred_timestamps[test_idx:]
        print(f"Enhanced test timestamps: {self.test_pred_timestamps[0]} ~ {self.test_pred_timestamps[-1]}")
        return (X_train, y_train, X_time_train), (X_val, y_val, X_time_val), (X_test, y_test, X_time_test)


class EnhancedTimeSeriesDataset(Dataset):
    def __init__(self, X, y, x_time, gth_data):
        self.X = X
        self.y = y
        self.x_time = x_time
        self.gth_data = gth_data

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = self.X[idx]
        y = self.y[idx]
        x_time = self.x_time[idx]
        gth = self.gth_data[idx]

        G = gth[0]
        T = gth[1]
        H = gth[2]

        return X, y, x_time, G, T, H


class EnhancedIntervalTrainer(IntervalTrainer):
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        for X, y, x_time, G, T, H in train_loader:
            X = X.to(self.device)
            y = y.to(self.device)
            x_time = x_time.to(self.device)
            G = G.to(self.device)
            T = T.to(self.device)
            H = H.to(self.device)

            pred_future = self.model(X, x_time)

            loss = self.criterion(pred_future, y, G, T, H, self.scaler_y)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * X.size(0)

        avg_loss = total_loss / len(train_loader.dataset)
        self.train_losses.append(avg_loss)
        print(f"Enhanced train loss: {avg_loss:.6f}")
        return avg_loss

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X, y, x_time, G, T, H in val_loader:
                X, y = X.to(self.device), y.to(self.device)
                x_time = x_time.to(self.device)
                G, T, H = G.to(self.device), T.to(self.device), H.to(self.device)

                pred_interval = self.model(X, x_time)
                loss = self.criterion(pred_interval, y, G, T, H, self.scaler_y)
                total_loss += loss.item() * X.size(0)

        avg_loss = total_loss / len(val_loader.dataset)
        self.val_losses.append(avg_loss)
        print(f"Enhanced val loss: {avg_loss:.6f}")
        return avg_loss

    def test(self, test_loader, processor, target_datetime_strs=None):
        self.model.eval()
        all_preds = []
        all_trues = []
        with torch.no_grad():
            for X, y, x_time, G, T, H in test_loader:
                X, y = X.to(self.device), y.to(self.device)
                x_time = x_time.to(self.device)
                pred_future = self.model(X, x_time)

                all_preds.append(pred_future.cpu().numpy())
                all_trues.append(y.cpu().numpy())

        all_preds = np.concatenate(all_preds, axis=0)
        all_trues = np.concatenate(all_trues, axis=0)

        metrics, interval_widths = calculate_metrics(all_preds, all_trues, self.scaler_y)

        print("\n==================== Enhanced Test Metrics ====================")
        print(f"PICP: {metrics['PICP']:.4f} (target: 0.95)")
        print(f"PINAW: {metrics['PINAW']:.4f} (lower is better)")

        low = self.scaler_y.inverse_transform(all_preds[:, 0].reshape(-1, 1)).flatten()
        up = self.scaler_y.inverse_transform(all_preds[:, 1].reshape(-1, 1)).flatten()
        true_val = self.scaler_y.inverse_transform(all_trues.reshape(-1, 1)).flatten()

        test_timestamps = processor.test_pred_timestamps
        width_df = pd.DataFrame({
            'timestamp': test_timestamps,
            'low_auto': low,
            'true_value': true_val,
            'up_auto': up,
        })
        width_df.to_csv(artifact_path('Mamba_Frets_KAN_test_results.csv'), index=False, encoding='utf-8')
        print("\nSaved enhanced test predictions to Mamba_Frets_KAN_test_results.csv")

        self.plot_default_preds(all_preds[:1000], all_trues[:1000])

        return all_preds, all_trues, interval_widths


def main():
    # 配置参数（匹配指定的seq_len=12�
    config = {
        'data_path': artifact_path('daytime_6-18_dataset.csv'),
        'batch_size': 1024,
        'window_size': 12,  # �seq_len=12
        'd_model': 128,  # �d_model=64
        'n_heads': 16,
        'e_layers': 2,
        'd_layers': 1,
        'lr': 4e-5,
        'epochs': 100,
        'test_size': 0.2,
        'val_size': 0.0,
        # 损失函数参数（补充lamda_phy，避免参数缺失警告）
        'loss_params': {
            'k1': 40,
            'k2': 300,
            'lamda1': 5,
            'u': -3,
            'a': 0.95,
            'M': 130,
            'lamda_phy': 0.1  # 补充缺失参数
        }
    }

    # 目标时刻
    target_datetime_strs = [
        '2022-06-01 09:00:00',
        '2022-06-01 12:00:00',
        '2022-06-01 16:00:00'
    ]

    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 1. 数据处理（window_size=12�
    processor = EnhancedTimeSeriesProcessor(
        data_path=config['data_path'],
        window_size=config['window_size']
    )
    df = processor.load_data()
    X, y, X_time = processor.preprocess(df)
    (X_train, y_train, X_time_train), (X_val, y_val, X_time_val), (X_test, y_test, X_time_test) = processor.split_data(
        X, y, X_time, test_size=config['test_size'], val_size=config['val_size']
    )
    n_features = len(processor.features)
    print(f"特征� {n_features} | 训练样本: {len(X_train)} | 验证样本: {len(X_val)} | 测试样本: {len(X_test)}")

    # 2. 数据加载器（修改：传入预测时刻的GTH数据�
    train_dataset = EnhancedTimeSeriesDataset(X_train, y_train, X_time_train, processor.train_gth)
    val_dataset = EnhancedTimeSeriesDataset(X_val, y_val, X_time_val, processor.val_gth)
    test_dataset = EnhancedTimeSeriesDataset(X_test, y_test, X_time_test, processor.test_gth)

    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True,
        num_workers=4, pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False,
        num_workers=4, pin_memory=(device.type == 'cuda')
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config['batch_size'], shuffle=False,
        num_workers=4, pin_memory=(device.type == 'cuda')
    )
    train_power = df["Active_Power"].values

    minPV = train_power.min()
    maxPV = train_power.max()

    print("\n=== 全局阈��统计完�===")
    print("minPV =", minPV)
    print("maxPV =", maxPV)

    model = IntervalMamba(
        n_features=n_features,
        seq_len=config['window_size'],
        time_dim=processor.time_dim,
        d_state=16,
        frets_embed_size=64,
        frets_hidden_size=64,
        target_idx=-1
    )

    # 4. 训练与测�
    trainer = EnhancedIntervalTrainer(
        model=model,
        device=device,
        scaler_y=processor.scaler_y,
        processor=processor,
        lr=config['lr'],
        loss_params=config['loss_params']
    )
    # 训练模型（注释掉则直接加载预训练模型�
    trainer.train(train_loader, val_loader, epochs=config['epochs'])

    # 加载朢�优模型测�
    model.load_state_dict(torch.load(artifact_path("best_Mamba_Frets_KAN_model.pth"), map_location=device))
    all_preds, all_trues, interval_widths = trainer.test(test_loader, processor=processor,
                                                         target_datetime_strs=target_datetime_strs)


if __name__ == '__main__':
    main()


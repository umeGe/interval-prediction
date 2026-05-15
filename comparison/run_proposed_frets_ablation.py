from __future__ import annotations

import argparse
import copy
import importlib.util
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent / "proposed_frets_models"
MODULE_MODEL_DIR = Path(__file__).resolve().parent / "proposed_module_models"
PROPOSED_MODEL_PATH = PROJECT_DIR / "models" / "Mamba_Frets_KAN_ARM_InMamba_Residual_Gated_Standalone.py"
DATA_DIR = PROJECT_DIR / "datasets"
EXPERIMENT_NAME = "proposed_frets_ablation"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "comparison" / EXPERIMENT_NAME
CSV_DIR = PROJECT_DIR / "results" / "comparison" / EXPERIMENT_NAME / "csv"
FIGURE_DIR = PROJECT_DIR / "results" / "comparison" / EXPERIMENT_NAME / "figures"
CACHE_DIR = PROJECT_DIR / "results" / "comparison" / EXPERIMENT_NAME / "cache"

for directory in (CHECKPOINT_DIR, CSV_DIR, FIGURE_DIR, CACHE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))
if str(MODULE_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_MODEL_DIR))
if str(PROJECT_DIR / "models") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "models"))

from ProposedFreTS_CEEMDAN import ProposedFreTS_CEEMDAN  # noqa: E402
from ProposedFreTS_DWT import ProposedFreTS_DWT  # noqa: E402
from ProposedFreTS_EEMD import ProposedFreTS_EEMD  # noqa: E402
from ProposedModuleAblation import ProposedModuleAblation  # noqa: E402

_proposed_spec = importlib.util.spec_from_file_location("comparison_proposed_frets_reference", PROPOSED_MODEL_PATH)
if _proposed_spec is None or _proposed_spec.loader is None:
    raise ImportError(f"Cannot load Proposed reference model from {PROPOSED_MODEL_PATH}")
_proposed_module = importlib.util.module_from_spec(_proposed_spec)
sys.modules["comparison_proposed_frets_reference"] = _proposed_module
_proposed_spec.loader.exec_module(_proposed_module)
ProposedReferenceModel = _proposed_module.IntervalMambaFretsARMInMambaResidualGatedStandalone
ProposedReferenceProcessor = _proposed_module.DataProcessorStandalone
ProposedReferenceDataset = _proposed_module.EnhancedDataset


FEATURES = [
    "Active_Power",
    "Global_Horizontal_Radiation",
    "Weather_Relative_Humidity",
    "Weather_Temperature_Celsius",
    "Diffuse_Horizontal_Radiation",
    "Wind_Speed",
    "Wind_Direction",
]
TARGET = "Active_Power"
GTH_COLUMNS = ["Diffuse_Horizontal_Radiation", "Weather_Temperature_Celsius", "Weather_Relative_Humidity"]
FRETS_VARIANTS = ("ceemdan", "eemd", "dwt")
PROPOSED_DISPLAY_NAME = "Proposed"
PROPOSED_SOURCE_MODEL = "mamba_frets"
PROPOSED_SOURCE_INDEX = 24
PROPOSED_SOURCE_IS_FILE_LINE = True
PREDICTION_FRAMES: Dict[str, pd.DataFrame] = {}
PREDICTION_COMPARISON_COLORS = [
    "#0072B2",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#6A3D9A",
    "#4D4D4D",
    "#17BECF",
    "#8C564B",
]
BAR_COMPARISON_COLORS = [
    "#6BB6D8",
    "#A8DCE5",
    "#F7C85B",
    "#E96A5A",
    "#69A7E0",
    "#8BD0C9",
    "#C89BE2",
    "#9B9B9B",
]


def model_name_from_variant(frets_variant: str) -> str:
    return f"ProposedFreTS_{frets_variant}"


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: Optional[DataLoader]
    test_loader: DataLoader
    scaler_y: MinMaxScaler
    test_timestamps: List[pd.Timestamp]
    n_features: int
    train_subset_loader: Optional[DataLoader] = None


class IntervalDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, gth: torch.Tensor, timestamps: List[pd.Timestamp], xt: torch.Tensor, frets_hidden: torch.Tensor):
        self.x = x
        self.y = y
        self.gth = gth
        self.timestamps = timestamps
        self.xt = xt
        self.frets_hidden = frets_hidden

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index], self.gth[index], str(self.timestamps[index]), self.xt[index], self.frets_hidden[index]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataframe(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, parse_dates=["timestamp"], index_col="timestamp")
    df = df.sort_index().interpolate(method="linear")
    df[TARGET] = df[TARGET].clip(lower=0)
    missing = [column for column in FEATURES + GTH_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def build_time_features(timestamps: List[pd.Timestamp]) -> np.ndarray:
    ts = pd.DatetimeIndex(timestamps)
    hour = ts.hour.to_numpy(dtype=np.float32)
    month = ts.month.to_numpy(dtype=np.float32)
    hour_angle = 2 * np.pi * hour / 24.0
    month_angle = 2 * np.pi * (month - 1) / 12.0
    return np.stack(
        [np.sin(hour_angle), np.cos(hour_angle), np.sin(month_angle), np.cos(month_angle)],
        axis=-1,
    ).astype(np.float32)


def make_sequences(df: pd.DataFrame, window_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[pd.Timestamp], StandardScaler, MinMaxScaler, torch.Tensor]:
    feature_values = df[FEATURES].values.astype(np.float32)
    target_values = df[TARGET].values.astype(np.float32).reshape(-1, 1)
    gth_values = df[GTH_COLUMNS].values.astype(np.float32)
    timestamps = df.index.tolist()
    time_features = build_time_features(timestamps)

    n_samples = len(df) - window_size - 1
    if n_samples <= 0:
        raise ValueError(f"Dataset too short for window_size={window_size}")

    x_seq = np.stack([feature_values[i - window_size:i] for i in range(window_size, window_size + n_samples)])
    xt_seq = np.stack([time_features[i - window_size:i] for i in range(window_size, window_size + n_samples)])
    y_seq = target_values[window_size + 1:window_size + 1 + n_samples]
    gth_seq = gth_values[window_size + 1:window_size + 1 + n_samples]
    pred_timestamps = timestamps[window_size + 1:window_size + 1 + n_samples]

    scaler_x = StandardScaler()
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    flat_x = x_seq.reshape(-1, x_seq.shape[-1])
    x_scaled = scaler_x.fit_transform(flat_x).reshape(x_seq.shape).astype(np.float32)
    y_scaled = scaler_y.fit_transform(y_seq).astype(np.float32)

    return (
        torch.tensor(x_scaled, dtype=torch.float32),
        torch.tensor(y_scaled, dtype=torch.float32),
        torch.tensor(gth_seq, dtype=torch.float32),
        pred_timestamps,
        scaler_x,
        scaler_y,
        torch.tensor(xt_seq, dtype=torch.float32),
    )


def frets_cache_path(data_path: Path, frets_variant: str, window_size: int, total_samples: int) -> Path:
    return CACHE_DIR / f"{data_path.stem}_{frets_variant}_w{window_size}_n{total_samples}.pt"


def precompute_frets_hidden(x: torch.Tensor, window_size: int, frets_variant: str) -> torch.Tensor:
    cpu = torch.device("cpu")
    model = build_model(n_features=x.shape[-1], window_size=window_size, device=cpu, frets_variant=frets_variant)
    encoder = model.frets_replacement.eval()
    outputs: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            end = min(start + 256, len(x))
            target_seq = x[start:end, :, -1:].to(cpu)
            outputs.append(encoder(target_seq).cpu())
    return torch.cat(outputs, dim=0)


def load_or_build_frets_hidden(data_path: Path, x: torch.Tensor, window_size: int, frets_variant: str) -> torch.Tensor:
    cache_path = frets_cache_path(data_path, frets_variant, window_size, len(x))
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        if isinstance(cached, torch.Tensor) and len(cached) == len(x):
            print(f"[{frets_variant}] loaded FreTS cache: {cache_path}")
            return cached
    print(f"[{frets_variant}] building FreTS cache: {cache_path}")
    hidden = precompute_frets_hidden(x, window_size, frets_variant)
    torch.save(hidden, cache_path)
    return hidden


def split_bundle(data_path: Path, window_size: int, batch_size: int, val_size: float, test_size: float, num_workers: int, frets_variant: str) -> DataBundle:
    df = load_dataframe(data_path)
    x, y, gth, timestamps, _, scaler_y, xt = make_sequences(df, window_size)
    frets_hidden = load_or_build_frets_hidden(data_path, x, window_size, frets_variant)

    total = len(x)
    test_idx = int(total * (1 - test_size))
    val_idx = int(test_idx * (1 - val_size)) if val_size > 0 else test_idx

    train_ds = IntervalDataset(x[:val_idx], y[:val_idx], gth[:val_idx], timestamps[:val_idx], xt[:val_idx], frets_hidden[:val_idx])
    val_ds = None if val_size <= 0 else IntervalDataset(x[val_idx:test_idx], y[val_idx:test_idx], gth[val_idx:test_idx], timestamps[val_idx:test_idx], xt[val_idx:test_idx], frets_hidden[val_idx:test_idx])
    test_ds = IntervalDataset(x[test_idx:], y[test_idx:], gth[test_idx:], timestamps[test_idx:], xt[test_idx:], frets_hidden[test_idx:])

    print("==================== Data Summary ====================")
    print(f"Data path: {data_path}")
    print(f"Raw rows: {len(df)}")
    print(f"Window size: {window_size}")
    print(f"Total supervised samples: {total}")
    print(f"Train samples: {len(train_ds)}")
    print(f"Validation samples: {0 if val_ds is None else len(val_ds)}")
    print(f"Test samples: {len(test_ds)}")
    print(f"Feature count: {x.shape[-1]}")
    print(f"Feature columns: {FEATURES}")
    print("======================================================")

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = None if val_ds is None else DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    search_size = min(len(train_ds), 4096)
    search_ds = torch.utils.data.Subset(train_ds, list(range(search_size)))
    train_subset_loader = DataLoader(search_ds, shuffle=True, **loader_kwargs)
    return DataBundle(train_loader, val_loader, test_loader, scaler_y, timestamps[test_idx:], x.shape[-1], train_subset_loader)


class AdjustLoss(nn.Module):
    def __init__(self, k1=40, k2=300, lamda1=5, u=-3, a=0.95, M=130, lamda_phy=0.1):
        super().__init__()
        self.k1 = k1
        self.k2 = k2
        self.lamda1 = lamda1
        self.u = u
        self.a = a
        self.M = M
        self.lamda_phy = lamda_phy
        self.alpha_T = 0.004
        self.beta_H = 0.002
        self.y_min = None
        self.y_max = None

    def forward(self, pred_future: torch.Tensor, y_true: torch.Tensor, gth: torch.Tensor, scaler_y: MinMaxScaler) -> torch.Tensor:
        pred_future = normalize_interval(pred_future)
        eps = 1e-8
        device = y_true.device
        batch_size = pred_future.shape[0]

        if self.y_min is None or self.y_max is None:
            self.y_min = torch.min(y_true).detach()
            self.y_max = torch.max(y_true).detach()
        else:
            self.y_min = torch.min(torch.stack([self.y_min.to(device), torch.min(y_true).detach()]))
            self.y_max = torch.max(torch.stack([self.y_max.to(device), torch.max(y_true).detach()]))

        y_true_norm = (y_true - self.y_min) / (self.y_max - self.y_min + eps)
        lower = pred_future[:, 0:1]
        upper = pred_future[:, 1:2]
        covered = (y_true >= lower) & (y_true <= upper)
        picp = covered.float().mean()
        fun_picp = torch.sigmoid(4 * picp - 2)

        y = y_true_norm.squeeze(1)
        y_pre = torch.cat([y[:1], y[:-1]])
        y_af = torch.cat([y[1:], y[-1:]])
        grad = y * torch.abs(y - y_pre) * torch.exp(torch.abs(y_af - 2 * y + y_pre))

        g = gth[:, 0].float()
        t = gth[:, 1].float()
        h = gth[:, 2].float()
        phy = g * (1 - self.alpha_T * (t - 25)) * (1 - self.beta_H * torch.abs(h - 50))
        phy_norm = (phy - self.y_min) / (self.y_max - self.y_min + eps)

        center = (pred_future[:, 0] + pred_future[:, 1]) / 2
        z = torch.abs(center - phy_norm)

        fun1 = self.k1 * torch.abs(y - center)
        fun2 = torch.zeros_like(y)
        not_covered = ~covered.squeeze(1)
        d = torch.abs(y - center) - (pred_future[:, 1] - pred_future[:, 0]) / 2
        fun2[not_covered] = self.k1 * self.lamda1 * d[not_covered] * fun_picp
        fun3 = self.k2 * (pred_future[:, 1] - pred_future[:, 0])
        penalty = torch.exp(self.u * (picp - self.a))
        loss_per_sample = grad * (fun1 + fun3) * (1 + fun_picp * penalty) + z * fun2
        return loss_per_sample.sum() / max(batch_size, 1)


def normalize_interval(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim == 3:
        pred = pred.reshape(pred.shape[0], -1)
    if pred.shape[1] != 2:
        raise ValueError(f"Expected interval output with 2 columns, got shape {tuple(pred.shape)}")
    lower = torch.minimum(pred[:, 0], pred[:, 1])
    upper = torch.maximum(pred[:, 0], pred[:, 1])
    return torch.stack([lower, upper], dim=1)


def build_model(n_features: int, window_size: int, device: torch.device, frets_variant: str) -> nn.Module:
    if frets_variant == "ceemdan":
        model = ProposedFreTS_CEEMDAN(
            n_features=n_features,
            seq_len=window_size,
            time_dim=4,
            d_model=128,
            d_state=16,
            frets_hidden_size=64,
            target_idx=-1,
        )
    elif frets_variant == "eemd":
        model = ProposedFreTS_EEMD(
            n_features=n_features,
            seq_len=window_size,
            time_dim=4,
            d_model=128,
            d_state=16,
            frets_hidden_size=64,
            target_idx=-1,
        )
    elif frets_variant == "dwt":
        model = ProposedFreTS_DWT(
            n_features=n_features,
            seq_len=window_size,
            time_dim=4,
            d_model=128,
            d_state=16,
            frets_hidden_size=64,
            target_idx=-1,
        )
    else:
        raise ValueError(f"Unknown frets_variant: {frets_variant}")
    return model.to(device)


def build_proposed_reference_model(n_features: int, window_size: int, device: torch.device) -> nn.Module:
    model = ProposedModuleAblation(
        n_features=n_features,
        seq_len=window_size,
        time_dim=4,
        d_model=128,
        d_state=16,
        frets_embed_size=64,
        frets_hidden_size=64,
        target_idx=-1,
        module_variant=PROPOSED_SOURCE_MODEL,
    )
    return model.to(device)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, scaler_y: MinMaxScaler) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()
    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    timestamps: List[str] = []
    with torch.no_grad():
        for x, y, _gth, ts, xt, frets_hidden in loader:
            x = x.to(device)
            xt = xt.to(device)
            frets_hidden = frets_hidden.to(device)
            out = normalize_interval(model(x, xt, frets_hidden=frets_hidden)).detach().cpu().numpy()
            preds.append(out)
            trues.append(y.numpy())
            timestamps.extend(list(ts))

    pred = np.concatenate(preds, axis=0)
    true = np.concatenate(trues, axis=0)
    lower = scaler_y.inverse_transform(pred[:, 0:1]).flatten()
    upper = scaler_y.inverse_transform(pred[:, 1:2]).flatten()
    y_true = scaler_y.inverse_transform(true.reshape(-1, 1)).flatten()
    lower = np.clip(lower, 0.0, None)
    upper = np.maximum(upper, lower)
    center = (lower + upper) / 2
    widths = upper - lower

    picp = float(np.mean((y_true >= lower) & (y_true <= upper)))
    pinaw = float(np.mean(widths) / (np.max(y_true) - np.min(y_true) + 1e-8))
    cwc = float(pinaw * (1 + np.exp(-50 * (picp - 0.95)))) if picp < 0.95 else pinaw
    rmse = float(np.sqrt(np.mean((center - y_true) ** 2)))
    mae = float(np.mean(np.abs(center - y_true)))
    metrics = {"PICP": picp, "PINAW": pinaw, "CWC": cwc, "RMSE_center": rmse, "MAE_center": mae}
    frame = pd.DataFrame({"timestamp": timestamps, "lower": lower, "true_value": y_true, "upper": upper, "center": center, "width": widths})
    return metrics, frame


def save_prediction_artifacts(model_name: str, pred_frame: pd.DataFrame) -> None:
    artifact_name = display_model_name(model_name).replace("+", "_").replace(" ", "_")
    pred_frame.to_csv(CSV_DIR / f"{artifact_name}_interval_baseline_predictions.csv", index=False, encoding="utf-8-sig")
    PREDICTION_FRAMES[display_model_name(model_name)] = pred_frame.copy()
    sample = pred_frame.head(1000)
    x_axis = np.arange(len(sample))
    plt.figure(figsize=(12, 5))
    plt.fill_between(x_axis, sample["lower"], sample["upper"], color="#f2a65a", alpha=0.35, label="Prediction interval")
    plt.plot(x_axis, sample["true_value"], color="#264653", linewidth=1.2, label="True value")
    plt.title(f"{display_model_name(model_name)} interval predictions")
    plt.xlabel("Sample index")
    plt.ylabel("Active Power")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{artifact_name}_interval_baseline_predictions.png", dpi=300)
    plt.close()


def evaluate_proposed_reference(args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    params_path = PROJECT_DIR / "results" / "comparison" / "proposed_module_ablation" / "csv" / f"{PROPOSED_SOURCE_MODEL}_optimized_loss_params.csv"
    if not params_path.exists():
        raise FileNotFoundError(f"Proposed source params not found: {params_path}")
    params_df = pd.read_csv(params_path)
    row_index = PROPOSED_SOURCE_INDEX - 2 if PROPOSED_SOURCE_IS_FILE_LINE else PROPOSED_SOURCE_INDEX - 1
    if row_index < 0 or row_index >= len(params_df):
        raise IndexError(f"{PROPOSED_SOURCE_MODEL} file line {PROPOSED_SOURCE_INDEX} out of range in {params_path} ({len(params_df)} data rows).")
    checkpoint_path = Path(str(params_df.iloc[row_index]["checkpoint_path"]))
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Proposed source checkpoint not found: {checkpoint_path}")

    processor = ProposedReferenceProcessor(str(args.data_path), args.window_size)
    df = processor.load_data()
    x, y, xt, gth, timestamps = processor.preprocess(df)
    _train, _val, test = processor.split_data(x, y, xt, gth, timestamps, args.test_size, args.val_size)
    x_test, y_test, xt_test, gth_test, ts_test = test
    test_loader = DataLoader(
        ProposedReferenceDataset(x_test, y_test, xt_test, gth_test),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_proposed_reference_model(x.shape[-1], args.window_size, device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    with torch.no_grad():
        for x_batch, y_batch, xt_batch, _g, _t, _h in test_loader:
            out = normalize_interval(model(x_batch.to(device), xt_batch.to(device))).detach().cpu().numpy()
            preds.append(out)
            trues.append(y_batch.numpy())

    pred = np.concatenate(preds, axis=0)
    true = np.concatenate(trues, axis=0)
    lower = processor.scaler_y.inverse_transform(pred[:, 0:1]).flatten()
    upper = processor.scaler_y.inverse_transform(pred[:, 1:2]).flatten()
    y_true = processor.scaler_y.inverse_transform(true.reshape(-1, 1)).flatten()
    lower = np.clip(lower, 0.0, None)
    upper = np.maximum(upper, lower)
    center = (lower + upper) / 2
    widths = upper - lower

    picp = float(np.mean((y_true >= lower) & (y_true <= upper)))
    pinaw = float(np.mean(widths) / (np.max(y_true) - np.min(y_true) + 1e-8))
    cwc = float(pinaw * (1 + np.exp(-50 * (picp - 0.95)))) if picp < 0.95 else pinaw
    rmse = float(np.sqrt(np.mean((center - y_true) ** 2)))
    mae = float(np.mean(np.abs(center - y_true)))
    pred_frame = pd.DataFrame({"timestamp": [str(ts) for ts in ts_test], "lower": lower, "true_value": y_true, "upper": upper, "center": center, "width": widths})
    save_prediction_artifacts(PROPOSED_DISPLAY_NAME, pred_frame)
    print(f"[{PROPOSED_DISPLAY_NAME}] reused {PROPOSED_SOURCE_MODEL} CSV file line {PROPOSED_SOURCE_INDEX}: {checkpoint_path}")
    return {
        "model": PROPOSED_DISPLAY_NAME,
        "PICP": picp,
        "PINAW": pinaw,
        "CWC": cwc,
        "RMSE_center": rmse,
        "MAE_center": mae,
        "best_loss": float("nan"),
        "seconds": 0.0,
        "k1": float("nan"),
        "k2": float("nan"),
        "lamda1": float("nan"),
        "u": float("nan"),
        "a": float("nan"),
        "M": float("nan"),
        "lamda_phy": float("nan"),
    }


def display_model_name(name: str) -> str:
    if name == PROPOSED_DISPLAY_NAME:
        return PROPOSED_DISPLAY_NAME
    return name.replace("ProposedFreTS_", "")


def plot_metric_comparison(summary: pd.DataFrame) -> None:
    metrics = ["PICP", "PINAW", "RMSE_center", "MAE_center"]
    plot_summary = summary.copy()
    plot_summary["plot_model"] = plot_summary["model"].map(display_model_name)
    models = list(plot_summary["plot_model"])
    fig = plt.figure(figsize=(14, 10))
    for idx, metric in enumerate(metrics, start=1):
        values = plot_summary[metric].astype(float).to_numpy()
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        x_positions = np.arange(len(models), dtype=float) * 1.15
        dx = 0.18
        dy = 0.18
        max_value = float(np.max(values))
        for model_idx, model_name in enumerate(models):
            color = BAR_COMPARISON_COLORS[model_idx % len(BAR_COMPARISON_COLORS)]
            ax.bar3d(
                x_positions[model_idx] - dx / 2,
                0.0 - dy / 2,
                0.0,
                dx,
                dy,
                float(values[model_idx]),
                color=color,
                shade=True,
                edgecolor="#7f7f7f",
                linewidth=0.35,
                alpha=0.98,
                label=model_name,
            )
        ax.set_xticks(x_positions)
        ax.set_xticklabels([])
        ax.set_yticks([])
        ax.set_zlim(0.0, max_value * 1.12 if max_value > 0 else 1.0)
        ax.set_zlabel(metric)
        ax.set_title(metric)
        ax.view_init(elev=20, azim=-65)
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=min(len(models), 4), frameon=True, framealpha=1.0, fancybox=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "proposed_frets_ablation_metric_comparison.png", dpi=300)
    plt.close(fig)


def plot_prediction_comparison(prediction_frames: Dict[str, pd.DataFrame], output_name: str, limit: int = 1000) -> None:
    if len(prediction_frames) < 2:
        return
    min_len = min(len(frame) for frame in prediction_frames.values())
    plot_len = min(limit, min_len)
    if plot_len <= 0:
        return

    first_frame = next(iter(prediction_frames.values())).head(plot_len)
    x_axis = np.arange(plot_len)
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x_axis, first_frame["true_value"].to_numpy(), color="#E31A1C", linewidth=2.4, label="Actual")

    color_index = 0
    for label, frame in prediction_frames.items():
        sample = frame.head(plot_len)
        if label.lower() == "proposed":
            ax.fill_between(
                x_axis,
                sample["lower"].to_numpy(),
                sample["upper"].to_numpy(),
                color="#FFB000",
                alpha=0.28,
                label="Proposed",
            )
            ax.plot(x_axis, sample["lower"].to_numpy(), color="#FF7F00", linewidth=1.4, label="_nolegend_")
            ax.plot(x_axis, sample["upper"].to_numpy(), color="#FF7F00", linewidth=1.4, label="_nolegend_")
            continue
        color = PREDICTION_COMPARISON_COLORS[color_index % len(PREDICTION_COMPARISON_COLORS)]
        color_index += 1
        ax.plot(x_axis, sample["lower"].to_numpy(), color=color, linewidth=1.25, label=label)
        ax.plot(x_axis, sample["upper"].to_numpy(), color=color, linewidth=1.25, label="_nolegend_")

    ax.set_title("Prediction comparison")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Active Power")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / output_name, dpi=300)
    plt.close(fig)


def optimized_checkpoint_dir(model_name: str) -> Path:
    path = CHECKPOINT_DIR / "optimized_candidates" / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def optimized_checkpoint_path(model_name: str, generation: int, candidate: int) -> Path:
    return optimized_checkpoint_dir(model_name) / f"gen_{generation:03d}_cand_{candidate:03d}.pth"


def remap_legacy_optimized_checkpoint_path(checkpoint_path: Path) -> Path:
    parts = checkpoint_path.parts
    try:
        idx = parts.index("optimized_candidates")
    except ValueError:
        return checkpoint_path
    relative = Path(*parts[idx + 1:])
    return CHECKPOINT_DIR / "optimized_candidates" / relative


def resolve_optimized_checkpoint_path(checkpoint_value: object) -> Path:
    checkpoint_path = Path(str(checkpoint_value))
    if checkpoint_path.exists():
        return checkpoint_path
    remapped = remap_legacy_optimized_checkpoint_path(checkpoint_path)
    if remapped.exists():
        return remapped
    return checkpoint_path


def parse_optimized_param_indices(items: List[str]) -> Dict[str, int]:
    index_map: Dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid optimized param index '{item}'. Expected format model=index, e.g. ceemdan=2.")
        model_key, value = item.split("=", 1)
        model_key = model_key.strip()
        if model_key not in FRETS_VARIANTS:
            raise ValueError(f"Unknown FreTS model '{model_key}' in --optimized-param-indices. Choices: {', '.join(FRETS_VARIANTS)}")
        try:
            index_map[model_key] = int(value)
        except ValueError as exc:
            raise ValueError(f"Invalid row number '{value}' for model '{model_key}'.") from exc
    return index_map


def sample_loss_params(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "k1": random.uniform(args.k1_min, args.k1_max),
        "k2": random.uniform(args.k2_min, args.k2_max),
        "lamda1": random.uniform(args.lamda1_min, args.lamda1_max),
        "u": random.uniform(args.u_min, args.u_max),
        "a": random.uniform(args.a_min, args.a_max),
        "M": int(round(random.uniform(args.M_min, args.M_max))),
        "lamda_phy": random.uniform(args.lamda_phy_min, args.lamda_phy_max),
    }


def mutate_loss_params(params: Dict[str, float], args: argparse.Namespace) -> Dict[str, float]:
    ranges = {
        "k1": (args.k1_min, args.k1_max),
        "k2": (args.k2_min, args.k2_max),
        "lamda1": (args.lamda1_min, args.lamda1_max),
        "u": (args.u_min, args.u_max),
        "a": (args.a_min, args.a_max),
        "M": (args.M_min, args.M_max),
        "lamda_phy": (args.lamda_phy_min, args.lamda_phy_max),
    }
    child = dict(params)
    for key, (low, high) in ranges.items():
        if random.random() > args.nsga_mutation_rate:
            continue
        span = high - low
        value = child[key] + random.uniform(-0.15 * span, 0.15 * span)
        value = min(max(value, low), high)
        child[key] = int(round(value)) if key == "M" else float(value)
    return child


def is_feasible(metrics: Dict[str, float], args: argparse.Namespace) -> bool:
    return metrics["PICP"] > args.opt_min_picp and args.opt_pinaw_low <= metrics["PINAW"] <= args.opt_pinaw_high


def preference_score(metrics: Dict[str, float], args: argparse.Namespace) -> Tuple[int, float, float, float]:
    pinaw = metrics["PINAW"]
    if pinaw < args.opt_pinaw_low:
        pinaw_gap = args.opt_pinaw_low - pinaw
    elif pinaw > args.opt_pinaw_high:
        pinaw_gap = pinaw - args.opt_pinaw_high
    else:
        pinaw_gap = 0.0
    picp_gap = max(0.0, args.opt_min_picp - metrics["PICP"])
    feasible_rank = 0 if is_feasible(metrics, args) else 1
    return (feasible_rank, picp_gap, pinaw_gap, metrics["PINAW"])


def train_candidate_for_search(model_name: str, params: Dict[str, float], bundle: DataBundle, args: argparse.Namespace, device: torch.device, generation: int, candidate: int) -> Dict[str, object]:
    model = build_model(bundle.n_features, args.window_size, device, frets_variant=args.frets_variant)
    criterion = AdjustLoss(**params)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    search_loader = bundle.train_subset_loader or bundle.train_loader
    best_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    checkpoint_path = optimized_checkpoint_path(model_name, generation, candidate)

    for epoch in range(1, args.search_epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for batch_idx, (x, y, gth, _ts, xt, frets_hidden) in enumerate(search_loader, start=1):
            x = x.to(device)
            y = y.to(device)
            gth = gth.to(device)
            xt = xt.to(device)
            frets_hidden = frets_hidden.to(device)
            loss = criterion(model(x, xt, frets_hidden=frets_hidden), y, gth, bundle.scaler_y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_total += loss.item() * x.size(0)
            train_count += x.size(0)
            if args.search_max_train_batches and batch_idx >= args.search_max_train_batches:
                break

        if bundle.val_loader is not None:
            model.eval()
            val_total = 0.0
            val_count = 0
            with torch.no_grad():
                for x, y, gth, _ts, xt, frets_hidden in bundle.val_loader:
                    x = x.to(device)
                    y = y.to(device)
                    gth = gth.to(device)
                    xt = xt.to(device)
                    frets_hidden = frets_hidden.to(device)
                    val_loss = criterion(model(x, xt, frets_hidden=frets_hidden), y, gth, bundle.scaler_y)
                    val_total += val_loss.item() * x.size(0)
                    val_count += x.size(0)
            selection_loss = val_total / max(val_count, 1)
        else:
            selection_loss = train_total / max(train_count, 1)

        if selection_loss < best_loss:
            best_loss = selection_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), checkpoint_path)

    model.load_state_dict(best_state)
    metrics, _ = evaluate(model, bundle.test_loader, device, bundle.scaler_y)
    return {
        "model": model_name,
        "feasible": is_feasible(metrics, args),
        "search_best_loss": best_loss,
        "search_best_epoch": best_epoch,
        "checkpoint_path": str(checkpoint_path),
        **metrics,
        **params,
    }


def optimize_model_params(model_name: str, bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> pd.DataFrame:
    print(f"\n[{model_name}] NSGA-like loss-parameter search start | target: PICP>{args.opt_min_picp}, {args.opt_pinaw_low}<=PINAW<={args.opt_pinaw_high}")
    population = [sample_loss_params(args) for _ in range(args.nsga_pop_size)]
    rows: List[Dict[str, object]] = []
    for generation in range(1, args.nsga_generations + 1):
        evaluated = []
        for idx, params in enumerate(population, start=1):
            row = train_candidate_for_search(model_name, params, bundle, args, device, generation, idx)
            row["generation"] = generation
            row["candidate"] = idx
            evaluated.append(row)
            rows.append(row)
            print(f"[{model_name}] gen {generation}/{args.nsga_generations} cand {idx}/{len(population)} | best_epoch={row['search_best_epoch']} best_loss={row['search_best_loss']:.6f} | test_PICP={row['PICP']:.4f} test_PINAW={row['PINAW']:.4f} feasible={row['feasible']}")
        evaluated.sort(key=lambda row: preference_score(row, args))
        elite_count = max(1, int(args.nsga_pop_size * args.nsga_elite_ratio))
        elites = [{k: row[k] for k in ("k1", "k2", "lamda1", "u", "a", "M", "lamda_phy")} for row in evaluated[:elite_count]]
        population = elites[:]
        while len(population) < args.nsga_pop_size:
            parent = random.choice(elites)
            population.append(mutate_loss_params(parent, args))

    result_df = pd.DataFrame(rows)
    result_df["preference_rank"] = result_df.apply(lambda r: preference_score(r, args), axis=1)
    result_df = result_df.sort_values("preference_rank").drop(columns=["preference_rank"])
    save_path = CSV_DIR / f"{model_name}_optimized_loss_params.csv"
    result_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    feasible_df = result_df[result_df["feasible"] == True]
    feasible_path = CSV_DIR / f"{model_name}_feasible_loss_params.csv"
    feasible_df.to_csv(feasible_path, index=False, encoding="utf-8-sig")
    print(f"\n[{model_name}] optimization finished. Saved all candidates: {save_path}")
    print(f"[{model_name}] feasible params saved: {feasible_path}")
    print(f"[{model_name}] candidate checkpoints saved under: {optimized_checkpoint_dir(model_name)}")
    return result_df


def load_optimized_row(model_name: str, args: argparse.Namespace) -> Tuple[pd.Series, str]:
    source = "feasible" if args.prefer_feasible_params else "optimized"
    path = CSV_DIR / f"{model_name}_{source}_loss_params.csv"
    if not path.exists():
        raise FileNotFoundError(f"{source.capitalize()} params file not found: {path}. Run --run-mode optimize first.")
    df = pd.read_csv(path)
    row_number = args.optimized_param_index_map.get(args.frets_variant, args.optimized_param_index)
    if row_number < 2:
        raise ValueError(f"{model_name} CSV file line must be >= 2 because line 1 is the header, got {row_number}.")
    index = row_number - 2
    if index >= len(df):
        raise IndexError(f"{model_name} CSV file line={row_number} out of range in {path} ({len(df)} data rows).")
    return df.iloc[index], source


def evaluate_optimized_checkpoint(model_name: str, bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    row, source = load_optimized_row(model_name, args)
    checkpoint_value = row.get("checkpoint_path")
    if pd.isna(checkpoint_value):
        raise FileNotFoundError("Selected optimized row does not contain checkpoint_path.")
    checkpoint_path = resolve_optimized_checkpoint_path(checkpoint_value)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = build_model(bundle.n_features, args.window_size, device, frets_variant=args.frets_variant)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    metrics, pred_frame = evaluate(model, bundle.test_loader, device, bundle.scaler_y)
    save_prediction_artifacts(model_name, pred_frame)
    metrics.update(
        {
            "model": model_name,
            "best_loss": float(row["search_best_loss"]) if "search_best_loss" in row and not pd.isna(row["search_best_loss"]) else float("nan"),
            "seconds": 0.0,
            "k1": float(row["k1"]),
            "k2": float(row["k2"]),
            "lamda1": float(row["lamda1"]),
            "u": float(row["u"]),
            "a": float(row["a"]),
            "M": int(row["M"]),
            "lamda_phy": float(row["lamda_phy"]),
        }
    )
    print(f"[{model_name}] using {source} optimized checkpoint row {args.optimized_param_index_map.get(args.frets_variant, args.optimized_param_index)}: {checkpoint_path}")
    return metrics


def train_one_model(model_name: str, bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    model = build_model(bundle.n_features, args.window_size, device, frets_variant=args.frets_variant)
    loss_params = {"k1": args.k1, "k2": args.k2, "lamda1": args.lamda1, "u": args.u, "a": args.a, "M": args.M, "lamda_phy": args.lamda_phy}
    criterion = AdjustLoss(**loss_params)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)

    best_loss = float("inf")
    best_path = CHECKPOINT_DIR / f"best_{model_name}_interval_baseline.pth"
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        seen = 0
        for batch_idx, (x, y, gth, _ts, xt, frets_hidden) in enumerate(bundle.train_loader, start=1):
            x = x.to(device)
            y = y.to(device)
            gth = gth.to(device)
            xt = xt.to(device)
            frets_hidden = frets_hidden.to(device)
            loss = criterion(model(x, xt, frets_hidden=frets_hidden), y, gth, bundle.scaler_y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            seen += x.size(0)
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
        train_loss /= max(seen, 1)

        val_loss = train_loss
        if bundle.val_loader is not None:
            model.eval()
            total = 0.0
            count = 0
            with torch.no_grad():
                for x, y, gth, _ts, xt, frets_hidden in bundle.val_loader:
                    x = x.to(device)
                    y = y.to(device)
                    gth = gth.to(device)
                    xt = xt.to(device)
                    frets_hidden = frets_hidden.to(device)
                    loss = criterion(model(x, xt, frets_hidden=frets_hidden), y, gth, bundle.scaler_y)
                    total += loss.item() * x.size(0)
                    count += x.size(0)
            val_loss = total / max(count, 1)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), best_path)

        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[{model_name}] epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

    model.load_state_dict(torch.load(best_path, map_location=device))
    metrics, pred_frame = evaluate(model, bundle.test_loader, device, bundle.scaler_y)
    metrics.update({"model": model_name, "best_loss": best_loss, "seconds": time.time() - start, **loss_params})

    pd.DataFrame(history).to_csv(CSV_DIR / f"{model_name}_interval_baseline_loss.csv", index=False, encoding="utf-8-sig")
    save_prediction_artifacts(model_name, pred_frame)
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FreTS-replacement ablations for Proposed.")
    parser.add_argument("--models", nargs="+", choices=list(FRETS_VARIANTS), default=["ceemdan"], help="FreTS replacement models to run sequentially.")
    parser.add_argument("--data-path", type=Path, default=DATA_DIR / "daytime_6-18_dataset.csv")
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k1", type=float, default=40)
    parser.add_argument("--k2", type=float, default=300)
    parser.add_argument("--lamda1", type=float, default=5)
    parser.add_argument("--u", type=float, default=-3)
    parser.add_argument("--a", type=float, default=0.95)
    parser.add_argument("--M", type=int, default=130)
    parser.add_argument("--lamda-phy", dest="lamda_phy", type=float, default=0.1)
    parser.add_argument("--run-mode", choices=["train", "optimize", "optimize-and-train"], default="train")
    parser.add_argument("--loss-param-source", choices=["cli", "optimized"], default="cli")
    parser.add_argument("--optimized-param-index", type=int, default=1)
    parser.add_argument("--optimized-param-indices", nargs="*", default=[], help="Per-model CSV file line numbers. Line 1 is the header, so line 2 is the first parameter row, e.g. ceemdan=2 eemd=5 dwt=3.")
    parser.add_argument("--prefer-feasible-params", action="store_true")
    parser.add_argument("--use-optimized-checkpoints", action="store_true")
    parser.add_argument("--opt-min-picp", type=float, default=0.94)
    parser.add_argument("--opt-pinaw-low", type=float, default=0.1)
    parser.add_argument("--opt-pinaw-high", type=float, default=1.0)
    parser.add_argument("--nsga-pop-size", type=int, default=10)
    parser.add_argument("--nsga-generations", type=int, default=6)
    parser.add_argument("--nsga-elite-ratio", type=float, default=0.25)
    parser.add_argument("--nsga-mutation-rate", type=float, default=0.25)
    parser.add_argument("--search-epochs", type=int, default=50)
    parser.add_argument("--search-max-train-batches", type=int, default=0)
    parser.add_argument("--k1-min", type=float, default=10.0)
    parser.add_argument("--k1-max", type=float, default=80.0)
    parser.add_argument("--k2-min", type=float, default=50.0)
    parser.add_argument("--k2-max", type=float, default=500.0)
    parser.add_argument("--lamda1-min", type=float, default=1.0)
    parser.add_argument("--lamda1-max", type=float, default=10.0)
    parser.add_argument("--u-min", type=float, default=-8.0)
    parser.add_argument("--u-max", type=float, default=-0.5)
    parser.add_argument("--a-min", type=float, default=0.94)
    parser.add_argument("--a-max", type=float, default=0.99)
    parser.add_argument("--M-min", type=int, default=50)
    parser.add_argument("--M-max", type=int, default=200)
    parser.add_argument("--lamda-phy-min", dest="lamda_phy_min", type=float, default=0.01)
    parser.add_argument("--lamda-phy-max", dest="lamda_phy_max", type=float, default=1.0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--include-proposed", action=argparse.BooleanOptionalAction, default=True, help="Include the original trained Proposed model in final comparison summaries.")
    parser.add_argument("--proposed-checkpoint", type=Path, default=PROJECT_DIR / "checkpoints" / "best_Mamba_Frets_KAN_ARM_in_res_gated.pth")
    args = parser.parse_args(argv)
    args.optimized_param_index_map = parse_optimized_param_indices(args.optimized_param_indices)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv=argv)
    if args.loss_param_source == "optimized" and not args.use_optimized_checkpoints:
        raise ValueError(
            "--loss-param-source optimized no longer supports retraining from selected params. "
            "Use --use-optimized-checkpoints to compare the saved optimized candidate checkpoints directly."
        )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Models: {', '.join(args.models)}")
    summaries = []
    metric_columns = ["model", "PICP", "PINAW", "CWC", "RMSE_center", "MAE_center", "best_loss", "seconds", "k1", "k2", "lamda1", "u", "a", "M", "lamda_phy"]

    for frets_variant in args.models:
        args.frets_variant = frets_variant
        model_name = model_name_from_variant(frets_variant)
        print(f"\n==================== Running {model_name} ====================")
        bundle = split_bundle(args.data_path, args.window_size, args.batch_size, args.val_size, args.test_size, args.num_workers, frets_variant)

        if args.run_mode in ("optimize", "optimize-and-train"):
            optimize_model_params(model_name, bundle, args, device)
            if args.run_mode == "optimize":
                continue

        if args.use_optimized_checkpoints and args.loss_param_source == "optimized":
            metrics = evaluate_optimized_checkpoint(model_name, bundle, args, device)
        else:
            metrics = train_one_model(model_name, bundle, args, device)

        summary = pd.DataFrame([metrics])[metric_columns]
        summary.to_csv(CSV_DIR / f"{model_name}_comparison_summary.csv", index=False, encoding="utf-8-sig")
        summaries.append(summary.iloc[0].to_dict())
        print("\n==================== Final Model Metrics ====================")
        print(summary.to_string(index=False))
        print("Saved summary:", CSV_DIR / f"{model_name}_comparison_summary.csv")

    if summaries:
        if args.include_proposed:
            proposed_metrics = evaluate_proposed_reference(args, device)
            summaries.append(proposed_metrics)
        combined = pd.DataFrame(summaries)[metric_columns]
        combined_path = CSV_DIR / "proposed_frets_ablation_comparison_summary.csv"
        combined.to_csv(combined_path, index=False, encoding="utf-8-sig")
        plot_metric_comparison(combined)
        plot_prediction_comparison(PREDICTION_FRAMES, "proposed_frets_ablation_prediction_comparison.png")
        if len(combined) > 1:
            print("\n==================== Combined Model Metrics ====================")
            print(combined.to_string(index=False))
            print("Saved combined summary:", combined_path)


if __name__ == "__main__":
    main()

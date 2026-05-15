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
from torch.utils.data import DataLoader, Dataset, Subset


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent / "proposed_module_models"
PROPOSED_MODEL_PATH = PROJECT_DIR / "models" / "Mamba_Frets_KAN_ARM_InMamba_Residual_Gated_Standalone.py"
DATA_DIR = PROJECT_DIR / "datasets"
EXPERIMENT_NAME = "proposed_module_ablation"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "comparison" / EXPERIMENT_NAME
CSV_DIR = PROJECT_DIR / "results" / "comparison" / EXPERIMENT_NAME / "csv"
FIGURE_DIR = PROJECT_DIR / "results" / "comparison" / EXPERIMENT_NAME / "figures"

for directory in (CHECKPOINT_DIR, CSV_DIR, FIGURE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

for path in (MODEL_DIR, PROJECT_DIR / "models"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ProposedModuleAblation import ProposedModuleAblation  # noqa: E402

_proposed_spec = importlib.util.spec_from_file_location("comparison_proposed_module_reference", PROPOSED_MODEL_PATH)
if _proposed_spec is None or _proposed_spec.loader is None:
    raise ImportError(f"Cannot load Proposed reference model from {PROPOSED_MODEL_PATH}")
_proposed_module = importlib.util.module_from_spec(_proposed_spec)
sys.modules["comparison_proposed_module_reference"] = _proposed_module
_proposed_spec.loader.exec_module(_proposed_module)
ProposedReferenceModel = _proposed_module.IntervalMambaFretsARMInMambaResidualGatedStandalone
ProposedReferenceProcessor = _proposed_module.DataProcessorStandalone
ProposedReferenceDataset = _proposed_module.EnhancedDataset

MODULE_VARIANTS = ("mamba", "mamba_frets", "mamba_arm_concat", "mamba_arm_means")
DISPLAY_NAMES = {
    "mamba_arm_means": "mamba",
    "mamba": "mamba+frets",
    "mamba_arm_concat": "mamba_arm_concat",
    "mamba_frets": "proposed",
    "proposed_checkpoint": "mamba_arm_means",
}
DISPLAY_ORDER = ("mamba", "mamba+frets", "mamba_arm_concat", "mamba_arm_means", "proposed")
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


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: Optional[DataLoader]
    test_loader: DataLoader
    scaler_y: object
    test_timestamps: List[pd.Timestamp]
    n_features: int
    train_subset_loader: DataLoader


class TimestampedDataset(Dataset):
    def __init__(self, x, y, xt, gth, timestamps):
        self.x = x
        self.y = y
        self.xt = xt
        self.gth = gth
        self.timestamps = timestamps

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        gth = self.gth[index]
        return self.x[index], self.y[index], self.xt[index], gth[0], gth[1], gth[2], str(self.timestamps[index])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_bundle(args: argparse.Namespace) -> DataBundle:
    processor = ProposedReferenceProcessor(str(args.data_path), args.window_size)
    df = processor.load_data()
    x, y, xt, gth, timestamps = processor.preprocess(df)
    train, val, test = processor.split_data(x, y, xt, gth, timestamps, args.test_size, args.val_size)
    x_train, y_train, xt_train, gth_train, ts_train = train
    x_val, y_val, xt_val, gth_val, ts_val = val
    x_test, y_test, xt_test, gth_test, ts_test = test

    train_ds = TimestampedDataset(x_train, y_train, xt_train, gth_train, ts_train)
    val_ds = None if len(x_val) == 0 else TimestampedDataset(x_val, y_val, xt_val, gth_val, ts_val)
    test_ds = TimestampedDataset(x_test, y_test, xt_test, gth_test, ts_test)
    search_size = min(len(train_ds), args.search_subset_size)
    search_ds = Subset(train_ds, list(range(search_size)))
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.num_workers, "pin_memory": torch.cuda.is_available()}

    print("==================== Data Summary ====================")
    print(f"Data path: {args.data_path}")
    print(f"Train samples: {len(train_ds)}")
    print(f"Validation samples: {0 if val_ds is None else len(val_ds)}")
    print(f"Test samples: {len(test_ds)}")
    print(f"Feature count: {x.shape[-1]}")
    print("======================================================")

    return DataBundle(
        train_loader=DataLoader(train_ds, shuffle=True, **loader_kwargs),
        val_loader=None if val_ds is None else DataLoader(val_ds, shuffle=False, **loader_kwargs),
        test_loader=DataLoader(test_ds, shuffle=False, **loader_kwargs),
        scaler_y=processor.scaler_y,
        test_timestamps=ts_test,
        n_features=x.shape[-1],
        train_subset_loader=DataLoader(search_ds, shuffle=True, **loader_kwargs),
    )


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

    def forward(self, pred_future: torch.Tensor, y_true: torch.Tensor, gth: torch.Tensor, _scaler_y) -> torch.Tensor:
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
        d = torch.abs(y - center) - (pred_future[:, 1] - pred_future[:, 0]) / 2
        fun2 = torch.zeros_like(y)
        not_covered = ~covered.squeeze(1)
        fun2[not_covered] = self.k1 * self.lamda1 * d[not_covered] * fun_picp
        fun3 = self.k2 * (pred_future[:, 1] - pred_future[:, 0])
        penalty = torch.exp(self.u * (picp - self.a))
        loss_per_sample = grad * (fun1 + fun3) * (1 + fun_picp * penalty) + z * fun2
        return loss_per_sample.sum() / max(batch_size, 1)


def normalize_interval(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim == 3:
        pred = pred.reshape(pred.shape[0], -1)
    lower = torch.minimum(pred[:, 0], pred[:, 1])
    upper = torch.maximum(pred[:, 0], pred[:, 1])
    return torch.stack([lower, upper], dim=1)


def build_model(n_features: int, window_size: int, device: torch.device, module_variant: str) -> nn.Module:
    model = ProposedModuleAblation(
        n_features=n_features,
        seq_len=window_size,
        time_dim=4,
        d_model=128,
        d_state=16,
        frets_embed_size=64,
        frets_hidden_size=64,
        target_idx=-1,
        module_variant=module_variant,
    )
    return model.to(device)


def build_proposed_model(n_features: int, window_size: int, device: torch.device) -> nn.Module:
    model = ProposedReferenceModel(
        n_features=n_features,
        seq_len=window_size,
        time_dim=4,
        d_model=128,
        d_state=16,
        frets_embed_size=64,
        frets_hidden_size=64,
        target_idx=-1,
    )
    return model.to(device)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, scaler_y) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()
    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    timestamps: List[str] = []
    with torch.no_grad():
        for x, y, xt, _g, _t, _h, ts in loader:
            out = normalize_interval(model(x.to(device), xt.to(device))).detach().cpu().numpy()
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
    frame = pd.DataFrame({"timestamp": timestamps, "lower": lower, "true_value": y_true, "upper": upper, "center": center, "width": widths})
    return {"PICP": picp, "PINAW": pinaw, "CWC": cwc, "RMSE_center": rmse, "MAE_center": mae}, frame


def save_prediction_artifacts(model_name: str, pred_frame: pd.DataFrame) -> None:
    display_name = DISPLAY_NAMES.get(model_name, model_name)
    artifact_name = display_name.replace("+", "_").replace(" ", "_")
    pred_frame.to_csv(CSV_DIR / f"{artifact_name}_interval_predictions.csv", index=False, encoding="utf-8-sig")
    PREDICTION_FRAMES[display_name] = pred_frame.copy()
    sample = pred_frame.head(1000)
    x_axis = np.arange(len(sample))
    plt.figure(figsize=(12, 5))
    plt.fill_between(x_axis, sample["lower"], sample["upper"], color="#f2a65a", alpha=0.35, label="Prediction interval")
    plt.plot(x_axis, sample["true_value"], color="#264653", linewidth=1.2, label="True value")
    plt.title(f"{display_name} interval predictions")
    plt.xlabel("Sample index")
    plt.ylabel("Active Power")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{artifact_name}_interval_predictions.png", dpi=300)
    plt.close()


def optimized_checkpoint_dir(model_name: str) -> Path:
    path = CHECKPOINT_DIR / "optimized_candidates" / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def optimized_checkpoint_path(model_name: str, generation: int, candidate: int) -> Path:
    return optimized_checkpoint_dir(model_name) / f"gen_{generation:03d}_cand_{candidate:03d}.pth"


def parse_optimized_param_indices(items: List[str]) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid optimized param index '{item}'. Expected format model=row, e.g. mamba=2.")
        name, index = item.split("=", 1)
        key = name.strip()
        if key not in MODULE_VARIANTS:
            raise ValueError(f"Unknown model '{key}'. Choices: {', '.join(MODULE_VARIANTS)}")
        result[key] = int(index)
    return result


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
        value = random.uniform(low, high)
        child[key] = int(round(value)) if key == "M" else float(value)
    return child


def is_feasible(metrics: Dict[str, float], args: argparse.Namespace) -> bool:
    return metrics["PICP"] > args.opt_min_picp and args.opt_pinaw_low <= metrics["PINAW"] <= args.opt_pinaw_high


def preference_score(metrics: Dict[str, float], args: argparse.Namespace) -> Tuple[int, float, float, float]:
    pinaw = metrics["PINAW"]
    pinaw_gap = args.opt_pinaw_low - pinaw if pinaw < args.opt_pinaw_low else max(0.0, pinaw - args.opt_pinaw_high)
    picp_gap = max(0.0, args.opt_min_picp - metrics["PICP"])
    feasible_rank = 0 if is_feasible(metrics, args) else 1
    return feasible_rank, picp_gap, pinaw_gap, metrics["PINAW"]


def batch_to_device(batch, device: torch.device):
    x, y, xt, g, t, h, _ts = batch
    gth = torch.stack([g, t, h], dim=1).to(device)
    return x.to(device), y.to(device), xt.to(device), gth


def train_candidate(model_name: str, params: Dict[str, float], bundle: DataBundle, args: argparse.Namespace, device: torch.device, generation: int, candidate: int) -> Dict[str, object]:
    model = build_model(bundle.n_features, args.window_size, device, args.module_variant)
    criterion = AdjustLoss(**params)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    checkpoint_path = optimized_checkpoint_path(model_name, generation, candidate)

    for epoch in range(1, args.search_epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for batch_idx, batch in enumerate(bundle.train_subset_loader, start=1):
            x, y, xt, gth = batch_to_device(batch, device)
            loss = criterion(model(x, xt), y, gth, bundle.scaler_y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_total += loss.item() * x.size(0)
            train_count += x.size(0)
            if args.search_max_train_batches and batch_idx >= args.search_max_train_batches:
                break

        selection_loss = train_total / max(train_count, 1)
        if bundle.val_loader is not None:
            model.eval()
            val_total = 0.0
            val_count = 0
            with torch.no_grad():
                for batch in bundle.val_loader:
                    x, y, xt, gth = batch_to_device(batch, device)
                    loss = criterion(model(x, xt), y, gth, bundle.scaler_y)
                    val_total += loss.item() * x.size(0)
                    val_count += x.size(0)
            selection_loss = val_total / max(val_count, 1)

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


def optimize_model_params(model_name: str, bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> None:
    print(f"\n[{model_name}] NSGA-like loss-parameter search start")
    population = [sample_loss_params(args) for _ in range(args.nsga_pop_size)]
    rows: List[Dict[str, object]] = []
    for generation in range(1, args.nsga_generations + 1):
        evaluated = []
        for idx, params in enumerate(population, start=1):
            row = train_candidate(model_name, params, bundle, args, device, generation, idx)
            row["generation"] = generation
            row["candidate"] = idx
            evaluated.append(row)
            rows.append(row)
            print(f"[{model_name}] gen {generation}/{args.nsga_generations} cand {idx}/{len(population)} | PICP={row['PICP']:.4f} PINAW={row['PINAW']:.4f} feasible={row['feasible']}")
        evaluated.sort(key=lambda row: preference_score(row, args))
        elite_count = max(1, int(args.nsga_pop_size * args.nsga_elite_ratio))
        elites = [{k: row[k] for k in ("k1", "k2", "lamda1", "u", "a", "M", "lamda_phy")} for row in evaluated[:elite_count]]
        population = elites[:]
        while len(population) < args.nsga_pop_size:
            population.append(mutate_loss_params(random.choice(elites), args))

    result_df = pd.DataFrame(rows)
    result_df["preference_rank"] = result_df.apply(lambda r: preference_score(r, args), axis=1)
    result_df = result_df.sort_values("preference_rank").drop(columns=["preference_rank"])
    result_df.to_csv(CSV_DIR / f"{model_name}_optimized_loss_params.csv", index=False, encoding="utf-8-sig")
    result_df[result_df["feasible"] == True].to_csv(CSV_DIR / f"{model_name}_feasible_loss_params.csv", index=False, encoding="utf-8-sig")
    print(f"[{model_name}] candidate checkpoints saved under: {optimized_checkpoint_dir(model_name)}")


def load_optimized_row(model_name: str, args: argparse.Namespace) -> Tuple[pd.Series, str]:
    source = "feasible" if args.prefer_feasible_params else "optimized"
    path = CSV_DIR / f"{model_name}_{source}_loss_params.csv"
    if not path.exists():
        raise FileNotFoundError(f"{source.capitalize()} params file not found: {path}. Run --run-mode optimize first.")
    df = pd.read_csv(path)
    row_number = args.optimized_param_index_map.get(args.module_variant, args.optimized_param_index)
    if row_number < 2:
        raise ValueError(f"{model_name} CSV file line must be >= 2 because line 1 is the header, got {row_number}.")
    index = row_number - 2
    if index >= len(df):
        raise IndexError(f"{model_name} CSV file line={row_number} out of range in {path} ({len(df)} data rows).")
    return df.iloc[index], source


def evaluate_optimized_checkpoint(model_name: str, bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    row, source = load_optimized_row(model_name, args)
    checkpoint_path = Path(str(row["checkpoint_path"]))
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = build_model(bundle.n_features, args.window_size, device, args.module_variant)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    metrics, pred_frame = evaluate(model, bundle.test_loader, device, bundle.scaler_y)
    save_prediction_artifacts(model_name, pred_frame)
    output_name = DISPLAY_NAMES.get(model_name, model_name)
    metrics.update(
        {
            "model": output_name,
            "best_loss": float(row["search_best_loss"]),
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
    print(f"[{model_name}] using {source} optimized checkpoint CSV line {args.optimized_param_index_map.get(args.module_variant, args.optimized_param_index)}: {checkpoint_path}")
    return metrics


def evaluate_proposed(bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    checkpoint_path = args.proposed_checkpoint
    if not checkpoint_path.exists():
        fallback = PROJECT_DIR / "checkpoints" / "comparison" / "timefrequency_baselines" / "best_Mamba_Frets_KAN_ARM_in_res_gated.pth"
        if fallback.exists():
            checkpoint_path = fallback
        else:
            raise FileNotFoundError(f"Proposed checkpoint not found: {checkpoint_path}")
    model = build_proposed_model(bundle.n_features, args.window_size, device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    metrics, pred_frame = evaluate(model, bundle.test_loader, device, bundle.scaler_y)
    output_name = DISPLAY_NAMES["proposed_checkpoint"]
    save_prediction_artifacts("proposed_checkpoint", pred_frame)
    metrics.update({"model": output_name, "best_loss": float("nan"), "seconds": 0.0, "k1": float("nan"), "k2": float("nan"), "lamda1": float("nan"), "u": float("nan"), "a": float("nan"), "M": float("nan"), "lamda_phy": float("nan")})
    print(f"[{output_name}] reused Proposed checkpoint: {checkpoint_path}")
    return metrics


def display_model_name(name: str) -> str:
    return name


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
    fig.savefig(FIGURE_DIR / "proposed_module_ablation_metric_comparison.png", dpi=300)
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


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run module-combination ablations for Proposed.")
    parser.add_argument("--models", nargs="+", choices=list(MODULE_VARIANTS), default=list(MODULE_VARIANTS))
    parser.add_argument("--data-path", type=Path, default=DATA_DIR / "daytime_6-18_dataset.csv")
    parser.add_argument("--proposed-checkpoint", type=Path, default=PROJECT_DIR / "checkpoints" / "best_Mamba_Frets_KAN_ARM_in_res_gated.pth")
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-mode", choices=["optimize", "compare", "optimize-and-compare"], default="compare")
    parser.add_argument("--loss-param-source", choices=["optimized"], default="optimized")
    parser.add_argument("--optimized-param-index", type=int, default=1)
    parser.add_argument("--optimized-param-indices", nargs="*", default=[], help="Per-model CSV file line numbers. Line 1 is the header, so line 2 is the first parameter row, e.g. mamba=2 mamba_frets=5 mamba_arm_concat=3 mamba_arm_means=4.")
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
    parser.add_argument("--search-subset-size", type=int, default=4096)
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
    args = parser.parse_args(argv)
    args.optimized_param_index_map = parse_optimized_param_indices(args.optimized_param_indices)
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.run_mode == "compare" and not args.use_optimized_checkpoints:
        raise ValueError("Use --use-optimized-checkpoints when comparing selected optimized module candidates.")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Models: {', '.join(args.models)}")
    bundle = split_bundle(args)

    if args.run_mode in ("optimize", "optimize-and-compare"):
        for module_variant in args.models:
            args.module_variant = module_variant
            optimize_model_params(module_variant, bundle, args, device)
        if args.run_mode == "optimize":
            return

    results = []
    for module_variant in args.models:
        args.module_variant = module_variant
        results.append(evaluate_optimized_checkpoint(module_variant, bundle, args, device))
    results.append(evaluate_proposed(bundle, args, device))

    metric_columns = ["model", "PICP", "PINAW", "CWC", "RMSE_center", "MAE_center", "best_loss", "seconds", "k1", "k2", "lamda1", "u", "a", "M", "lamda_phy"]
    summary = pd.DataFrame(results)[metric_columns]
    summary["display_order"] = summary["model"].map({name: idx for idx, name in enumerate(DISPLAY_ORDER)})
    summary = summary.sort_values("display_order").drop(columns=["display_order"])
    summary.to_csv(CSV_DIR / "proposed_module_ablation_comparison_summary.csv", index=False, encoding="utf-8-sig")
    plot_metric_comparison(summary)
    plot_prediction_comparison(PREDICTION_FRAMES, "proposed_module_ablation_prediction_comparison.png")
    print("\n==================== Final Module-Ablation Metrics ====================")
    print(summary.to_string(index=False))
    print("Saved summary:", CSV_DIR / "proposed_module_ablation_comparison_summary.csv")


if __name__ == "__main__":
    main()

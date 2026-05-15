"""Loss-function ablation runner for the original Proposed architecture."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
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
from torch.utils.data import DataLoader, Subset


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROPOSED_MODEL_PATH = PROJECT_DIR / "models" / "Mamba_Frets_KAN_ARM_InMamba_Residual_Gated_Standalone.py"
MODULE_MODEL_DIR = Path(__file__).resolve().parent / "proposed_module_models"
DATA_DIR = PROJECT_DIR / "datasets"
EXPERIMENT_NAME = "proposed_loss_ablation"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "comparison" / EXPERIMENT_NAME
CSV_DIR = PROJECT_DIR / "results" / "comparison" / EXPERIMENT_NAME / "csv"
FIGURE_DIR = PROJECT_DIR / "results" / "comparison" / EXPERIMENT_NAME / "figures"

for directory in (CHECKPOINT_DIR, CSV_DIR, FIGURE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

if str(PROJECT_DIR / "models") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "models"))
if str(MODULE_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_MODEL_DIR))

_spec = importlib.util.spec_from_file_location("comparison_proposed_loss_reference", PROPOSED_MODEL_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load Proposed model from {PROPOSED_MODEL_PATH}")
_module = importlib.util.module_from_spec(_spec)
sys.modules["comparison_proposed_loss_reference"] = _module
_spec.loader.exec_module(_module)

ProposedModel = _module.IntervalMambaFretsARMInMambaResidualGatedStandalone
DataProcessor = _module.DataProcessorStandalone
EnhancedDataset = _module.EnhancedDataset
CurrentProposedLoss = _module.AdjustLoss
from ProposedModuleAblation import ProposedModuleAblation  # noqa: E402

LOSS_VARIANTS = ("cwc", "li_pin2", "li_pin2_physics")
FINAL_MODEL_ORDER = ("cwc", "li_pin2", "li_pin2_physics", "proposed")
DISPLAY_NAMES = {
    "cwc": "CWC",
    "li_pin2": "Li",
    "li_pin2_physics": "Li+physics",
    "proposed": "Proposed",
}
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


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: Optional[DataLoader]
    test_loader: DataLoader
    scaler_y: object
    test_timestamps: List[pd.Timestamp]
    n_features: int
    train_subset_loader: DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_interval(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim == 3:
        pred = pred.reshape(pred.shape[0], -1)
    if pred.shape[1] != 2:
        raise ValueError(f"Expected interval output with 2 columns, got shape {tuple(pred.shape)}")
    lower = torch.minimum(pred[:, 0], pred[:, 1])
    upper = torch.maximum(pred[:, 0], pred[:, 1])
    return torch.stack([lower, upper], dim=1)


def build_model(n_features: int, window_size: int, device: torch.device) -> nn.Module:
    model = ProposedModel(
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


def build_proposed_source_model(n_features: int, window_size: int, device: torch.device) -> nn.Module:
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


def split_bundle(args: argparse.Namespace) -> DataBundle:
    processor = DataProcessor(str(args.data_path), args.window_size)
    df = processor.load_data()
    x, y, xt, gth, timestamps = processor.preprocess(df)
    train, val, test = processor.split_data(x, y, xt, gth, timestamps, args.test_size, args.val_size)
    x_train, y_train, xt_train, gth_train, _ = train
    x_val, y_val, xt_val, gth_val, _ = val
    x_test, y_test, xt_test, gth_test, ts_test = test

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_ds = EnhancedDataset(x_train, y_train, xt_train, gth_train)
    val_ds = EnhancedDataset(x_val, y_val, xt_val, gth_val) if len(x_val) > 0 else None
    test_ds = EnhancedDataset(x_test, y_test, xt_test, gth_test)
    search_size = min(len(train_ds), args.search_subset_size)
    train_subset = Subset(train_ds, list(range(search_size)))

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
        train_subset_loader=DataLoader(train_subset, shuffle=True, **loader_kwargs),
    )


class TraditionalCWCLoss(nn.Module):
    def __init__(self, eta: float = 50.0, mu: float = 0.95, softness: float = 50.0):
        super().__init__()
        self.eta = eta
        self.mu = mu
        self.softness = softness

    def forward(self, pred_future: torch.Tensor, y_true: torch.Tensor, _gth: torch.Tensor, _scaler_y) -> torch.Tensor:
        pred_future = normalize_interval(pred_future)
        lower = pred_future[:, 0:1]
        upper = pred_future[:, 1:2]
        width = torch.clamp(upper - lower, min=1e-8)
        soft_coverage = torch.sigmoid(self.softness * (y_true - lower)) * torch.sigmoid(self.softness * (upper - y_true))
        picp = soft_coverage.mean()
        pinaw = width.mean()
        penalty = torch.relu(self.mu - picp)
        return pinaw * (1 + torch.exp(torch.clamp(self.eta * penalty, max=20.0)))


class LiPin2SelectedLoss(nn.Module):
    def __init__(self, li_k1: float = 2.0, li_k2: float = 0.9, li_lamda1: float = 5.6, li_M: int = 1, li_width_scale: float = 0.0):
        super().__init__()
        self.li_k1 = li_k1
        self.li_k2 = li_k2
        self.li_lamda1 = li_lamda1
        self.li_M = li_M
        self.li_width_scale = li_width_scale
        self.y_min = None
        self.y_max = None

    def forward(self, pred_future: torch.Tensor, y_true: torch.Tensor, _gth: torch.Tensor, _scaler_y) -> torch.Tensor:
        pred_future = normalize_interval(pred_future)
        eps = 1e-8
        if self.y_min is None or self.y_max is None:
            self.y_min = torch.min(y_true).detach()
            self.y_max = torch.max(y_true).detach()
        else:
            self.y_min = torch.min(torch.stack([self.y_min.to(y_true.device), torch.min(y_true).detach()]))
            self.y_max = torch.max(torch.stack([self.y_max.to(y_true.device), torch.max(y_true).detach()]))

        lower = pred_future[:, 0:1]
        upper = pred_future[:, 1:2]
        center = (lower + upper) / 2
        width = upper - lower
        y_norm = (y_true - self.y_min) / (self.y_max - self.y_min + eps)

        f1 = self.li_k1 * torch.abs(y_true - center)
        re_pop_soft = torch.sigmoid(y_true - lower) * torch.sigmoid(upper - y_true)
        pop = 1 - re_pop_soft
        d = torch.abs(y_true - center) - width / 2
        f2 = self.li_k1 * self.li_lamda1 * pop * torch.sigmoid(d)
        width_factor = 1 + torch.sigmoid(self.li_M * (y_norm - 0.2)) * self.li_width_scale
        f3 = self.li_k2 * width * width_factor
        return (f1 + f2 + f3).mean()


class LiPin2SelectedPhysicsLoss(LiPin2SelectedLoss):
    def __init__(self, li_phy_weight: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.li_phy_weight = li_phy_weight
        self.alpha_T = 0.004
        self.beta_H = 0.002

    def forward(self, pred_future: torch.Tensor, y_true: torch.Tensor, gth: torch.Tensor, scaler_y) -> torch.Tensor:
        li_loss = super().forward(pred_future, y_true, gth, scaler_y)
        pred_future = normalize_interval(pred_future)
        center = ((pred_future[:, 0:1] + pred_future[:, 1:2]) / 2)
        g = gth[:, 0].float()
        t = gth[:, 1].float()
        h = gth[:, 2].float()
        eps = 1e-8
        phy = g * (1 - self.alpha_T * (t - 25)) * (1 - self.beta_H * torch.abs(h - 50))
        phy_norm = (phy.reshape(-1, 1) - self.y_min.to(y_true.device)) / (self.y_max.to(y_true.device) - self.y_min.to(y_true.device) + eps)
        phy_loss = torch.mean(torch.abs(center - phy_norm))
        return li_loss + self.li_phy_weight * phy_loss


def build_loss(loss_variant: str, params: Dict[str, float]) -> nn.Module:
    if loss_variant == "cwc":
        return TraditionalCWCLoss(**params)
    if loss_variant == "li_pin2":
        return LiPin2SelectedLoss(**params)
    if loss_variant == "li_pin2_physics":
        return LiPin2SelectedPhysicsLoss(**params)
    if loss_variant == "proposed":
        return CurrentProposedLoss(**params)
    raise ValueError(f"Unknown loss variant: {loss_variant}")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, scaler_y, timestamps: List[pd.Timestamp]) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()
    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    with torch.no_grad():
        for x, y, xt, _g, _t, _h in loader:
            out = normalize_interval(model(x.to(device), xt.to(device))).detach().cpu().numpy()
            preds.append(out)
            trues.append(y.numpy())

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
    frame = pd.DataFrame({"timestamp": [str(ts) for ts in timestamps], "lower": lower, "true_value": y_true, "upper": upper, "center": center, "width": widths})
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


def optimized_checkpoint_dir(loss_variant: str) -> Path:
    path = CHECKPOINT_DIR / "optimized_candidates" / loss_variant
    path.mkdir(parents=True, exist_ok=True)
    return path


def optimized_checkpoint_path(loss_variant: str, generation: int, candidate: int) -> Path:
    return optimized_checkpoint_dir(loss_variant) / f"gen_{generation:03d}_cand_{candidate:03d}.pth"


def sample_loss_params(loss_variant: str, args: argparse.Namespace) -> Dict[str, float]:
    if loss_variant == "cwc":
        return {
            "eta": random.uniform(args.cwc_eta_min, args.cwc_eta_max),
            "mu": random.uniform(args.cwc_mu_min, args.cwc_mu_max),
            "softness": random.uniform(args.cwc_softness_min, args.cwc_softness_max),
        }
    params = {
        "li_k1": random.uniform(args.li_k1_min, args.li_k1_max),
        "li_k2": random.uniform(args.li_k2_min, args.li_k2_max),
        "li_lamda1": random.uniform(args.li_lamda1_min, args.li_lamda1_max),
        "li_M": random.randint(args.li_M_min, args.li_M_max),
        "li_width_scale": random.uniform(args.li_width_scale_min, args.li_width_scale_max),
    }
    if loss_variant == "li_pin2_physics":
        params["li_phy_weight"] = random.uniform(args.li_phy_weight_min, args.li_phy_weight_max)
    return params


def mutate_loss_params(loss_variant: str, params: Dict[str, float], args: argparse.Namespace) -> Dict[str, float]:
    child = dict(params)
    sampled = sample_loss_params(loss_variant, args)
    for key, value in sampled.items():
        if random.random() < args.nsga_mutation_rate:
            child[key] = value
    return child


def preference_score(metrics: Dict[str, float], args: argparse.Namespace) -> Tuple[float, float, float]:
    picp_gap = max(0.0, args.opt_min_picp - metrics["PICP"])
    pinaw_gap = 0.0
    if metrics["PINAW"] < args.opt_pinaw_low:
        pinaw_gap = args.opt_pinaw_low - metrics["PINAW"]
    elif metrics["PINAW"] > args.opt_pinaw_high:
        pinaw_gap = metrics["PINAW"] - args.opt_pinaw_high
    return picp_gap, pinaw_gap, metrics["PINAW"]


def train_candidate(loss_variant: str, params: Dict[str, float], bundle: DataBundle, args: argparse.Namespace, device: torch.device, generation: int, candidate: int) -> Dict[str, object]:
    model = build_model(bundle.n_features, args.window_size, device)
    criterion = build_loss(loss_variant, params)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _epoch in range(1, args.search_epochs + 1):
        model.train()
        train_total = 0.0
        seen = 0
        for batch_idx, (x, y, xt, g, t, h) in enumerate(bundle.train_subset_loader, start=1):
            x = x.to(device)
            y = y.to(device)
            xt = xt.to(device)
            gth = torch.stack([g, t, h], dim=1).to(device)
            loss = criterion(model(x, xt), y, gth, bundle.scaler_y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_total += loss.item() * x.size(0)
            seen += x.size(0)
            if args.search_max_train_batches and batch_idx >= args.search_max_train_batches:
                break
        selection_loss = train_total / max(seen, 1)
        if bundle.val_loader is not None:
            model.eval()
            total = 0.0
            count = 0
            with torch.no_grad():
                for x, y, xt, g, t, h in bundle.val_loader:
                    gth = torch.stack([g, t, h], dim=1).to(device)
                    val_loss = criterion(model(x.to(device), xt.to(device)), y.to(device), gth, bundle.scaler_y)
                    total += val_loss.item() * x.size(0)
                    count += x.size(0)
            selection_loss = total / max(count, 1)
        if selection_loss < best_loss:
            best_loss = selection_loss
            best_state = copy.deepcopy(model.state_dict())

    checkpoint_path = optimized_checkpoint_path(loss_variant, generation, candidate)
    torch.save(best_state, checkpoint_path)
    model.load_state_dict(best_state)
    metrics, _frame = evaluate(model, bundle.test_loader, device, bundle.scaler_y, bundle.test_timestamps)
    feasible = metrics["PICP"] >= args.opt_min_picp and args.opt_pinaw_low <= metrics["PINAW"] <= args.opt_pinaw_high
    return {
        "loss_variant": loss_variant,
        "display_name": DISPLAY_NAMES[loss_variant],
        "feasible": feasible,
        "search_best_loss": best_loss,
        "checkpoint_path": str(checkpoint_path),
        **metrics,
        "loss_params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "generation": generation,
        "candidate": candidate,
    }


def optimize_loss_variant(loss_variant: str, bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> None:
    print(f"\n[{DISPLAY_NAMES[loss_variant]}] loss-parameter search start")
    population = [sample_loss_params(loss_variant, args) for _ in range(args.nsga_pop_size)]
    all_rows: List[Dict[str, object]] = []
    for generation in range(1, args.nsga_generations + 1):
        evaluated = []
        for idx, params in enumerate(population, start=1):
            row = train_candidate(loss_variant, params, bundle, args, device, generation, idx)
            evaluated.append(row)
            all_rows.append(row)
            print(
                f"[{DISPLAY_NAMES[loss_variant]}] gen {generation}/{args.nsga_generations} cand {idx}/{len(population)} "
                f"PICP={row['PICP']:.4f} PINAW={row['PINAW']:.4f} feasible={row['feasible']}"
            )
        evaluated.sort(key=lambda row: preference_score(row, args))
        elite_count = max(1, int(len(evaluated) * args.nsga_elite_ratio))
        elites = [json.loads(row["loss_params_json"]) for row in evaluated[:elite_count]]
        population = []
        while len(population) < args.nsga_pop_size:
            population.append(mutate_loss_params(loss_variant, random.choice(elites), args))

    result_df = pd.DataFrame(all_rows).sort_values(by=["feasible", "PICP", "PINAW"], ascending=[False, False, True]).reset_index(drop=True)
    result_df.to_csv(CSV_DIR / f"{loss_variant}_optimized_loss_params.csv", index=False, encoding="utf-8-sig")
    feasible_df = result_df[result_df["feasible"].astype(bool)].reset_index(drop=True)
    feasible_df.to_csv(CSV_DIR / f"{loss_variant}_feasible_loss_params.csv", index=False, encoding="utf-8-sig")
    print(f"[{DISPLAY_NAMES[loss_variant]}] saved optimized params: {CSV_DIR / f'{loss_variant}_optimized_loss_params.csv'}")
    print(f"[{DISPLAY_NAMES[loss_variant]}] candidate checkpoints saved under: {optimized_checkpoint_dir(loss_variant)}")


def parse_optimized_param_indices(items: List[str]) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid optimized param index '{item}'. Expected format loss=row, e.g. cwc=2.")
        name, index = item.split("=", 1)
        key = name.strip()
        if key not in LOSS_VARIANTS:
            raise ValueError(f"Unknown loss variant '{key}'. Choices: {', '.join(LOSS_VARIANTS)}")
        result[key] = int(index)
    return result


def load_optimized_row(loss_variant: str, args: argparse.Namespace) -> Tuple[pd.Series, str]:
    source = "feasible" if args.prefer_feasible_params else "optimized"
    path = CSV_DIR / f"{loss_variant}_{source}_loss_params.csv"
    if not path.exists():
        raise FileNotFoundError(f"{source.capitalize()} params file not found for {loss_variant}: {path}. Run --run-mode optimize first.")
    df = pd.read_csv(path)
    row_number = args.optimized_param_index_map.get(loss_variant, args.optimized_param_index)
    if row_number < 2:
        raise ValueError(f"{loss_variant} CSV file line must be >= 2 because line 1 is the header, got {row_number}.")
    index = row_number - 2
    if index >= len(df):
        raise IndexError(f"{loss_variant} CSV file line={row_number} out of range in {path} ({len(df)} data rows).")
    return df.iloc[index], source


def evaluate_optimized_checkpoint(loss_variant: str, bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> Dict[str, object]:
    row, source = load_optimized_row(loss_variant, args)
    checkpoint_path = Path(str(row["checkpoint_path"]))
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = build_model(bundle.n_features, args.window_size, device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    metrics, pred_frame = evaluate(model, bundle.test_loader, device, bundle.scaler_y, bundle.test_timestamps)
    save_prediction_artifacts(loss_variant, pred_frame)
    print(f"[{DISPLAY_NAMES[loss_variant]}] using {source} optimized checkpoint row {args.optimized_param_index_map.get(loss_variant, args.optimized_param_index)}: {checkpoint_path}")
    return {
        "model": loss_variant,
        "display_name": DISPLAY_NAMES[loss_variant],
        **metrics,
        "best_loss": float(row["search_best_loss"]) if "search_best_loss" in row and not pd.isna(row["search_best_loss"]) else float("nan"),
        "seconds": 0.0,
        "loss_params_json": str(row["loss_params_json"]),
    }


def evaluate_proposed_checkpoint(bundle: DataBundle, args: argparse.Namespace, device: torch.device) -> Dict[str, object]:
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
    model = build_proposed_source_model(bundle.n_features, args.window_size, device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    metrics, pred_frame = evaluate(model, bundle.test_loader, device, bundle.scaler_y, bundle.test_timestamps)
    save_prediction_artifacts("proposed", pred_frame)
    print(f"[Proposed] reused {PROPOSED_SOURCE_MODEL} CSV file line {PROPOSED_SOURCE_INDEX}: {checkpoint_path}")
    return {
        "model": "proposed",
        "display_name": DISPLAY_NAMES["proposed"],
        **metrics,
        "best_loss": float("nan"),
        "seconds": 0.0,
        "loss_params_json": "",
    }


def plot_metric_comparison(summary: pd.DataFrame) -> None:
    metrics = ["PICP", "PINAW", "RMSE_center", "MAE_center"]
    plot_summary = summary.copy()
    plot_summary["plot_model"] = plot_summary["display_name"]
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
    fig.savefig(FIGURE_DIR / "proposed_loss_ablation_metric_comparison.png", dpi=300)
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
    parser = argparse.ArgumentParser(description="Run loss-function ablations for the original Proposed architecture.")
    parser.add_argument("--losses", nargs="+", choices=list(LOSS_VARIANTS), default=list(LOSS_VARIANTS))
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
    parser.add_argument("--optimized-param-indices", nargs="*", default=[], help="Per-loss CSV file line numbers. Line 1 is the header, so line 2 is the first parameter row, e.g. cwc=2 li_pin2=5 li_pin2_physics=3.")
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
    parser.add_argument("--cwc-eta-min", type=float, default=10.0)
    parser.add_argument("--cwc-eta-max", type=float, default=100.0)
    parser.add_argument("--cwc-mu-min", type=float, default=0.90)
    parser.add_argument("--cwc-mu-max", type=float, default=0.99)
    parser.add_argument("--cwc-softness-min", type=float, default=10.0)
    parser.add_argument("--cwc-softness-max", type=float, default=100.0)
    parser.add_argument("--li-k1-min", type=float, default=0.5)
    parser.add_argument("--li-k1-max", type=float, default=10.0)
    parser.add_argument("--li-k2-min", type=float, default=0.1)
    parser.add_argument("--li-k2-max", type=float, default=5.0)
    parser.add_argument("--li-lamda1-min", type=float, default=1.0)
    parser.add_argument("--li-lamda1-max", type=float, default=12.0)
    parser.add_argument("--li-M-min", type=int, default=1)
    parser.add_argument("--li-M-max", type=int, default=200)
    parser.add_argument("--li-width-scale-min", type=float, default=0.0)
    parser.add_argument("--li-width-scale-max", type=float, default=1.0)
    parser.add_argument("--li-phy-weight-min", type=float, default=0.0)
    parser.add_argument("--li-phy-weight-max", type=float, default=1.0)
    args = parser.parse_args(argv)
    args.optimized_param_index_map = parse_optimized_param_indices(args.optimized_param_indices)
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.run_mode == "compare" and not args.use_optimized_checkpoints:
        raise ValueError("Use --use-optimized-checkpoints when comparing selected optimized loss candidates.")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loss variants: {', '.join(args.losses)}")
    bundle = split_bundle(args)

    if args.run_mode in ("optimize", "optimize-and-compare"):
        for loss_variant in args.losses:
            optimize_loss_variant(loss_variant, bundle, args, device)
        if args.run_mode == "optimize":
            return

    results = []
    for loss_variant in args.losses:
        results.append(evaluate_optimized_checkpoint(loss_variant, bundle, args, device))
    results.append(evaluate_proposed_checkpoint(bundle, args, device))

    metric_columns = ["model", "display_name", "PICP", "PINAW", "CWC", "RMSE_center", "MAE_center", "best_loss", "seconds", "loss_params_json"]
    summary = pd.DataFrame(results)[metric_columns]
    summary.to_csv(CSV_DIR / "proposed_loss_ablation_comparison_summary.csv", index=False, encoding="utf-8-sig")
    plot_metric_comparison(summary)
    plot_prediction_comparison(PREDICTION_FRAMES, "proposed_loss_ablation_prediction_comparison.png")
    print("\n==================== Final Loss-Ablation Metrics ====================")
    print(summary.to_string(index=False))
    print("Saved summary:", CSV_DIR / "proposed_loss_ablation_comparison_summary.csv")


if __name__ == "__main__":
    main()

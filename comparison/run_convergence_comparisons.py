"""Draw train-loss convergence curves for comparison experiments.

This script retrains selected comparison models only to collect train-loss
curves. It never writes model checkpoints and does not alter previously trained
weights. Proposed is loaded as the module-ablation source model
``mamba_frets`` with parameters from CSV file line 24, including the header
line, which means data row 23.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim

import run_proposed_arm_ablation as arm_exp
import run_proposed_frets_ablation as frets_exp
import run_proposed_loss_ablation as loss_exp
import run_timefrequency_baselines as tf_exp


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODULE_ABLATION_CSV_DIR = PROJECT_DIR / "results" / "comparison" / "proposed_module_ablation" / "csv"
PROPOSED_SOURCE_MODEL = "mamba_frets"
PROPOSED_SOURCE_FILE_LINE = 24
CONVERGENCE_LOSS_DISPLAY_NAMES = {
    "cwc": "CWC",
    "li_pin2": "Li",
    "li_pin2_physics": "Li+physics",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def proposed_source_params() -> Dict[str, float]:
    path = MODULE_ABLATION_CSV_DIR / f"{PROPOSED_SOURCE_MODEL}_optimized_loss_params.csv"
    if not path.exists():
        raise FileNotFoundError(f"Proposed source params not found: {path}")
    df = pd.read_csv(path)
    row_index = PROPOSED_SOURCE_FILE_LINE - 2
    if row_index < 0 or row_index >= len(df):
        raise IndexError(
            f"{PROPOSED_SOURCE_MODEL} CSV file line {PROPOSED_SOURCE_FILE_LINE} is out of range in {path} "
            f"({len(df)} data rows)."
        )
    row = df.iloc[row_index]
    return {
        "k1": float(row["k1"]),
        "k2": float(row["k2"]),
        "lamda1": float(row["lamda1"]),
        "u": float(row["u"]),
        "a": float(row["a"]),
        "M": int(row["M"]),
        "lamda_phy": float(row["lamda_phy"]),
    }


def csv_file_line_to_df_index(file_line: int) -> int:
    index = file_line - 2
    if index < 0:
        raise ValueError(f"CSV file line index must be >= 2 because line 1 is the header, got {file_line}.")
    return index


def selected_adjust_params(csv_dir: Path, model_name: str, file_line: int, prefer_feasible: bool) -> Dict[str, float]:
    suffix = "feasible_loss_params" if prefer_feasible else "optimized_loss_params"
    path = csv_dir / f"{model_name}_{suffix}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Selected params file not found: {path}")
    df = pd.read_csv(path)
    index = csv_file_line_to_df_index(file_line)
    if index >= len(df):
        raise IndexError(f"{model_name} CSV file line={file_line} out of range in {path} ({len(df)} data rows).")
    row = df.iloc[index]
    return {
        "k1": float(row["k1"]),
        "k2": float(row["k2"]),
        "lamda1": float(row["lamda1"]),
        "u": float(row["u"]),
        "a": float(row["a"]),
        "M": int(row["M"]),
        "lamda_phy": float(row["lamda_phy"]),
    }


def selected_loss_params(loss_variant: str, file_line: int, prefer_feasible: bool) -> Dict[str, float]:
    suffix = "feasible_loss_params" if prefer_feasible else "optimized_loss_params"
    path = loss_exp.CSV_DIR / f"{loss_variant}_{suffix}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Selected loss params file not found: {path}")
    df = pd.read_csv(path)
    index = csv_file_line_to_df_index(file_line)
    if index >= len(df):
        raise IndexError(f"{loss_variant} CSV file line={file_line} out of range in {path} ({len(df)} data rows).")
    row = df.iloc[index]
    return json.loads(str(row["loss_params_json"]))


def parse_index_map(items: Iterable[str], valid_names: Iterable[str]) -> Dict[str, int]:
    valid = {name.lower(): name for name in valid_names}
    result: Dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid file-line mapping '{item}'. Expected name=file_line.")
        raw_name, raw_index = item.split("=", 1)
        key = raw_name.strip().lower()
        if key not in valid:
            raise ValueError(f"Unknown name '{raw_name}'. Valid names: {', '.join(valid.values())}")
        result[valid[key]] = int(raw_index)
    return result


def train_curve_standard(
    label: str,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    train_loader,
    scaler_y,
    device: torch.device,
    args: argparse.Namespace,
    forward_kind: str,
) -> List[float]:
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)
    history: List[float] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for batch_idx, batch in enumerate(train_loader, start=1):
            if forward_kind == "timefrequency":
                x, y, gth, _ts = batch
                pred = model(x.to(device))
            elif forward_kind == "arm":
                x, y, gth, _ts, xt = batch
                pred = model(x.to(device), xt.to(device))
            elif forward_kind == "frets":
                x, y, gth, _ts, xt, frets_hidden = batch
                pred = model(x.to(device), xt.to(device), frets_hidden=frets_hidden.to(device))
            elif forward_kind == "proposed_from_frets":
                x, y, gth, *_rest = batch
                pred = model(x.to(device))
            else:
                raise ValueError(f"Unknown forward_kind: {forward_kind}")
            y = y.to(device)
            gth = gth.to(device)
            loss = criterion(pred, y, gth, scaler_y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total += loss.item() * x.size(0)
            seen += x.size(0)
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
        train_loss = total / max(seen, 1)
        history.append(train_loss)
        scheduler.step()
        print(f"[{label}] epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.6f}")
    return history


def train_curve_loss(
    label: str,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    train_loader,
    scaler_y,
    device: torch.device,
    args: argparse.Namespace,
    proposed_source: bool = False,
) -> List[float]:
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)
    history: List[float] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for batch_idx, (x, y, xt, g, t, h) in enumerate(train_loader, start=1):
            x = x.to(device)
            y = y.to(device)
            xt = xt.to(device)
            gth = torch.stack([g, t, h], dim=1).to(device)
            pred = model(x) if proposed_source else model(x, xt)
            if proposed_source:
                loss = criterion(pred, y, g.to(device), t.to(device), h.to(device), scaler_y)
            else:
                loss = criterion(pred, y, gth, scaler_y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total += loss.item() * x.size(0)
            seen += x.size(0)
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
        train_loss = total / max(seen, 1)
        history.append(train_loss)
        scheduler.step()
        print(f"[{label}] epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.6f}")
    return history


def save_convergence_plot(experiment_name: str, curves: Dict[str, List[float]], figure_dir: Path, csv_dir: Path) -> None:
    max_len = max(len(values) for values in curves.values())
    frame = pd.DataFrame({"epoch": np.arange(1, max_len + 1)})
    plt.figure(figsize=(10, 5.5))
    for label, values in curves.items():
        frame[label] = pd.Series(values)
        plt.plot(np.arange(1, len(values) + 1), values, linewidth=1.8, label=label)
    plt.title(f"{experiment_name} train-loss convergence")
    plt.xlabel("Epoch")
    plt.ylabel("Train loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    csv_path = csv_dir / f"{experiment_name}_train_convergence_curves.csv"
    fig_path = figure_dir / f"{experiment_name}_train_convergence_curves.png"
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved convergence CSV: {csv_path}")
    print(f"Saved convergence figure: {fig_path}")


def run_timefrequency(args: argparse.Namespace, device: torch.device) -> None:
    index_map = parse_index_map(args.timefrequency_param_indices, tf_exp.BASELINE_NAMES)
    bundle = tf_exp.split_bundle(args.data_path, args.window_size, args.batch_size, args.val_size, args.test_size, args.num_workers)
    curves: Dict[str, List[float]] = {}
    for model_name in args.timefrequency_models:
        row = index_map.get(model_name, args.optimized_param_index)
        params = selected_adjust_params(tf_exp.CSV_DIR, model_name, row, args.prefer_feasible_params)
        model = tf_exp.build_model(model_name, bundle.n_features, args.window_size, device)
        curves[tf_exp.display_model_name(model_name)] = train_curve_standard(
            tf_exp.display_model_name(model_name),
            model,
            tf_exp.AdjustLoss(**params),
            bundle.train_loader,
            bundle.scaler_y,
            device,
            args,
            "timefrequency",
        )
    if args.shared_proposed_curve is None:
        proposed_params = proposed_source_params()
        proposed = tf_exp.build_model("Mamba_Frets_KAN_ARM_in_res_gated", bundle.n_features, args.window_size, device)
        args.shared_proposed_curve = train_curve_standard(
            "Proposed",
            proposed,
            tf_exp.AdjustLoss(**proposed_params),
            bundle.train_loader,
            bundle.scaler_y,
            device,
            args,
            "timefrequency",
        )
    else:
        print("[Proposed] reuse train-loss convergence curve from the first comparison group.")
    curves["Proposed"] = args.shared_proposed_curve
    save_convergence_plot("timefrequency_baseline", curves, tf_exp.FIGURE_DIR, tf_exp.CSV_DIR)


def run_frets(args: argparse.Namespace, device: torch.device) -> None:
    index_map = parse_index_map(args.frets_param_indices, frets_exp.FRETS_VARIANTS)
    curves: Dict[str, List[float]] = {}
    proposed_bundle = None
    for variant in args.frets_models:
        model_name = frets_exp.model_name_from_variant(variant)
        bundle = frets_exp.split_bundle(args.data_path, args.window_size, args.batch_size, args.val_size, args.test_size, args.num_workers, variant)
        proposed_bundle = proposed_bundle or bundle
        row = index_map.get(variant, args.optimized_param_index)
        params = selected_adjust_params(frets_exp.CSV_DIR, model_name, row, args.prefer_feasible_params)
        model = frets_exp.build_model(bundle.n_features, args.window_size, device, variant)
        curves[frets_exp.display_model_name(model_name)] = train_curve_standard(
            frets_exp.display_model_name(model_name),
            model,
            frets_exp.AdjustLoss(**params),
            bundle.train_loader,
            bundle.scaler_y,
            device,
            args,
            "frets",
        )
    if proposed_bundle is None:
        raise ValueError("No FreTS replacement models selected.")
    if args.shared_proposed_curve is None:
        proposed_params = proposed_source_params()
        proposed = frets_exp.build_proposed_reference_model(proposed_bundle.n_features, args.window_size, device)
        args.shared_proposed_curve = train_curve_standard(
            "Proposed",
            proposed,
            frets_exp.AdjustLoss(**proposed_params),
            proposed_bundle.train_loader,
            proposed_bundle.scaler_y,
            device,
            args,
            "proposed_from_frets",
        )
    else:
        print("[Proposed] reuse train-loss convergence curve from the first comparison group.")
    curves["Proposed"] = args.shared_proposed_curve
    save_convergence_plot("proposed_frets_comparison", curves, frets_exp.FIGURE_DIR, frets_exp.CSV_DIR)


def run_arm(args: argparse.Namespace, device: torch.device) -> None:
    index_map = parse_index_map(args.arm_param_indices, arm_exp.ARM_VARIANTS)
    bundle = arm_exp.split_bundle(args.data_path, args.window_size, args.batch_size, args.val_size, args.test_size, args.num_workers)
    curves: Dict[str, List[float]] = {}
    for variant in args.arm_models:
        model_name = arm_exp.model_name_from_variant(variant)
        row = index_map.get(variant, args.optimized_param_index)
        params = selected_adjust_params(arm_exp.CSV_DIR, model_name, row, args.prefer_feasible_params)
        model = arm_exp.build_model(bundle.n_features, args.window_size, device, variant)
        curves[arm_exp.display_model_name(model_name)] = train_curve_standard(
            arm_exp.display_model_name(model_name),
            model,
            arm_exp.AdjustLoss(**params),
            bundle.train_loader,
            bundle.scaler_y,
            device,
            args,
            "arm",
        )
    if args.shared_proposed_curve is None:
        proposed_params = proposed_source_params()
        proposed = arm_exp.build_proposed_reference_model(bundle.n_features, args.window_size, device)
        args.shared_proposed_curve = train_curve_standard(
            "Proposed",
            proposed,
            arm_exp.AdjustLoss(**proposed_params),
            bundle.train_loader,
            bundle.scaler_y,
            device,
            args,
            "proposed_from_frets",
        )
    else:
        print("[Proposed] reuse train-loss convergence curve from the first comparison group.")
    curves["Proposed"] = args.shared_proposed_curve
    save_convergence_plot("proposed_arm_comparison", curves, arm_exp.FIGURE_DIR, arm_exp.CSV_DIR)


def run_loss(args: argparse.Namespace, device: torch.device) -> None:
    index_map = parse_index_map(args.loss_param_indices, loss_exp.LOSS_VARIANTS)
    loss_args = argparse.Namespace(
        data_path=args.data_path,
        window_size=args.window_size,
        batch_size=args.batch_size,
        val_size=args.val_size,
        test_size=args.test_size,
        num_workers=args.num_workers,
        search_subset_size=args.search_subset_size,
    )
    bundle = loss_exp.split_bundle(loss_args)
    curves: Dict[str, List[float]] = {}
    for variant in args.loss_models:
        row = index_map.get(variant, args.optimized_param_index)
        params = selected_loss_params(variant, row, args.prefer_feasible_params)
        model = loss_exp.build_model(bundle.n_features, args.window_size, device)
        display_name = CONVERGENCE_LOSS_DISPLAY_NAMES[variant]
        curves[display_name] = train_curve_loss(
            display_name,
            model,
            loss_exp.build_loss(variant, params),
            bundle.train_loader,
            bundle.scaler_y,
            device,
            args,
        )
    if args.shared_proposed_curve is None:
        proposed_params = proposed_source_params()
        proposed = loss_exp.build_proposed_source_model(bundle.n_features, args.window_size, device)
        args.shared_proposed_curve = train_curve_loss(
            "Proposed",
            proposed,
            loss_exp.build_loss("proposed", proposed_params),
            bundle.train_loader,
            bundle.scaler_y,
            device,
            args,
            proposed_source=True,
        )
    else:
        print("[Proposed] reuse train-loss convergence curve from the first comparison group.")
    curves["Proposed"] = args.shared_proposed_curve
    save_convergence_plot("proposed_loss_comparison", curves, loss_exp.FIGURE_DIR, loss_exp.CSV_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw train-loss convergence curves for comparison experiments without saving model weights.")
    parser.add_argument("--experiments", nargs="+", choices=["timefrequency", "frets", "arm", "loss", "all"], default=["all"])
    parser.add_argument("--data-path", type=Path, default=PROJECT_DIR / "datasets" / "daytime_6-18_dataset.csv")
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-size", type=float, default=0.0)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--search-subset-size", type=int, default=4096)
    parser.add_argument("--optimized-param-index", type=int, default=2, help="Fallback CSV file line number. Line 1 is the header, so line 2 is the first parameter row.")
    parser.add_argument("--prefer-feasible-params", action="store_true", help="Read selected rows from *_feasible_loss_params.csv instead of *_optimized_loss_params.csv.")
    parser.add_argument("--timefrequency-models", nargs="+", choices=list(tf_exp.BASELINE_NAMES), default=list(tf_exp.BASELINE_NAMES))
    parser.add_argument("--timefrequency-param-indices", nargs="*", default=[], help="Per-model CSV file line numbers; line 2 is the first parameter row, e.g. FreTS=3 TimeXer=6 GRU=9.")
    parser.add_argument("--frets-models", nargs="+", choices=list(frets_exp.FRETS_VARIANTS), default=list(frets_exp.FRETS_VARIANTS))
    parser.add_argument("--frets-param-indices", nargs="*", default=[], help="Per-model CSV file line numbers; line 2 is the first parameter row, e.g. ceemdan=3 eemd=6 dwt=4.")
    parser.add_argument("--arm-models", nargs="+", choices=list(arm_exp.ARM_VARIANTS), default=list(arm_exp.ARM_VARIANTS))
    parser.add_argument("--arm-param-indices", nargs="*", default=[], help="Per-model CSV file line numbers; line 2 is the first parameter row, e.g. se=6 self_attention=10 channel_spatial=3.")
    parser.add_argument("--loss-models", nargs="+", choices=list(loss_exp.LOSS_VARIANTS), default=list(loss_exp.LOSS_VARIANTS))
    parser.add_argument("--loss-param-indices", nargs="*", default=[], help="Per-loss CSV file line numbers; line 2 is the first parameter row, e.g. cwc=21 li_pin2=18 li_pin2_physics=17.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.shared_proposed_curve: Optional[List[float]] = None
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiments = {"timefrequency", "frets", "arm", "loss"} if "all" in args.experiments else set(args.experiments)
    print(f"Using device: {device}")
    print(f"Proposed params source: {MODULE_ABLATION_CSV_DIR / f'{PROPOSED_SOURCE_MODEL}_optimized_loss_params.csv'} file line {PROPOSED_SOURCE_FILE_LINE}")
    if "timefrequency" in experiments:
        run_timefrequency(args, device)
    if "frets" in experiments:
        run_frets(args, device)
    if "arm" in experiments:
        run_arm(args, device)
    if "loss" in experiments:
        run_loss(args, device)


if __name__ == "__main__":
    main()

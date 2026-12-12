"""
Experiment 4 -- Parallel CrossNet (DCN-v2) Feature Interaction on UCI Abalone.

Adds a parallel DCN-v2 CrossNet branch (Wang et al., WWW 2021) directly from
the embedded feature sequence ``Z in R^{B x J x d_model}`` to compute explicit
multiplicative non-linear feature interactions:
    x_{l+1} = x_0 * (W_l x_l + b_l) + x_l   (with low-rank W_l = U_l V_l^T)
replacing simple linear interaction (``zW``), while keeping the exact 5-fold CV
protocol, PLE + Avg Pool Mamba backbone, optimizer, LR, batch size, and early
stopping identical to ``train_abalone.py``.

Output:
    results/exp4_crossnet_abalone.json
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

if "--device" in sys.argv:
    _idx = sys.argv.index("--device")
    if _idx + 1 < len(sys.argv) and sys.argv[_idx + 1] == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch

from mambular.configs import DefaultMambularConfig
from src.data import prepare_abalone_folds
from src.explain import capture_models
from src.trainer import train_and_evaluate_fold

try:
    from scipy.stats import ttest_rel
except ImportError:  # pragma: no cover
    ttest_rel = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Experiment 4: Mambular with Parallel CrossNet (DCN-v2) on Abalone."
    )
    parser.add_argument("--data-path", type=str, default="data/abalone.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--n-bins", type=int, default=64)
    parser.add_argument(
        "--crossnet-layers",
        type=int,
        default=2,
        help="Number of DCN-v2 cross layers (default: 2 -> up to 3rd-order crosses).",
    )
    parser.add_argument(
        "--crossnet-low-rank",
        type=int,
        default=32,
        help="Low-rank bottleneck r for W_l = U_l V_l^T (<=0 uses full-rank D x D).",
    )
    parser.add_argument(
        "--crossnet-dropout",
        type=float,
        default=0.0,
        help="Dropout rate after each CrossNet layer (default: 0.0).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Run only these 1-indexed folds (default: all).",
    )
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument(
        "--baseline-json", type=str, default="results/baseline_abalone.json"
    )
    parser.add_argument("--output-dir", type=str, default="results")
    return parser.parse_args()


def _extract_crossnet_stats(model) -> dict:
    cross_params = sum(p.numel() for p in model.crossnet.parameters() if p.requires_grad)
    norm_params = sum(p.numel() for p in model.cross_norm.parameters() if p.requires_grad)
    layer_norms = []
    for idx, layer in enumerate(model.crossnet.layers):
        if hasattr(layer, "u_proj"):
            w_eff = (layer.u_proj.weight @ layer.v_proj.weight).detach()
        else:
            w_eff = layer.weight.weight.detach()
        layer_norms.append(
            {
                "layer": idx + 1,
                "weight_fro_norm": float(torch.linalg.norm(w_eff).item()),
                "bias_l2_norm": float(torch.linalg.norm(layer.bias.detach()).item()),
            }
        )
    return {
        "crossnet_params": int(cross_params + norm_params),
        "layer_norms": layer_norms,
    }


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    low_rank = args.crossnet_low_rank if args.crossnet_low_rank > 0 else None
    config = DefaultMambularConfig(
        use_learnable_interaction=False,
        use_crossnet=True,
        crossnet_layers=args.crossnet_layers,
        crossnet_low_rank=low_rank,
        crossnet_dropout=args.crossnet_dropout,
    )

    rank_desc = f"low_rank={low_rank}" if low_rank is not None else "full_rank"
    print(f"Device        : {device}")
    print(
        f"Config        : d_model={config.d_model}, n_layers={config.n_layers}, "
        f"d_state={config.d_state}, pooling={config.pooling_method}, ple_bins={args.n_bins}, "
        f"crossnet=(layers={config.crossnet_layers}, {rank_desc}, dropout={config.crossnet_dropout})"
    )
    print(
        f"Training      : lr={config.lr}, weight_decay={config.weight_decay}, "
        f"batch_size={args.batch_size}, max_epochs={args.epochs}, patience={args.patience}"
    )

    folds = prepare_abalone_folds(
        data_path=args.data_path,
        n_splits=args.n_splits,
        n_bins=args.n_bins,
        seed=args.seed,
    )
    if args.folds is not None:
        folds = [f for f in folds if f.fold in set(args.folds)]
        if not folds:
            raise SystemExit(f"--folds {args.folds} matched no fold (1..{args.n_splits})")

    fold_records = []
    for fold_data in folds:
        with capture_models() as models:
            res = train_and_evaluate_fold(
                fold_data=fold_data,
                config=config,
                device=device,
                max_epochs=args.epochs,
                batch_size=args.batch_size,
                patience=args.patience,
                seed=args.seed,
            )
        model = models[-1]
        record = asdict(res)
        record["crossnet_stats"] = _extract_crossnet_stats(model)
        fold_records.append(record)

        print(
            f"Fold {res.fold}/{args.n_splits} | "
            f"split=({fold_data.n_train}/{fold_data.n_val}/{fold_data.n_test}) | "
            f"params={res.trainable_params:,} | "
            f"best_epoch={res.best_epoch}/{res.epochs_ran} | "
            f"val_mse={res.best_val_loss:.4f} | "
            f"test_mse={res.test_mse:.4f} | "
            f"{res.avg_epoch_sec:.2f}s/epoch",
            flush=True,
        )

    mses = np.array([r["test_mse"] for r in fold_records], dtype=np.float64)
    mean_mse = float(mses.mean())
    std_mse = float(mses.std())
    mean_params = int(np.mean([r["trainable_params"] for r in fold_records]))
    avg_epoch_sec = float(np.mean([r["avg_epoch_sec"] for r in fold_records]))
    mean_crossnet_params = int(
        np.mean([r["crossnet_stats"]["crossnet_params"] for r in fold_records])
    )

    print("-" * 72)
    print(f"Mambular+CrossNet {len(fold_records)}-Fold MSE (Abalone) : {mean_mse:.4f} +/- {std_mse:.4f}")
    print(
        f"Mean Trainable Parameters             : {mean_params:,} "
        f"(CrossNet branch: {mean_crossnet_params:,})"
    )
    print(f"Avg Time / Epoch                      : {avg_epoch_sec:.2f}s")

    comparison = None
    baseline_path = Path(args.baseline_json)
    if baseline_path.exists():
        base = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_by_fold = {int(f["fold"]): f for f in base["folds"]}
        paired = [
            (r["fold"], float(base_by_fold[r["fold"]]["test_mse"]), float(r["test_mse"]))
            for r in fold_records
            if r["fold"] in base_by_fold
        ]
        if paired:
            base_arr = np.array([p[1] for p in paired], dtype=np.float64)
            cross_arr = np.array([p[2] for p in paired], dtype=np.float64)
            deltas = cross_arr - base_arr
            pval = None
            if len(paired) >= 2 and ttest_rel is not None and not np.allclose(base_arr, cross_arr):
                _, p = ttest_rel(base_arr, cross_arr)
                pval = None if np.isnan(p) else float(p)

            comparison = {
                "baseline_json": str(baseline_path),
                "folds_compared": [p[0] for p in paired],
                "baseline_mean_test_mse": float(base_arr.mean()),
                "crossnet_mean_test_mse": float(cross_arr.mean()),
                "mean_delta_mse_crossnet_minus_baseline": float(deltas.mean()),
                "std_delta_mse": float(deltas.std()),
                "paired_t_test_pvalue": pval,
                "per_fold_delta": {int(p[0]): float(d) for p, d in zip(paired, deltas)},
                "baseline_mean_params": base.get("mean_trainable_params"),
            }
            pval_msg = f", p={pval:.4f}" if pval is not None else ""
            print(
                f"Baseline (same folds)                 : {comparison['baseline_mean_test_mse']:.4f} | "
                f"delta (CrossNet - base) = {comparison['mean_delta_mse_crossnet_minus_baseline']:+.4f} "
                f"(std {comparison['std_delta_mse']:.4f}{pval_msg}; negative = CrossNet better)"
            )
    print("Paper Target (Table 5, p. 12)         : 0.452  +/- 0.043")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "exp4_crossnet_abalone.json"
    payload = {
        "experiment": "exp4_parallel_crossnet_dcnv2",
        "dataset": "abalone",
        "paper_target_mse_mean": 0.452,
        "paper_target_mse_std": 0.043,
        "device": str(device),
        "seed": args.seed,
        "n_bins": args.n_bins,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "use_crossnet": True,
        "use_learnable_interaction": False,
        "crossnet_layers": args.crossnet_layers,
        "crossnet_low_rank": low_rank,
        "crossnet_dropout": args.crossnet_dropout,
        "mean_test_mse": mean_mse,
        "std_test_mse": std_mse,
        "mean_trainable_params": mean_params,
        "mean_crossnet_params": mean_crossnet_params,
        "avg_epoch_sec": avg_epoch_sec,
        "comparison_with_baseline": comparison,
        "folds": fold_records,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {json_path}")


if __name__ == "__main__":
    main()


"""
Experiment 2 -- Residual Gated Attention Pooling (RGAP) on UCI Abalone.

Runs the *same* 5-fold CV protocol as ``train_abalone.py`` (same folds, seed,
optimiser, early stopping; ``src/data.py`` and ``src/trainer.py`` are untouched),
changing only ``pooling_method: avg -> rgap``. After each fold it extracts
per-feature importance from the trained model and finally writes:

    results/exp2_rgap_abalone.json        metrics + importance per fold
    results/exp2_feature_importance.csv   aggregated importance table
    results/exp2_feature_importance.png   feature-importance figure
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mambular.configs import DefaultMambularConfig
from src.data import prepare_abalone_folds
from src.explain import (
    attention_importance,
    capture_models,
    permutation_importance,
    plot_feature_importance,
    sequence_feature_names,
)
from src.trainer import train_and_evaluate_fold


def parse_args():
    parser = argparse.ArgumentParser(
        description="Experiment 2: Mambular with Residual Gated Attention Pooling on Abalone."
    )
    parser.add_argument("--data-path", type=str, default="data/abalone.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--n-bins", type=int, default=64)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument(
        "--attn-dim",
        type=int,
        default=None,
        help="Hidden size of the gated attention scorer (default: d_model // 2).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Run only these 1-indexed folds (default: all). Handy for quick checks.",
    )
    parser.add_argument(
        "--perm-repeats",
        type=int,
        default=5,
        help="Shuffles per feature for permutation importance (0 disables it).",
    )
    parser.add_argument(
        "--baseline-json", type=str, default="results/baseline_abalone.json"
    )
    parser.add_argument("--output-dir", type=str, default="results")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    config = DefaultMambularConfig(pooling_method="rgap")
    if args.attn_dim is not None:
        config.pooling_attn_dim = args.attn_dim

    print(f"Device        : {device}")
    print(
        f"Config        : d_model={config.d_model}, n_layers={config.n_layers}, "
        f"d_state={config.d_state}, pooling={config.pooling_method} "
        f"(attn_dim={args.attn_dim or config.d_model // 2}), ple_bins={args.n_bins}"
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
    attn_by_fold, perm_by_fold = [], []
    feature_names = None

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
        model = models[-1]  # holds the best-validation weights

        feature_names = sequence_feature_names(
            fold_data.num_feature_info,
            fold_data.cat_feature_info,
            model.embedding_layer.feature_order,
        )
        attn_mean, attn_std = attention_importance(
            model, fold_data.test_dataset, device, batch_size=args.batch_size
        )
        attn_by_fold.append(attn_mean)

        record = asdict(res)
        record["attention_mean"] = dict(zip(feature_names, map(float, attn_mean)))
        record["attention_sample_std"] = dict(zip(feature_names, map(float, attn_std)))

        if args.perm_repeats > 0:
            perm, base_mse = permutation_importance(
                model,
                fold_data.test_dataset,
                num_names=list(fold_data.num_feature_info),
                cat_names=list(fold_data.cat_feature_info),
                sequence_names=feature_names,
                device=device,
                n_repeats=args.perm_repeats,
                seed=args.seed + fold_data.fold,
                batch_size=args.batch_size,
            )
            perm_by_fold.append(perm)
            record["permutation_delta_mse"] = dict(zip(feature_names, map(float, perm)))
            record["permutation_base_mse"] = base_mse
        fold_records.append(record)

        top = feature_names[int(np.argmax(attn_mean))]
        print(
            f"Fold {res.fold}/{args.n_splits} | "
            f"split=({fold_data.n_train}/{fold_data.n_val}/{fold_data.n_test}) | "
            f"params={res.trainable_params:,} | "
            f"best_epoch={res.best_epoch}/{res.epochs_ran} | "
            f"val_mse={res.best_val_loss:.4f} | test_mse={res.test_mse:.4f} | "
            f"{res.avg_epoch_sec:.2f}s/epoch | top-attention={top}",
            flush=True,
        )

    mses = np.array([r["test_mse"] for r in fold_records])
    mean_mse, std_mse = float(mses.mean()), float(mses.std())
    mean_params = int(np.mean([r["trainable_params"] for r in fold_records]))

    print("-" * 72)
    print(f"Mambular+RGAP {len(fold_records)}-Fold MSE (Abalone) : {mean_mse:.4f} +/- {std_mse:.4f}")
    print(f"Mean Trainable Parameters         : {mean_params:,}")

    comparison = None
    baseline_path = Path(args.baseline_json)
    if baseline_path.exists():
        base = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_by_fold = {f["fold"]: f for f in base["folds"]}
        paired = [
            (r["fold"], base_by_fold[r["fold"]]["test_mse"], r["test_mse"])
            for r in fold_records
            if r["fold"] in base_by_fold
        ]
        if paired:
            deltas = np.array([rgap - avg for _, avg, rgap in paired])
            comparison = {
                "baseline_json": str(baseline_path),
                "folds_compared": [p[0] for p in paired],
                "baseline_mean_test_mse": float(np.mean([p[1] for p in paired])),
                "rgap_mean_test_mse": float(np.mean([p[2] for p in paired])),
                "mean_delta_mse_rgap_minus_baseline": float(deltas.mean()),
                "std_delta_mse": float(deltas.std()),
                "per_fold_delta": {int(p[0]): float(d) for p, d in zip(paired, deltas)},
                "baseline_mean_params": base.get("mean_trainable_params"),
            }
            print(
                f"Baseline (avg pooling, same folds): {comparison['baseline_mean_test_mse']:.4f} | "
                f"delta (RGAP - avg) = {comparison['mean_delta_mse_rgap_minus_baseline']:+.4f} "
                f"(per-fold std {comparison['std_delta_mse']:.4f}; negative = RGAP better)"
            )
    print("Paper Target (Table 5, p. 12)     : 0.452  +/- 0.043")

    # ---- aggregate feature importance ------------------------------------
    attn_arr = np.stack(attn_by_fold)
    perm_arr = np.stack(perm_by_fold) if perm_by_fold else None
    table = pd.DataFrame(
        {
            "feature": feature_names,
            "attention_mean": attn_arr.mean(axis=0),
            "attention_std_over_folds": attn_arr.std(axis=0),
            "uniform_reference": 1.0 / len(feature_names),
            "attention_relative_to_uniform": attn_arr.mean(axis=0) * len(feature_names),
        }
    )
    if perm_arr is not None:
        table["permutation_delta_mse_mean"] = perm_arr.mean(axis=0)
        table["permutation_delta_mse_std_over_folds"] = perm_arr.std(axis=0)
    table = table.sort_values("attention_mean", ascending=False).reset_index(drop=True)

    print("-" * 72)
    print("Feature importance (sorted by mean attention; uniform = "
          f"{1.0 / len(feature_names):.3f}):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if perm_arr is not None and len(feature_names) > 2:
        rho = table["attention_mean"].corr(
            table["permutation_delta_mse_mean"], method="spearman"
        )
        print(f"Spearman(attention, permutation) over {len(feature_names)} features: {rho:.2f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "exp2_rgap_abalone.json"
    csv_path = out_dir / "exp2_feature_importance.csv"
    png_path = out_dir / "exp2_feature_importance.png"

    payload = {
        "experiment": "exp2_residual_gated_attention_pooling",
        "dataset": "abalone",
        "paper_target_mse_mean": 0.452,
        "paper_target_mse_std": 0.043,
        "device": str(device),
        "seed": args.seed,
        "n_bins": args.n_bins,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "pooling_method": "rgap",
        "attn_dim": args.attn_dim or config.d_model // 2,
        "perm_repeats": args.perm_repeats,
        "feature_order": feature_names,
        "mean_test_mse": mean_mse,
        "std_test_mse": std_mse,
        "mean_trainable_params": mean_params,
        "comparison_with_baseline": comparison,
        "folds": fold_records,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    table.to_csv(csv_path, index=False)
    plot_feature_importance(feature_names, attn_arr, perm_arr, png_path)
    print(f"Saved: {json_path}\n       {csv_path}\n       {png_path}")


if __name__ == "__main__":
    main()

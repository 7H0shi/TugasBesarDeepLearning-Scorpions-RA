"""
Experiment 1 -- Learnable Periodic Embedding (PLR) on UCI Abalone.

Replaces the frozen decision-tree PLE numerical encoding with end-to-end
learnable Periodic-Linear-SiLU (PLR) embeddings (Gorishniy et al., NeurIPS 2022),
while keeping the exact 5-fold CV protocol, optimizer, LR, batch size, early
stopping, and Mamba backbone identical to ``train_abalone.py``.

Output:
    results/exp1_plr_abalone.json
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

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
        description="Experiment 1: Mambular with Learnable Periodic Embedding (PLR) on Abalone."
    )
    parser.add_argument("--data-path", type=str, default="data/abalone.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--n-frequencies", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=0.1)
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


def _extract_frequency_stats(model, num_names):
    stats = {}
    for name, emb in zip(num_names, model.embedding_layer.num_embeddings):
        c = emb.coefficients.detach().cpu().numpy().ravel()
        stats[name] = {
            "mean_abs_freq": float(np.mean(np.abs(c))),
            "std_freq": float(np.std(c)),
            "max_abs_freq": float(np.max(np.abs(c))),
        }
    return stats


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    config = DefaultMambularConfig(
        numerical_embedding_type="plr",
        plr_n_frequencies=args.n_frequencies,
        plr_sigma=args.sigma,
    )

    print(f"Device        : {device}")
    print(
        f"Config        : d_model={config.d_model}, n_layers={config.n_layers}, "
        f"d_state={config.d_state}, num_emb=plr "
        f"(n_freq={config.plr_n_frequencies}, sigma={config.plr_sigma}), "
        f"pooling={config.pooling_method}"
    )
    print(
        f"Training      : lr={config.lr}, weight_decay={config.weight_decay}, "
        f"batch_size={args.batch_size}, max_epochs={args.epochs}, patience={args.patience}"
    )

    folds = prepare_abalone_folds(
        data_path=args.data_path,
        n_splits=args.n_splits,
        seed=args.seed,
        numerical_preprocessing="normalization",
    )
    if args.folds is not None:
        folds = [f for f in folds if f.fold in set(args.folds)]
        if not folds:
            raise SystemExit(f"--folds {args.folds} matched no fold (1..{args.n_splits})")

    fold_records = []
    freq_by_fold = []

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
        freq_stats = _extract_frequency_stats(
            model, list(fold_data.num_feature_info.keys())
        )
        freq_by_fold.append(freq_stats)

        record = asdict(res)
        record["learned_frequencies"] = freq_stats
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

    num_names = list(folds[0].num_feature_info.keys())
    learned_frequency_summary = {
        feat: {
            "mean_abs_freq": float(
                np.mean([f[feat]["mean_abs_freq"] for f in freq_by_fold])
            ),
            "max_abs_freq": float(
                np.mean([f[feat]["max_abs_freq"] for f in freq_by_fold])
            ),
        }
        for feat in num_names
    }

    print("-" * 72)
    print(f"Mambular+PLR {len(fold_records)}-Fold MSE (Abalone) : {mean_mse:.4f} +/- {std_mse:.4f}")
    print(f"Mean Trainable Parameters        : {mean_params:,}")
    print(f"Avg Time / Epoch                 : {avg_epoch_sec:.2f}s")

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
            plr_arr = np.array([p[2] for p in paired], dtype=np.float64)
            deltas = plr_arr - base_arr
            pval = None
            if len(paired) >= 2 and ttest_rel is not None and not np.allclose(base_arr, plr_arr):
                _, p = ttest_rel(base_arr, plr_arr)
                pval = None if np.isnan(p) else float(p)

            comparison = {
                "baseline_json": str(baseline_path),
                "folds_compared": [p[0] for p in paired],
                "baseline_mean_test_mse": float(base_arr.mean()),
                "plr_mean_test_mse": float(plr_arr.mean()),
                "mean_delta_mse_plr_minus_baseline": float(deltas.mean()),
                "std_delta_mse": float(deltas.std()),
                "paired_t_test_pvalue": pval,
                "per_fold_delta": {int(p[0]): float(d) for p, d in zip(paired, deltas)},
                "baseline_mean_params": base.get("mean_trainable_params"),
            }
            pval_msg = f", p={pval:.4f}" if pval is not None else ""
            print(
                f"Baseline (PLE, same folds)       : {comparison['baseline_mean_test_mse']:.4f} | "
                f"delta (PLR - PLE) = {comparison['mean_delta_mse_plr_minus_baseline']:+.4f} "
                f"(std {comparison['std_delta_mse']:.4f}{pval_msg}; negative = PLR better)"
            )
    print("Paper Target (Table 5, p. 12)    : 0.452  +/- 0.043")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "exp1_plr_abalone.json"
    payload = {
        "experiment": "exp1_learnable_periodic_embedding_plr",
        "dataset": "abalone",
        "paper_target_mse_mean": 0.452,
        "paper_target_mse_std": 0.043,
        "device": str(device),
        "seed": args.seed,
        "numerical_preprocessing": "normalization",
        "numerical_embedding_type": "plr",
        "plr_n_frequencies": args.n_frequencies,
        "plr_sigma": args.sigma,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "mean_test_mse": mean_mse,
        "std_test_mse": std_mse,
        "mean_trainable_params": mean_params,
        "avg_epoch_sec": avg_epoch_sec,
        "comparison_with_baseline": comparison,
        "learned_frequency_summary": learned_frequency_summary,
        "folds": fold_records,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {json_path}")


if __name__ == "__main__":
    main()

"""
Experiment 3 -- Mamba Block: Weight-Shared Bidirectional SSM + full-sequence kernel (K = J)
on UCI Abalone.

Same 5-fold CV protocol as ``train_abalone.py`` (same folds, seed, optimiser, early
stopping; ``src/data.py`` and ``src/trainer.py`` are untouched). Only the Mamba block
changes. ``--variant`` selects one cell of the ablation grid:

    full            bidirectional + shared weights + K = J      (Experiment 3)
    kernel_only     unidirectional                  + K = J
    bi_separate     bidirectional, separate weights (paper)  + K = 4
    bi_shared_only  bidirectional + shared weights           + K = 4

Output (default): results/exp3_bissm_abalone.json (``full``); other variants write
results/exp3_<variant>_abalone.json so they never overwrite the main file.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from mambular.configs import DefaultMambularConfig
from src.data import prepare_abalone_folds
from src.trainer import train_and_evaluate_fold

VARIANTS = {
    "full": dict(
        bidirectional=True, share_bidirectional_weights=True, full_sequence_kernel=True
    ),
    "kernel_only": dict(
        bidirectional=False, share_bidirectional_weights=False, full_sequence_kernel=True
    ),
    "bi_separate": dict(
        bidirectional=True, share_bidirectional_weights=False, full_sequence_kernel=False
    ),
    "bi_shared_only": dict(
        bidirectional=True, share_bidirectional_weights=True, full_sequence_kernel=False
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Experiment 3: shared bidirectional SSM + K=J on Abalone."
    )
    parser.add_argument("--variant", choices=list(VARIANTS), default="full")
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
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Run only these 1-indexed folds (default: all). Handy for quick checks.",
    )
    parser.add_argument(
        "--shuffle-embeddings",
        action="store_true",
        help="Randomly permute the feature tokens (order-sensitivity check).",
    )
    parser.add_argument("--output-dir", type=str, default="results")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )

    config = DefaultMambularConfig(
        shuffle_embeddings=args.shuffle_embeddings, **VARIANTS[args.variant]
    )
    print(f"Device        : {device}")
    print(
        f"Variant       : {args.variant} | bidirectional={config.bidirectional} "
        f"shared={config.share_bidirectional_weights} "
        f"K=J={config.full_sequence_kernel} (else d_conv={config.d_conv}) "
        f"shuffle={config.shuffle_embeddings}"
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

    results = []
    for fold_data in folds:
        res = train_and_evaluate_fold(
            fold_data=fold_data,
            config=config,
            device=device,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            seed=args.seed,
        )
        results.append(res)
        print(
            f"Fold {res.fold}/{args.n_splits} | "
            f"params={res.trainable_params:,} | "
            f"best_epoch={res.best_epoch}/{res.epochs_ran} | "
            f"val_mse={res.best_val_loss:.4f} | test_mse={res.test_mse:.4f} | "
            f"{res.avg_epoch_sec:.2f}s/epoch",
            flush=True,
        )

    mses = [r.test_mse for r in results]
    mean_mse, std_mse = float(np.mean(mses)), float(np.std(mses))
    mean_params = int(np.mean([r.trainable_params for r in results]))
    print("-" * 72)
    print(f"Exp 3 [{args.variant}] 5-Fold MSE (Abalone): {mean_mse:.4f} +/- {std_mse:.4f}")
    print(f"Mean Trainable Parameters       : {mean_params:,} (baseline ~331k)")

    name = (
        "exp3_bissm_abalone"
        if args.variant == "full"
        else f"exp3_{args.variant}_abalone"
    )
    if args.shuffle_embeddings:
        name += "_shuffled"
    out_path = Path(args.output_dir) / f"{name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "abalone",
        "experiment": "exp3",
        "variant": args.variant,
        "bidirectional": config.bidirectional,
        "share_bidirectional_weights": config.share_bidirectional_weights,
        "full_sequence_kernel": config.full_sequence_kernel,
        "shuffle_embeddings": config.shuffle_embeddings,
        "device": str(device),
        "seed": args.seed,
        "n_bins": args.n_bins,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "mean_test_mse": mean_mse,
        "std_test_mse": std_mse,
        "mean_trainable_params": mean_params,
        "folds": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()

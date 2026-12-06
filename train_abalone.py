import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from mambular.configs import DefaultMambularConfig
from src.data import prepare_abalone_folds
from src.trainer import train_and_evaluate_fold


def parse_args():
    parser = argparse.ArgumentParser(
        description="Replicate exact Mambular baseline (Thielmann et al., 2024) on UCI Abalone."
    )
    parser.add_argument("--data-path", type=str, default="data/abalone.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--n-bins", type=int, default=64)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    parser.add_argument(
        "--output", type=str, default="results/baseline_abalone.json"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    config = DefaultMambularConfig()
    print(f"Device        : {device}")
    print(
        f"Config        : d_model={config.d_model}, n_layers={config.n_layers}, "
        f"d_state={config.d_state}, d_conv={config.d_conv}, norm={config.norm}, "
        f"pooling={config.pooling_method}, ple_bins={args.n_bins}"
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
            f"split=({fold_data.n_train}/{fold_data.n_val}/{fold_data.n_test}) | "
            f"params={res.trainable_params:,} | "
            f"best_epoch={res.best_epoch}/{res.epochs_ran} | "
            f"val_mse={res.best_val_loss:.4f} | "
            f"test_mse={res.test_mse:.4f} | "
            f"{res.avg_epoch_sec:.2f}s/epoch",
            flush=True,
        )

    mses = [r.test_mse for r in results]
    mean_mse = float(np.mean(mses))
    std_mse = float(np.std(mses))
    mean_params = int(np.mean([r.trainable_params for r in results]))
    mean_epoch_sec = float(np.mean([r.avg_epoch_sec for r in results]))

    print("-" * 72)
    print(f"Mambular 5-Fold MSE (Abalone) : {mean_mse:.4f} +/- {std_mse:.4f}")
    print("Paper Target (Table 5, p. 12) : 0.452  +/- 0.043")
    print(f"Mean Trainable Parameters     : {mean_params:,} (Paper Table 23: ~331k)")
    print(f"Avg Time / Epoch              : {mean_epoch_sec:.2f}s")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "abalone",
        "paper_target_mse_mean": 0.452,
        "paper_target_mse_std": 0.043,
        "paper_params": "331k",
        "device": str(device),
        "seed": args.seed,
        "n_bins": args.n_bins,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "mean_test_mse": mean_mse,
        "std_test_mse": std_mse,
        "mean_trainable_params": mean_params,
        "avg_epoch_sec": mean_epoch_sec,
        "folds": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()

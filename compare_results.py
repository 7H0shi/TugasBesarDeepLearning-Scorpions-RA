"""
Compare 5-fold CV results across Mambular Baseline and Experiments 1-4 on UCI Abalone.

Usage:
    python compare_results.py
    python compare_results.py --save-md results/comparison_summary.md
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    from scipy.stats import ttest_rel
except ImportError:  # pragma: no cover
    ttest_rel = None


@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    label: str
    script: str
    json_name: str


EXPERIMENTS: List[ExperimentSpec] = [
    ExperimentSpec(
        key="baseline",
        label="Baseline Mambular (PLE + Avg Pool)",
        script="train_abalone.py",
        json_name="baseline_abalone.json",
    ),
    ExperimentSpec(
        key="exp1",
        label="Exp 1 - Embedding: Learnable PLR / Hybrid",
        script="train_abalone_plr.py",
        json_name="exp1_plr_abalone.json",
    ),
    ExperimentSpec(
        key="exp2",
        label="Exp 2 - Pooling: Residual Gated Attention (RGAP)",
        script="train_abalone_rgap.py",
        json_name="exp2_rgap_abalone.json",
    ),
    ExperimentSpec(
        key="exp3",
        label="Exp 3 - Mamba Block: Shared Bi-SSM + Kernel K=J",
        script="train_abalone_bissm.py",
        json_name="exp3_bissm_abalone.json",
    ),
    ExperimentSpec(
        key="exp4",
        label="Exp 4 - Interaction: Parallel CrossNet (DCN-v2)",
        script="train_abalone_crossnet.py",
        json_name="exp4_crossnet_abalone.json",
    ),
]


def _extract_fold_mses(payload: dict) -> Dict[int, float]:
    folds = payload.get("folds") or []
    return {
        int(f["fold"]): float(f["test_mse"])
        for f in folds
        if "fold" in f and "test_mse" in f
    }


def _paired_pvalue(
    base_folds: Dict[int, float], exp_folds: Dict[int, float]
) -> Optional[float]:
    common = sorted(set(base_folds) & set(exp_folds))
    if len(common) < 2 or ttest_rel is None:
        return None
    a = np.array([base_folds[k] for k in common], dtype=np.float64)
    b = np.array([exp_folds[k] for k in common], dtype=np.float64)
    if np.allclose(a, b):
        return 1.0
    _, pval = ttest_rel(a, b)
    return None if np.isnan(pval) else float(pval)


def _format_params(val: Optional[int]) -> str:
    if val is None:
        return "-"
    return f"{int(val):,}"


def _format_epoch_sec(payload: dict) -> str:
    sec = payload.get("avg_epoch_sec")
    if sec is None and payload.get("folds"):
        vals = [f["avg_epoch_sec"] for f in payload["folds"] if "avg_epoch_sec" in f]
        sec = float(np.mean(vals)) if vals else None
    return f"{sec:.2f}s" if sec is not None else "-"


def build_rows(results_dir: Path, repo_root: Path) -> List[Dict[str, str]]:
    baseline_path = results_dir / "baseline_abalone.json"
    base_payload = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path.exists()
        else None
    )
    base_mean = float(base_payload["mean_test_mse"]) if base_payload else None
    base_folds = _extract_fold_mses(base_payload) if base_payload else {}

    rows: List[Dict[str, str]] = [
        {
            "eksperimen": "Target Paper (Thielmann et al., Table 5 p. 12)",
            "status": "Referensi",
            "mse": "0.4520 +/- 0.0430",
            "delta": "-",
            "p_value": "-",
            "params": "~331,000",
            "waktu": "-",
            "skrip": "-",
        }
    ]

    for spec in EXPERIMENTS:
        json_path = results_dir / spec.json_name
        script_exists = (repo_root / spec.script).exists()

        if json_path.exists():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            mean_mse = float(payload["mean_test_mse"])
            std_mse = float(payload["std_test_mse"])
            mse_str = f"{mean_mse:.4f} +/- {std_mse:.4f}"

            if spec.key == "baseline":
                delta_str = "0.0000"
                pval_str = "-"
            elif base_mean is not None:
                delta = mean_mse - base_mean
                delta_str = f"{delta:+.4f}"
                pval = _paired_pvalue(base_folds, _extract_fold_mses(payload))
                pval_str = f"{pval:.4f}" if pval is not None else "-"
            else:
                delta_str = "-"
                pval_str = "-"

            rows.append(
                {
                    "eksperimen": spec.label,
                    "status": "Selesai",
                    "mse": mse_str,
                    "delta": delta_str,
                    "p_value": pval_str,
                    "params": _format_params(payload.get("mean_trainable_params")),
                    "waktu": _format_epoch_sec(payload),
                    "skrip": spec.script if script_exists else "-",
                }
            )
        else:
            status = (
                "Kode siap (belum dijalankan)"
                if script_exists
                else "Menunggu PR anggota"
            )
            rows.append(
                {
                    "eksperimen": spec.label,
                    "status": status,
                    "mse": "-",
                    "delta": "-",
                    "p_value": "-",
                    "params": "-",
                    "waktu": "-",
                    "skrip": spec.script,
                }
            )

    return rows


def render_console_table(rows: List[Dict[str, str]]) -> str:
    headers = [
        ("eksperimen", "Eksperimen"),
        ("status", "Status"),
        ("mse", "Test MSE (5-Fold)"),
        ("delta", "Delta MSE"),
        ("p_value", "p-value"),
        ("params", "Params"),
        ("waktu", "Waktu/Epoch"),
        ("skrip", "Skrip"),
    ]
    widths = {
        key: max(len(title), *(len(r[key]) for r in rows))
        for key, title in headers
    }
    sep = "-+-".join("-" * widths[k] for k, _ in headers)
    head_line = " | ".join(title.ljust(widths[k]) for k, title in headers)
    lines = [head_line, sep]
    for r in rows:
        lines.append(" | ".join(r[k].ljust(widths[k]) for k, _ in headers))
    return "\n".join(lines)


def render_markdown_table(rows: List[Dict[str, str]]) -> str:
    lines = [
        "| Eksperimen | Status | Test MSE (5-Fold) | Delta MSE | p-value | Params | Waktu/Epoch | Skrip |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['eksperimen']} | {r['status']} | {r['mse']} | {r['delta']} | "
            f"{r['p_value']} | {r['params']} | {r['waktu']} | `{r['skrip']}` |"
        )
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize and compare Mambular Baseline and Experiments 1-4."
    )
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--save-md", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    results_dir = Path(args.results_dir)
    rows = build_rows(results_dir=results_dir, repo_root=repo_root)

    print("=" * 80)
    print("PERBANDINGAN HASIL MAMBULAR BASELINE & EKSPERIMEN 1-4 (UCI ABALONE)")
    print("Catatan: Delta MSE negatif (< 0) berarti MSE lebih rendah (lebih baik) dari baseline.")
    print("=" * 80)
    print(render_console_table(rows))
    print("=" * 80)

    if args.save_md:
        md_path = Path(args.save_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_table(rows) + "\n", encoding="utf-8")
        print(f"Saved markdown summary to {md_path}")


if __name__ == "__main__":
    main()

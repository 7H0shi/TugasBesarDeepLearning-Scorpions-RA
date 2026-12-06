"""
Unified runner for Mambular Baseline and Experiments 1-4 on UCI Abalone.

Examples:
    python -u run_all_experiments.py --exp all
    python -u run_all_experiments.py --exp exp2
    python -u run_all_experiments.py --exp all --quick
"""

import argparse
from pathlib import Path
import subprocess
import sys

from compare_results import EXPERIMENTS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Mambular Baseline and available Experiments 1-4 sequentially."
    )
    parser.add_argument(
        "--exp",
        nargs="+",
        default=["all"],
        choices=["all", "baseline", "exp1", "exp2", "exp3", "exp4"],
        help="Experiments to run (default: all available).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke check (2 epochs, minimal folds, isolated output directory).",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to 'results', or '_smoke_results' when --quick).",
    )
    return parser.parse_args()


def _build_command(spec, args, out_dir: Path) -> list[str]:
    epochs = 2 if args.quick else args.epochs
    cmd = [
        sys.executable,
        "-u",
        spec.script,
        "--seed",
        str(args.seed),
        "--epochs",
        str(epochs),
        "--device",
        args.device,
    ]
    if spec.key == "baseline":
        if args.quick:
            cmd.extend(["--n-splits", "2"])
        cmd.extend(["--output", str(out_dir / spec.json_name)])
    else:
        cmd.extend(["--output-dir", str(out_dir)])
        if spec.key == "exp2":
            cmd.extend(["--baseline-json", str(out_dir / "baseline_abalone.json")])
        if args.quick:
            cmd.extend(["--n-splits", "2", "--folds", "1"])
            if spec.key == "exp2":
                cmd.extend(["--perm-repeats", "1"])
    return cmd


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    out_dir = Path(
        args.output_dir
        if args.output_dir is not None
        else ("_smoke_results" if args.quick else "results")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = (
        [e.key for e in EXPERIMENTS]
        if "all" in args.exp
        else args.exp
    )
    specs_by_key = {e.key: e for e in EXPERIMENTS}

    ran_any = False
    for key in selected:
        spec = specs_by_key[key]
        script_path = repo_root / spec.script
        if not script_path.exists():
            print(f"[SKIP] {spec.label}: skrip '{spec.script}' belum ada (menunggu PR anggota).")
            continue

        cmd = _build_command(spec, args, out_dir)
        print("\n" + "=" * 72)
        print(f"[RUN] {spec.label}")
        print(f"CMD : {' '.join(cmd)}")
        print("=" * 72, flush=True)

        proc = subprocess.run(cmd, cwd=repo_root)
        if proc.returncode != 0:
            raise SystemExit(
                f"Eksperimen '{spec.key}' gagal dengan exit code {proc.returncode}."
            )
        ran_any = True

    if not ran_any:
        print("Tidak ada skrip eksperimen yang ditemukan untuk dijalankan.")
        return

    print()
    subprocess.run(
        [sys.executable, "-u", "compare_results.py", "--results-dir", str(out_dir)],
        cwd=repo_root,
        check=True,
    )


if __name__ == "__main__":
    main()

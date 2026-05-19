"""
Export per-model x per-benchmark accuracy from the current prediction TSVs into
`<scores-dir>/<task>_scores_seeds.csv`, and write a bar chart per benchmark to
`<plots-dir>/<task>_scores.png`.

For each model and each benchmark in {aime, gpqa, hmmt, supergpqa, mmlupro}:
  - Find the directory containing that benchmark's TSVs (`<benchmark>_*`).
  - For each of the 5 standard seeds, read the corresponding TSV and compute accuracy = mean(Result) * 100.
  - Aggregate into a row: name,seed_42,seed_123,..., mean_accuracy,std_error,num_seeds.

Example usage:
    python scripts/export_scores.py \\
        --outputs-dir runs/predictions \\
        --scores-dir runs/scores \\
        --plots-dir runs/scores/plots
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_BENCHES = ["aime", "gpqa", "hmmt", "supergpqa", "mmlupro"]
SEEDS = [42, 123, 456, 789, 1024]


BENCH_COLORS = {
    "aime": "#1f77b4",
    "gpqa": "#2ca02c",
    "hmmt": "#d62728",
    "supergpqa": "#9467bd",
    "mmlupro": "#ff7f0e",
}

BENCH_DIR_PREFIXES = {
    "aime": ("aime_",),
    "gpqa": ("gpqa_",),
    "hmmt": ("hmmt_",),
    "supergpqa": ("supergpqa_",),
    "mmlupro": ("mmlupro_",),
}

DIR_NAME_RE = re.compile(
    r"^(?:aime|gpqa|hmmt|supergpqa|mmlupro)_(.+?)_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})_(\d+)$"
)


def parse_dir_name(name: str) -> Optional[Tuple[str, str, int]]:
    m = DIR_NAME_RE.match(name)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def find_dirs_for_bench(bench: str, outputs_dir: Path) -> Dict[str, Path]:
    prefixes = BENCH_DIR_PREFIXES[bench]
    candidates: Dict[str, List[Tuple[int, str, Path]]] = defaultdict(list)
    for d in sorted(outputs_dir.iterdir()):
        if not d.is_dir():
            continue
        if not any(d.name.startswith(p) for p in prefixes):
            continue
        parsed = parse_dir_name(d.name)
        if parsed is None:
            continue
        model_slug, timestamp, _ = parsed
        # Count seed TSVs for this benchmark in this dir.
        n_seeds = sum(1 for s in SEEDS if (d / f"{bench}_predictions_seed-{s}.tsv").exists())
        if n_seeds == 0:
            continue
        candidates[model_slug].append((n_seeds, timestamp, d))

    chosen: Dict[str, Path] = {}
    for model_slug, options in candidates.items():
        # Sort: most seeds first, then most-recent timestamp.
        options.sort(key=lambda x: (-x[0], -int(x[1].replace("-", ""))))
        chosen[model_slug] = options[0][2]
    return chosen


def read_tsv(tsv_path: Path) -> pd.DataFrame:
    return pd.read_csv(tsv_path, sep="\t", escapechar="\\")


def compute_accuracy(tsv_path: Path) -> Optional[float]:
    try:
        df = read_tsv(tsv_path)
    except Exception as e:
        print(f"  WARN: failed to read {tsv_path}: {e}", file=sys.stderr)
        return None
    if "Result" not in df.columns or len(df) == 0:
        return None
    return float(df["Result"].mean()) * 100.0


def export_bench(bench: str, outputs_dir: Path, scores_dir: Path) -> Tuple[int, List[Dict]]:
    dirs = find_dirs_for_bench(bench, outputs_dir)
    rows: List[Dict] = []
    for model_slug, d in dirs.items():
        accs: List[Optional[float]] = []
        for seed in SEEDS:
            tsv = d / f"{bench}_predictions_seed-{seed}.tsv"
            if tsv.exists():
                accs.append(compute_accuracy(tsv))
            else:
                accs.append(None)
        present = [a for a in accs if a is not None]
        if not present:
            continue
        arr = np.array(present)
        mean_acc = float(arr.mean())
        if len(present) >= 2:
            sem = float(arr.std(ddof=1) / np.sqrt(len(present)))
        else:
            sem = 0.0
        rows.append({
            "name": model_slug,
            "seed_42": accs[0],
            "seed_123": accs[1],
            "seed_456": accs[2],
            "seed_789": accs[3],
            "seed_1024": accs[4],
            "mean_accuracy": mean_acc,
            "std_error": sem,
            "num_seeds": len(present),
        })

    rows.sort(key=lambda r: r["name"].lower())
    out_path = scores_dir / f"{bench}_scores_seeds.csv"
    scores_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "seed_42", "seed_123", "seed_456", "seed_789", "seed_1024", "mean_accuracy", "std_error", "num_seeds"])
        for r in rows:
            writer.writerow([
                r["name"],
                _fmt(r["seed_42"]),
                _fmt(r["seed_123"]),
                _fmt(r["seed_456"]),
                _fmt(r["seed_789"]),
                _fmt(r["seed_1024"]),
                _fmt(r["mean_accuracy"]),
                _fmt(r["std_error"]),
                r["num_seeds"],
            ])
    print(f"  wrote {out_path}  ({len(rows)} models)")
    return len(rows), rows


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return ""
    return f"{v:.2f}"


def plot_bench(bench: str, rows: List[Dict], plots_dir: Path) -> None:
    if not rows:
        return
    sorted_rows = sorted(rows, key=lambda r: r["mean_accuracy"])
    names = [r["name"] for r in sorted_rows]
    means = [r["mean_accuracy"] for r in sorted_rows]
    sems = [r["std_error"] for r in sorted_rows]

    color = BENCH_COLORS.get(bench, "#444444")
    n = len(names)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * n)))
    y_pos = np.arange(n)
    ax.barh(y_pos, means, xerr=sems, color=color, edgecolor="black", linewidth=0.4, error_kw={"linewidth": 0.8, "capsize": 2})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Mean accuracy (%) across 5 seeds")
    ax.set_xlim(0, max(100, max(means) + max(sems) + 2))
    ax.set_title(f"{bench.upper()} — {n} models", fontsize=11)
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    x_max = ax.get_xlim()[1]
    for i, (m, s) in enumerate(zip(means, sems)):
        ax.text(m + s + 0.5, i, f"{m:.1f}", va="center", fontsize=7)
    fig.tight_layout()
    out_path = plots_dir / f"{bench}_scores.png"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Directory containing per-run prediction folders.")
    parser.add_argument("--scores-dir", type=Path, default=Path("scores"), help="Directory to write `<bench>_scores_seeds.csv` files into.")
    parser.add_argument("--plots-dir", type=Path, default=None, help="Directory to write per-benchmark bar charts (default: <scores-dir>/plot_scores).")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    outputs_dir = args.outputs_dir
    scores_dir = args.scores_dir
    plots_dir = args.plots_dir if args.plots_dir is not None else scores_dir / "plot_scores"

    total = 0
    for bench in TARGET_BENCHES:
        print(f"\n=== {bench} ===")
        n, rows = export_bench(bench, outputs_dir, scores_dir)
        total += n
        plot_bench(bench, rows, plots_dir)
    print(f"\nDone. Wrote {len(TARGET_BENCHES)} CSVs with {total} total rows, plus plots in {plots_dir}.")


if __name__ == "__main__":
    main()

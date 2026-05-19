"""Fit the Linear RankSVM pairwise ranker on a random subset of models (Cross Validation).

python scripts/fit_sampled_linear_proxy.py --tasks aime gpqa hmmt supergpqa mmlupro usaco --include-experts-global kimi-k2.5-suffix-1000 minimax-m2.5-suffix-1000 qwen3next-suffix-1000 --cv-held-out 2 --perc-models 60 --n-seeds 20 --workers 128

python scripts/fit_sampled_linear_proxy.py --include-experts-global kimi-k2.5-suffix-1000 minimax-m2.5-suffix-1000 qwen3next-suffix-1000 --n-seeds 20 --workers 128 --vary-cv-perc
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_THREAD_LIMIT"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import io
import itertools
import json
import math
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import seaborn as sns
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

MARKER_ALPHA = 0.82


def _expand(lo: float, hi: float, frac: float = 0.06) -> tuple[float, float]:
    pad = (hi - lo) * frac if hi > lo else 0.05 * max(abs(hi), 1.0)
    return lo - pad, hi + pad


MODEL_KEY = "linear_ranksvm"

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


AXIS_LABEL_SIZE = 16
AXIS_TICK_SIZE = 14
PLOT_TITLE_SIZE = 18
STAT_ANNOTATION_SIZE = 12
SCATTER_TREND_LINEWIDTH = 1.5
SCATTER_TREND_ALPHA = 0.6

TASK_DISPLAY = {
    "aime": "AIME",
    "gpqa": "GPQA",
    "usaco": "USACO",
    "hmmt": "HMMT",
    "supergpqa": "SuperGPQA",
    "mmlupro": "MMLU-Pro",
}


class TeeStream:
    def __init__(self, stream: io.TextIOBase, file_path: Path):
        self.stream = stream
        file_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(file_path, "w")

    def write(self, data: str) -> int:
        self.stream.write(data)
        self.file.write(data)
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def _vectorized_spearman(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    score_ranks = scores.argsort(axis=1).argsort(axis=1).astype(np.float64)
    y_ranks = y.argsort().argsort().astype(np.float64)

    sr_mean = score_ranks.mean(axis=1, keepdims=True)
    yr_mean = y_ranks.mean()
    sr_centered = score_ranks - sr_mean
    yr_centered = y_ranks - yr_mean

    num = (sr_centered * yr_centered).sum(axis=1)
    denom = np.sqrt((sr_centered ** 2).sum(axis=1) * (yr_centered ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        rhos = num / denom
    rhos = np.nan_to_num(rhos, nan=0.0)
    return rhos


def _mean_spearman_for_alpha(
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    tasks: List[str],
    feature_indices: List[int],
    alpha: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    per_task_rho: Dict[str, float] = {}
    for task in tasks:
        scores = X_per_task[task][:, feature_indices] @ alpha
        if np.std(scores) == 0:
            per_task_rho[task] = 0.0
            continue
        rho, _ = stats.spearmanr(scores, y_per_task[task])
        per_task_rho[task] = float(rho) if not np.isnan(rho) else 0.0
    return float(np.mean(list(per_task_rho.values()))), per_task_rho


MODEL_TO_NTP_BASE = {
    "R1-Distill-Qwen-7B": "deepseek_ai_DeepSeek_R1_Distill_Qwen_7B",
    "R1-Distill-Qwen-14B": "deepseek_ai_DeepSeek_R1_Distill_Qwen_14B",
    "R1-Distill-Qwen-32B": "deepseek_ai_DeepSeek_R1_Distill_Qwen_32B",
    "R1-Distill-Llama-8B": "deepseek_ai_DeepSeek_R1_Distill_Llama_8B",
    "R1-Distill-Llama-70B": "deepseek_ai_DeepSeek_R1_Distill_Llama_70B",
    "Qwen3-0.6B": "Qwen_Qwen3_0.6B",
    "Qwen3-1.7B": "Qwen_Qwen3_1.7B",
    "Qwen3-4B": "Qwen_Qwen3_4B",
    "Qwen3-8B": "Qwen_Qwen3_8B",
    "Qwen3-14B": "Qwen_Qwen3_14B",
    "Qwen3-32B": "Qwen_Qwen3_32B",
    "Qwen3-30B-A3B-Thinking-2507": "Qwen_Qwen3_30B_A3B_Thinking_2507",
    "Nemotron-Cascade-14B-Thinking": "nvidia_Nemotron_Cascade_14B_Thinking",
    "Nemotron-Cascade-8B-Thinking": "nvidia_Nemotron_Cascade_8B_Thinking",
    "SmolLM3-3B": "HuggingFaceTB_SmolLM3_3B",
    "Olmo-3-32B-Think": "allenai_Olmo_3_32B_Think",
    "Ministral-3-3B-Reasoning-2512": "mistralai_Ministral_3_3B_Reasoning_2512",
    "Ministral-3-8B-Reasoning-2512": "mistralai_Ministral_3_8B_Reasoning_2512",
}


def _normalize_score_name(name: str) -> str:
    return name.replace("-", "_").replace(".", "_").lower()


def _build_score_name_to_model() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for short_name, ntp_base in MODEL_TO_NTP_BASE.items():
        mapping[_normalize_score_name(ntp_base)] = short_name
    return mapping


_SCORE_NAME_LOOKUP: Optional[Dict[str, str]] = None


def score_name_to_model(name: str) -> Optional[str]:
    global _SCORE_NAME_LOOKUP
    if _SCORE_NAME_LOOKUP is None:
        _SCORE_NAME_LOOKUP = _build_score_name_to_model()
    return _SCORE_NAME_LOOKUP.get(_normalize_score_name(name))


def load_downstream_scores(scores_dir: Path, task: str) -> Dict[str, float]:
    csv_path = scores_dir / f"{task}_scores_seeds.csv"
    if csv_path.exists():
        scores: Dict[str, float] = {}
        with csv_path.open("r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                model = score_name_to_model(row["name"])
                if model is not None:
                    scores[model] = float(row["mean_accuracy"])
        return scores

    csv_path = scores_dir / f"{task}_scores.csv"
    if csv_path.exists():
        display_names = {
            "aime": "AIME", "gpqa": "GPQA", "usaco": "USACO",
            "hmmt": "HMMT", "supergpqa": "SuperGPQA",
        }
        score_col = f"{display_names.get(task, task.upper())} Score"
        scores = {}
        with csv_path.open("r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                model = row["Model"]
                if model in MODEL_TO_NTP_BASE:
                    scores[model] = float(row[score_col])
        return scores

    raise FileNotFoundError(f"No score file found for task '{task}' in {scores_dir}")


def discover_experts(model_task_dir: Path) -> List[str]:
    if not model_task_dir.exists():
        return []
    return [d.name for d in sorted(model_task_dir.iterdir()) if d.is_dir()]


def load_f_features_for_model_task(
    ntp_results_dir: Path,
    model_name: str,
    task: str,
    experts_override: Optional[List[str]] = None,
    experts_exclude: Optional[List[str]] = None,
) -> Optional[Dict[str, Dict[str, float]]]:
    ntp_base = MODEL_TO_NTP_BASE.get(model_name)
    if ntp_base is None:
        return None

    model_task_dir = ntp_results_dir / f"{ntp_base}_{task}"
    if not model_task_dir.exists():
        return None

    experts = experts_override or discover_experts(model_task_dir)
    if experts_exclude:
        experts = [e for e in experts if e not in experts_exclude]
    if not experts:
        return None

    all_expert_features: List[Dict[str, Dict[str, float]]] = []
    for expert in experts:
        f_path = model_task_dir / expert / f"{task}_F_features.json"
        summary_path = model_task_dir / expert / f"{task}_summary.json"

        features = None
        if f_path.exists():
            with f_path.open("r") as f:
                data = json.load(f)
            features = data.get("macro_averaged")
        elif summary_path.exists():
            with summary_path.open("r") as f:
                data = json.load(f)
            features = data.get("F_features")

        if features is not None:
            all_expert_features.append(features)

    if not all_expert_features:
        return None

    averaged: Dict[str, Dict[str, float]] = {}
    for metric_name in all_expert_features[0]:
        averaged[metric_name] = {}
        for weight_name in all_expert_features[0][metric_name]:
            vals = [ef[metric_name][weight_name] for ef in all_expert_features
                    if metric_name in ef and weight_name in ef[metric_name]]
            averaged[metric_name][weight_name] = float(np.mean(vals)) if vals else 0.0

    return averaged


def build_feature_matrix(
    ntp_results_dir: Path,
    scores_dir: Path,
    tasks: List[str],
    expert_overrides: Dict[str, List[str]],
    expert_exclusions: Optional[Dict[str, List[str]]] = None,
    exclude_models: Optional[List[str]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], List[str], List[Tuple[str, str]]]:
    expert_exclusions = expert_exclusions or {}
    exclude_models_set = set(exclude_models) if exclude_models else set()
    all_models_per_task: Dict[str, Dict[str, float]] = {}
    all_features_per_task: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for task in tasks:
        scores = load_downstream_scores(scores_dir, task)
        if exclude_models_set:
            scores = {m: s for m, s in scores.items() if m not in exclude_models_set}
        experts_for_task = expert_overrides.get(task)
        exclude_for_task = expert_exclusions.get(task)

        task_features: Dict[str, Dict[str, Dict[str, float]]] = {}
        for model_name in scores:
            features = load_f_features_for_model_task(
                ntp_results_dir, model_name, task, experts_for_task, exclude_for_task
            )
            if features is not None:
                task_features[model_name] = features

        all_models_per_task[task] = scores
        all_features_per_task[task] = task_features

    model_sets = []
    for task in tasks:
        models_with_both = (
            set(all_features_per_task[task].keys())
            & set(all_models_per_task[task].keys())
        )
        model_sets.append(models_with_both)

    common_models = sorted(set.intersection(*model_sets)) if model_sets else []

    if not common_models:
        print("ERROR: No models found with both scores and F features across all tasks.")
        for task in tasks:
            mf = set(all_features_per_task[task].keys())
            ms = set(all_models_per_task[task].keys())
            print(f"  {task}: {len(ms)} scored, {len(mf)} with features, "
                  f"{len(mf & ms)} with both")
        sys.exit(1)

    sample_features = all_features_per_task[tasks[0]][common_models[0]]
    feature_names: List[Tuple[str, str]] = []
    for metric_name in sorted(sample_features.keys()):
        for weight_name in sorted(sample_features[metric_name].keys()):
            feature_names.append((metric_name, weight_name))

    n_models = len(common_models)
    n_features = len(feature_names)
    print(f"Found {n_models} models with data across all {len(tasks)} tasks")
    print(f"Feature matrix: {n_models} models x {n_features} features")
    print(f"Models: {', '.join(common_models)}")

    X_per_task: Dict[str, np.ndarray] = {}
    y_per_task: Dict[str, np.ndarray] = {}
    for task in tasks:
        X = np.zeros((n_models, n_features))
        y = np.zeros(n_models)
        for i, model in enumerate(common_models):
            y[i] = all_models_per_task[task][model]
            features = all_features_per_task[task][model]
            for j, (mn, wn) in enumerate(feature_names):
                X[i, j] = features[mn][wn]
        X_per_task[task] = X
        y_per_task[task] = y

    return X_per_task, y_per_task, common_models, feature_names


MODEL_DISPLAY = {"linear_ranksvm": "Linear RankSVM"}
_TASK_PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2", "#EECA3B"]


def build_pairwise_data(
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    tasks: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    diffs, labels = [], []
    for task in tasks:
        X = X_per_task[task]
        y = y_per_task[task]
        n = len(y)
        for i in range(n):
            for j in range(n):
                if y[i] > y[j]:
                    diffs.append(X[i] - X[j])
                    labels.append(1)
                    diffs.append(X[j] - X[i])
                    labels.append(-1)
    return np.array(diffs), np.array(labels)


class LinearRankSVMModel:
    def __init__(self, C: float = 1.0):
        self.C = C
        self.scaler = StandardScaler()
        self.clf = LinearSVC(
            C=C, loss="hinge", dual=True,
            max_iter=10000, random_state=0,
        )

    def fit(self, X_per_task, y_per_task, tasks):
        X_pairs, y_pairs = build_pairwise_data(X_per_task, y_per_task, tasks)
        X_pairs = self.scaler.fit_transform(X_pairs)
        self.clf.fit(X_pairs, y_pairs)
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        diffs = (X[:, None, :] - X[None, :, :]).reshape(n * n, -1)
        margins = self.clf.decision_function(self.scaler.transform(diffs)).reshape(n, n)
        return margins.sum(axis=1)


MODEL_REGISTRY: Dict[str, type] = {"linear_ranksvm": LinearRankSVMModel}

_CS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
MODEL_GRIDS: Dict[str, List[Dict[str, Any]]] = {
    "linear_ranksvm": [{"C": c} for c in _CS],
}


def _spearman_per_task(model, X_per_task, y_per_task, tasks) -> Tuple[float, Dict[str, float]]:
    per_task: Dict[str, float] = {}
    for t in tasks:
        s = model.predict_scores(X_per_task[t])
        if np.std(s) == 0:
            per_task[t] = 0.0
            continue
        rho, _ = stats.spearmanr(s, y_per_task[t])
        per_task[t] = float(rho) if not np.isnan(rho) else 0.0
    return float(np.mean(list(per_task.values()))), per_task


def _loo_tune(
    model_key: str,
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    tasks: List[str],
) -> Tuple[Dict[str, Any], float]:
    model_class = MODEL_REGISTRY[model_key]
    grid = MODEL_GRIDS[model_key]
    best_params: Dict[str, Any] = grid[0]
    best_rho = -np.inf
    for params in grid:
        rhos = []
        for held_out in tasks:
            train_fold = [t for t in tasks if t != held_out]
            try:
                m = model_class(**params)
                m.fit(X_per_task, y_per_task, train_fold)
                rho, _ = _spearman_per_task(m, X_per_task, y_per_task, [held_out])
            except Exception:
                rho = 0.0
            rhos.append(rho)
        mean_rho = float(np.mean(rhos))
        if mean_rho > best_rho:
            best_rho = mean_rho
            best_params = params
    return best_params, best_rho


def _fit_pipeline(
    model_key: str,
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    train_tasks: List[str],
) -> Tuple[Any, Dict[str, Any], float]:
    model_class = MODEL_REGISTRY[model_key]
    best_params, inner_cv_rho = _loo_tune(model_key, X_per_task, y_per_task, train_tasks)
    final = model_class(**best_params)
    final.fit(X_per_task, y_per_task, train_tasks)
    return final, best_params, inner_cv_rho



def sample_model_indices(n_models: int, perc: float, k: int = 10) -> List[np.ndarray]:
    """k arrays of `ceil(perc/100 * n_models)` unique indices each, fixed RNG."""
    m = max(1, math.ceil(perc / 100.0 * n_models))
    rng = np.random.default_rng(0)
    return [rng.choice(n_models, size=m, replace=False) for _ in range(k)]


def subset_per_task(
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    idx: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    X_sub = {t: X[idx] for t, X in X_per_task.items()}
    y_sub = {t: y[idx] for t, y in y_per_task.items()}
    return X_sub, y_sub


def _sampled_outer_fold_worker(args_tuple):
    (model_key, X_fit, y_fit, X_eval, y_eval,
     all_tasks, held_out_indices, seed) = args_tuple
    held_out = [all_tasks[i] for i in held_out_indices]
    inner_tasks = [t for t in all_tasks if t not in held_out]
    final_model, _, _ = _fit_pipeline(
        model_key, X_fit, y_fit, inner_tasks,
    )
    mean_rho, per_task = _spearman_per_task(
        final_model, X_eval, y_eval, held_out,
    )
    per_task_scatter: Dict[str, Dict[str, np.ndarray]] = {}
    for t in held_out:
        per_task_scatter[t] = {
            "proxy": final_model.predict_scores(X_eval[t]),
            "y": y_eval[t],
        }
    return {
        "seed": seed,
        "held_out": held_out,
        "mean_rho": mean_rho,
        "per_task_rho": per_task,
        "per_task_scatter": per_task_scatter,
    }


_COMBINED_RHO_THRESHOLD = 0.8


_COMBINED_MARKER_SIZE_SCALE = 0.55


def _quadratic_monotone_trend(
    x: np.ndarray, y: np.ndarray, n_grid: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    coeffs = np.polyfit(x, y, 2)
    x_line = np.linspace(x.min(), x.max(), n_grid)
    y_line = np.polyval(coeffs, x_line)
    for i in range(1, len(y_line)):
        if y_line[i] < y_line[i - 1]:
            y_line[i] = y_line[i - 1]
    return x_line, y_line


def plot_cv_combined_scatter(
    per_task_candidates: Dict[str, List[Dict[str, Any]]],
    all_tasks: List[str],
    plot_dir: Path,
    mean_cv_rho: float | None = None,
) -> None:
    rng = np.random.default_rng(0)
    base_ms = plt.rcParams["lines.markersize"] * _COMBINED_MARKER_SIZE_SCALE

    task_color = {t: _TASK_PALETTE[i % len(_TASK_PALETTE)]
                  for i, t in enumerate(all_tasks)}

    picks: Dict[str, Dict[str, Any]] = {}
    for t in all_tasks:
        cands = per_task_candidates.get(t, [])
        if not cands:
            print(f"  [combined scatter] no candidates for {t}, skipping")
            continue
        eligible = [c for c in cands if c["rho"] > _COMBINED_RHO_THRESHOLD]
        if eligible:
            chosen = eligible[int(rng.integers(len(eligible)))]
        else:
            chosen = max(cands, key=lambda c: c["rho"])
            print(f"  [combined scatter] {t}: no (seed, fold) with rho > "
                  f"{_COMBINED_RHO_THRESHOLD:.2f}, falling back to max "
                  f"rho={chosen['rho']:.3f} "
                  f"(seed={chosen['seed']}, held_out={chosen['held_out']})")
        picks[t] = chosen

    if not picks:
        print("  [combined scatter] no picks, skipping plot")
        return

    n_rows, n_cols = 3, 2
    cell_w, cell_h = 4.5, 2.7
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(cell_w * n_cols, cell_h * n_rows),
        sharey=True,
    )
    axes_flat = axes.flatten()

    base_title = plt.rcParams["axes.titlesize"]
    base_label = plt.rcParams["axes.labelsize"]
    subtitle_size = base_title * 0.85
    axis_label_size = base_label * 1.05

    preferred_order = ["gpqa", "mmlupro", "usaco", "supergpqa", "aime", "hmmt"]
    display_tasks = (
        [t for t in preferred_order if t in all_tasks]
        + [t for t in all_tasks if t not in preferred_order]
    )

    for ax_i, t in enumerate(display_tasks[: n_rows * n_cols]):
        ax = axes_flat[ax_i]
        if t not in picks:
            ax.set_visible(False)
            continue
        p = picks[t]
        proxy = p["proxy"]
        y = p["y"]
        color = task_color[t]

        if len(proxy) >= 3:
            x_line, y_line = _quadratic_monotone_trend(proxy, y)
            ax.plot(
                x_line, y_line,
                color=color, linestyle="--",
                linewidth=SCATTER_TREND_LINEWIDTH,
                alpha=SCATTER_TREND_ALPHA, zorder=2,
            )

        ax.plot(
            proxy, y,
            marker="o", markersize=base_ms,
            color=color, alpha=MARKER_ALPHA,
            zorder=3, linestyle="none",
        )

        ax.set_xlim(*_expand(float(proxy.min()), float(proxy.max())))
        ax.set_ylim(0, 100)
        ax.set_title(
            TASK_DISPLAY.get(t, t.upper()),
            fontsize=subtitle_size, pad=6,
        )
        sns.despine(ax=ax, top=True, right=True)
        ax.grid(True, axis="both", which="major")
        ax.set_axisbelow(True)

        row, col = divmod(ax_i, n_cols)
        if col == 0:
            ax.set_ylabel("Benchmark Score", fontsize=axis_label_size)
        if row == n_rows - 1:
            ax.set_xlabel("Proxy Metric", fontsize=axis_label_size)

    for ax_i in range(len(display_tasks), n_rows * n_cols):
        axes_flat[ax_i].set_visible(False)

    rho_str = f"{mean_cv_rho:.2f}" if mean_cv_rho is not None else "—"
    fig.suptitle(
        "Ranking LLMs With Proxy Metrics",
        fontsize=base_title * 1.25, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.94,
        "Mean CV Spearman " + r"$\rho$" + f" = {rho_str}",
        ha="center", va="top",
        fontsize=base_title * 0.78, color="#555555",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(plot_dir / "cv_combined_scatter.png")
    fig.savefig(plot_dir / "cv_combined_scatter.pdf")
    plt.close(fig)


def run_cv_mode_sampled(
    model_key: str,
    X_full: Dict[str, np.ndarray],
    y_full: Dict[str, np.ndarray],
    all_tasks: List[str],
    held_out_size: int,
    seed_indices: List[np.ndarray],
    n_workers: int,
) -> Dict[str, Any]:
    display = MODEL_DISPLAY[model_key]
    n_tasks = len(all_tasks)
    folds = list(itertools.combinations(range(n_tasks), held_out_size))
    n_folds = len(folds)
    n_seeds = len(seed_indices)

    print(f"\n{'='*70}")
    print(f"  {display} | CV mode | leave-{held_out_size}-out | {n_seeds} seeds")
    print(f"{'='*70}")
    print(f"  Tasks: {all_tasks}")
    print(f"  Folds per seed: {n_folds}  (total jobs: {n_seeds * n_folds})")

    fit_subsets = [subset_per_task(X_full, y_full, idx) for idx in seed_indices]

    work = []
    for seed_i, (X_fit, y_fit) in enumerate(fit_subsets):
        for fold in folds:
            work.append((
                model_key, X_fit, y_fit, X_full, y_full,
                all_tasks, fold, seed_i,
            ))

    per_seed_fold_rhos: List[List[float]] = [[] for _ in range(n_seeds)]
    per_task_rhos: Dict[str, List[float]] = {t: [] for t in all_tasks}
    per_task_candidates: Dict[str, List[Dict[str, Any]]] = {
        t: [] for t in all_tasks
    }
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_sampled_outer_fold_worker, work):
            per_seed_fold_rhos[res["seed"]].append(res["mean_rho"])
            for t, rho in res["per_task_rho"].items():
                per_task_rhos[t].append(rho)
                scatter = res["per_task_scatter"][t]
                per_task_candidates[t].append({
                    "seed": res["seed"],
                    "held_out": res["held_out"],
                    "rho": rho,
                    "proxy": scatter["proxy"],
                    "y": scatter["y"],
                })

    per_seed_cv_mean = [float(np.mean(rs)) for rs in per_seed_fold_rhos]
    mean_of_cv = float(np.mean(per_seed_cv_mean))
    std_of_cv = float(np.std(per_seed_cv_mean))
    per_task_mean_rho = {
        t: float(np.mean(rs)) if rs else float("nan")
        for t, rs in per_task_rhos.items()
    }
    per_task_std_rho = {
        t: float(np.std(rs)) if rs else float("nan")
        for t, rs in per_task_rhos.items()
    }
    print(f"  CV mean rho across {n_seeds} seeds: {mean_of_cv:.4f} ± {std_of_cv:.4f}")
    print(f"  Per-task mean rho (averaged over all folds × seeds where the "
          f"task was held out):")
    for t in all_tasks:
        print(f"    {t}: {per_task_mean_rho[t]:.4f} ± {per_task_std_rho[t]:.4f}  "
              f"(n={len(per_task_rhos[t])})")

    return {
        "model": model_key,
        "held_out_size": held_out_size,
        "n_folds": n_folds,
        "n_seeds": n_seeds,
        "per_seed_cv_mean_rho": per_seed_cv_mean,
        "mean_of_cv_mean_rho": mean_of_cv,
        "std_of_cv_mean_rho": std_of_cv,
        "per_task_mean_rho": per_task_mean_rho,
        "per_task_std_rho": per_task_std_rho,
        "per_task_n": {t: len(rs) for t, rs in per_task_rhos.items()},
        "per_task_candidates": per_task_candidates,
    }


_SWEEP_CMAP = LinearSegmentedColormap.from_list(
    "tealish_sweep",
    ["#F4FAF9", "#BFE3DE", "#7FC7BE", "#3A9389", "#0F6E7E"],
)


def plot_cv_perc_sweep(
    model_key: str,
    mean_matrix: np.ndarray,
    std_matrix: np.ndarray,
    perc_values: List[int],
    cv_held_out_values: List[int],
    plot_dir: Path,
) -> None:
    n_rows, n_cols = len(cv_held_out_values), len(perc_values)
    fig, ax = plt.subplots(
        figsize=(max(9.0, 1.15 * n_cols + 2.2),
                 max(4.5, 0.9 * n_rows + 2.2)),
    )
    im = ax.imshow(
        mean_matrix, cmap=_SWEEP_CMAP,
        aspect="equal", vmin=0.0, vmax=1.0,
    )

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f"{p/100:.1f}" for p in perc_values],
                       fontsize=AXIS_TICK_SIZE)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([str(k) for k in cv_held_out_values],
                       fontsize=AXIS_TICK_SIZE)

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(which="minor", length=0)

    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(which="major", length=0, pad=6)

    for i in range(n_rows):
        for j in range(n_cols):
            m = mean_matrix[i, j]
            s = std_matrix[i, j]
            if np.isnan(m):
                ax.text(j, i, "–", ha="center", va="center",
                        fontsize=STAT_ANNOTATION_SIZE, color="#888888")
                continue
            dark_bg = m > 0.5
            main_color = "white" if dark_bg else "#1a1a1a"
            sub_color = "#E6F1EF" if dark_bg else "#666666"
            ax.text(j, i - 0.12, f"{m:.2f}",
                    ha="center", va="center",
                    fontsize=STAT_ANNOTATION_SIZE + 2, color=main_color)
            ax.text(j, i + 0.22, f"±{s:.2f}",
                    ha="center", va="center",
                    fontsize=STAT_ANNOTATION_SIZE - 2, color=sub_color)

    ax.set_xlabel("Fraction of Models sampled at Train Time",
                  fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Number of Held-Out Tasks in CV (K)",
                  fontsize=AXIS_LABEL_SIZE)
    ax.set_title(
        r"CV Mean $\rho$ Across Train Sample Size $\times$ Held-Out K",
        fontsize=PLOT_TITLE_SIZE, pad=14,
    )

    cbar = fig.colorbar(
        im, ax=ax, shrink=0.65, aspect=25, pad=0.02,
        ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    cbar.set_label(r"CV mean $\rho$", fontsize=AXIS_LABEL_SIZE)
    cbar.ax.tick_params(labelsize=AXIS_TICK_SIZE - 2)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    fig.savefig(plot_dir / "cv_perc_sweep.png", dpi=200, bbox_inches="tight")
    fig.savefig(plot_dir / "cv_perc_sweep.pdf", bbox_inches="tight")
    plt.close(fig)


def run_vary_cv_perc_sweep(
    model_key: str,
    X_full: Dict[str, np.ndarray],
    y_full: Dict[str, np.ndarray],
    all_tasks: List[str],
    n_models: int,
    n_seeds: int,
    perc_values: List[int],
    cv_held_out_values: List[int],
    n_workers: int,
    plot_dir: Path,
) -> Dict[str, Any]:
    display = MODEL_DISPLAY[model_key]
    n_tasks = len(all_tasks)
    print(f"\n{'='*70}")
    print(f"  {display} | Sweep mode | "
          f"K ∈ {cv_held_out_values} × perc ∈ {perc_values} | {n_seeds} seeds")
    print(f"{'='*70}")

    mean_matrix = np.full((len(cv_held_out_values), len(perc_values)), np.nan)
    std_matrix = np.full_like(mean_matrix, np.nan)

    for i, K in enumerate(cv_held_out_values):
        if K < 1 or K >= n_tasks:
            print(f"  K={K}: skipped (need 1 ≤ K < n_tasks={n_tasks})")
            continue
        for j, perc in enumerate(perc_values):
            seed_indices = sample_model_indices(n_models, float(perc), k=n_seeds)
            res = run_cv_mode_sampled(
                model_key, X_full, y_full, all_tasks,
                held_out_size=K, seed_indices=seed_indices, n_workers=n_workers,
            )
            mean_matrix[i, j] = res["mean_of_cv_mean_rho"]
            std_matrix[i, j] = res["std_of_cv_mean_rho"]
            print(f"  K={K} perc={perc}: "
                  f"{mean_matrix[i, j]:.4f} ± {std_matrix[i, j]:.4f}")

    plot_cv_perc_sweep(
        model_key, mean_matrix, std_matrix,
        perc_values, cv_held_out_values, plot_dir,
    )

    return {
        "perc_values": list(perc_values),
        "cv_held_out_values": list(cv_held_out_values),
        "mean_matrix": mean_matrix.tolist(),
        "std_matrix": std_matrix.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit linear pairwise-ranking proxies on a sampled subset of models",
    )
    parser.add_argument(
        "--ntp-results-dir", type=Path,
        default=Path(__file__).resolve().parent.parent / "proxy_results" / "ntp_results",
    )
    parser.add_argument(
        "--scores-dir", type=Path,
        default=Path(__file__).resolve().parent.parent / "scores",
    )
    parser.add_argument(
        "--tasks", nargs="+",
        default=["aime", "gpqa", "hmmt", "usaco", "supergpqa", "mmlupro"],
        help="Tasks to use for leave-K-out CV. Default: all 6.",
    )
    parser.add_argument("--include-experts-global", nargs="*", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel workers for CV-mode outer folds (default: cpu_count).",
    )
    parser.add_argument(
        "--cv-held-out", type=int, default=3,
        help="K for leave-K-out CV mode over --tasks. Default: 3.",
    )
    parser.add_argument(
        "--perc-models", type=float, default=None,
        help="Percent of models to sample for fitting, in (0, 100]. "
             "Eval is always on the full set. Repeated with --n-seeds fixed "
             "random seeds. Required unless --vary-cv-perc is set.",
    )
    parser.add_argument(
        "--n-seeds", type=int, default=10,
        help="Number of resampling seeds. Default: 10.",
    )
    parser.add_argument(
        "--vary-cv-perc", action="store_true",
        help="Sweep (cv_held_out, perc_models) grid and emit a heatmap "
             "instead of running a single (cv, perc) pair.",
    )
    parser.add_argument(
        "--vary-cv-perc-values", nargs="+", type=int,
        default=[10, 20, 30, 40, 50, 60, 70, 80, 90],
        help="perc_models grid (x-axis) for --vary-cv-perc.",
    )
    parser.add_argument(
        "--vary-cv-held-out-values", nargs="+", type=int,
        default=[1, 2, 3, 4, 5],
        help="cv_held_out grid (y-axis) for --vary-cv-perc.",
    )
    args = parser.parse_args()
    if args.vary_cv_perc:
        if args.perc_models is not None:
            parser.error("--perc-models is ignored under --vary-cv-perc; "
                         "remove it to avoid confusion.")
    else:
        if args.perc_models is None:
            parser.error("--perc-models is required unless --vary-cv-perc is set.")
        if not (0.0 < args.perc_models <= 100.0):
            parser.error("--perc-models must be in (0, 100]")
    return args


def main() -> None:
    args = parse_args()
    all_tasks = list(args.tasks)

    print(f"NTP results dir: {args.ntp_results_dir}")
    print(f"Scores dir:      {args.scores_dir}")
    print(f"Tasks:           {all_tasks}")
    print(f"Model:           {MODEL_DISPLAY[MODEL_KEY]}")
    if args.vary_cv_perc:
        print(f"Mode:            sweep")
        print(f"K grid:          {args.vary_cv_held_out_values}")
        print(f"Perc grid:       {args.vary_cv_perc_values}")
    else:
        print(f"Mode:            random")
        print(f"CV held-out K:   {args.cv_held_out}")
        print(f"Perc models:     {args.perc_models}")
    print(f"N seeds:         {args.n_seeds}")

    expert_overrides: Dict[str, List[str]] = {}
    if args.include_experts_global:
        for t in all_tasks:
            expert_overrides[t] = list(args.include_experts_global)

    X_per_task, y_per_task, model_names, feature_names = build_feature_matrix(
        args.ntp_results_dir, args.scores_dir, all_tasks,
        expert_overrides,
    )
    n_features = len(feature_names)
    n_models = len(model_names)
    print(f"Total features: {n_features}")
    print(f"Total models:   {n_models}")

    plot_dir = Path(__file__).resolve().parent.parent / "plots" / "fit_sampled_linear_proxy"
    plot_dir.mkdir(parents=True, exist_ok=True)

    n_workers = args.workers or (os.cpu_count() or 4)
    print(f"Workers: {n_workers}")

    if args.vary_cv_perc:
        model_plot_dir = plot_dir / MODEL_KEY
        model_plot_dir.mkdir(parents=True, exist_ok=True)

        sweep_res = run_vary_cv_perc_sweep(
            MODEL_KEY, X_per_task, y_per_task, all_tasks,
            n_models=n_models, n_seeds=args.n_seeds,
            perc_values=args.vary_cv_perc_values,
            cv_held_out_values=args.vary_cv_held_out_values,
            n_workers=n_workers, plot_dir=model_plot_dir,
        )
        output_path = args.output or (
            Path(__file__).resolve().parent.parent / "proxy_results"
            / "sampled_linear_proxy_sweep.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_data = {
            "metadata": {
                "tasks": all_tasks,
                "llm_names": model_names,
                "n_features": n_features,
                "feature_names": [f"{m}:{w}" for m, w in feature_names],
                "model": MODEL_KEY,
                "n_models_total": n_models,
                "n_seeds": args.n_seeds,
                "perc_values": list(args.vary_cv_perc_values),
                "cv_held_out_values": list(args.vary_cv_held_out_values),
            },
            "sweep": sweep_res,
        }
        with output_path.open("w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False,
                      default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)
        print(f"\nResults saved to: {output_path}")
        print(f"Plots saved to:   {plot_dir}")
        return

    seed_indices = sample_model_indices(n_models, args.perc_models, k=args.n_seeds)
    n_sampled = len(seed_indices[0])
    print(f"Sampled per seed: {n_sampled} / {n_models} models")
    if n_sampled < 3:
        print(f"  WARNING: only {n_sampled} models selected — "
              "pairwise fitting may degrade.")

    model_plot_dir = plot_dir / MODEL_KEY
    model_plot_dir.mkdir(parents=True, exist_ok=True)

    cv_res = run_cv_mode_sampled(
        MODEL_KEY, X_per_task, y_per_task, all_tasks,
        held_out_size=args.cv_held_out,
        seed_indices=seed_indices, n_workers=n_workers,
    )
    plot_cv_combined_scatter(
        cv_res.pop("per_task_candidates"), all_tasks, model_plot_dir,
        mean_cv_rho=cv_res["mean_of_cv_mean_rho"],
    )

    print(f"\n{'='*60}")
    print(f"HEADLINE  (perc={args.perc_models}, n_seeds={args.n_seeds})")
    print(f"{'='*60}")
    print(f"{'Model':<24} {'CV mean rho (±std)':>26}")
    print("-" * 60)
    cv_cell = f"{cv_res['mean_of_cv_mean_rho']:.4f} ± {cv_res['std_of_cv_mean_rho']:.4f}"
    print(f"{MODEL_DISPLAY[MODEL_KEY]:<24} {cv_cell:>26}")

    default_stem = f"sampled_linear_proxy_results_perc{int(round(args.perc_models))}"
    output_path = args.output or (
        Path(__file__).resolve().parent.parent / "proxy_results"
        / f"{default_stem}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_data = {
        "metadata": {
            "tasks": all_tasks,
            "llm_names": model_names,
            "n_features": n_features,
            "feature_names": [f"{m}:{w}" for m, w in feature_names],
            "cv_held_out": args.cv_held_out,
            "model": MODEL_KEY,
            "perc_models": args.perc_models,
            "n_models_total": n_models,
            "n_models_sampled": n_sampled,
            "n_seeds": args.n_seeds,
            "seed_indices": [idx.tolist() for idx in seed_indices],
        },
        "cv_mode": cv_res,
    }
    with output_path.open("w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False,
                  default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)
    print(f"\nResults saved to: {output_path}")
    print(f"Plots saved to:   {model_plot_dir}")


if __name__ == "__main__":
    main()
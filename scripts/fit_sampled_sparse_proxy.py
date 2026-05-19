"""Fit K-sparse proxy scores via exhaustive grid search (Cross Validation).

python scripts/fit_sampled_sparse_proxy.py --tasks aime gpqa hmmt supergpqa mmlupro usaco --include-experts-global kimi-k2.5-suffix-1000 minimax-m2.5-suffix-1000 qwen3next-suffix-1000 --cv-held-out 2 --perc-models 60 --n-seeds 20 --workers 128
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_THREAD_LIMIT"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import itertools
import json
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from fit_sampled_linear_proxy import (
    AXIS_LABEL_SIZE,
    AXIS_TICK_SIZE,
    PLOT_TITLE_SIZE,
    STAT_ANNOTATION_SIZE,
    TeeStream,
    _mean_spearman_for_alpha,
    _vectorized_spearman,
    build_feature_matrix,
    plot_cv_combined_scatter,
    plot_cv_perc_sweep,
    sample_model_indices,
    subset_per_task,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _signed_log_grid(n_grid: int) -> np.ndarray:
    half = max(1, n_grid // 2)
    pos = np.logspace(-3, 3, half)
    return np.concatenate([-pos[::-1], pos])


def _k1_search(
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    tasks: List[str],
    n_features: int,
) -> Tuple[List[int], np.ndarray, float, Dict[str, float]]:
    task_rhos = []
    for task in tasks:
        X = X_per_task[task]
        rhos = _vectorized_spearman(X.T, y_per_task[task])
        task_rhos.append(rhos)
    mean_rhos = np.mean(task_rhos, axis=0)
    best_idx = int(np.argmax(np.abs(mean_rhos)))
    best_per_task = {task: float(task_rhos[i][best_idx]) for i, task in enumerate(tasks)}
    return [best_idx], np.array([1.0]), float(mean_rhos[best_idx]), best_per_task


def _k2_search_signed(
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    tasks: List[str],
    n_features: int,
    n_grid: int,
) -> Tuple[List[int], np.ndarray, float, Dict[str, float]]:
    combos = list(itertools.combinations(range(n_features), 2))
    n_combos = len(combos)
    ratios = _signed_log_grid(n_grid)
    n_ratios = len(ratios)

    combo_arr = np.array(combos)

    task_rhos_all = []
    for task in tasks:
        X = X_per_task[task]
        y = y_per_task[task]
        n_models = X.shape[0]

        X_f0 = X[:, combo_arr[:, 0]].T  # (n_combos, n_models)
        X_f1 = X[:, combo_arr[:, 1]].T

        # (n_combos, n_ratios, n_models)
        scores = (ratios[None, :, None] * X_f0[:, None, :] +
                  X_f1[:, None, :])
        scores_flat = scores.reshape(-1, n_models)
        rhos_flat = _vectorized_spearman(scores_flat, y)
        rhos = rhos_flat.reshape(n_combos, n_ratios)
        task_rhos_all.append(rhos)

    mean_rhos = np.mean(task_rhos_all, axis=0)
    flat_best = int(np.argmax(np.abs(mean_rhos)))
    best_combo_idx = flat_best // n_ratios
    best_ratio_idx = flat_best % n_ratios

    best_indices = list(combos[best_combo_idx])
    best_alpha = np.array([ratios[best_ratio_idx], 1.0])
    best_mean_rho = float(mean_rhos[best_combo_idx, best_ratio_idx])
    best_per_task = {
        task: float(task_rhos_all[i][best_combo_idx, best_ratio_idx])
        for i, task in enumerate(tasks)
    }
    return best_indices, best_alpha, best_mean_rho, best_per_task


def _k3_search_signed(
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    tasks: List[str],
    n_features: int,
    n_grid: int,
) -> Tuple[List[int], np.ndarray, float, Dict[str, float]]:
    combos = list(itertools.combinations(range(n_features), 3))
    n_combos = len(combos)
    per_axis = max(2, int(np.sqrt(n_grid)))
    ratios_coarse = _signed_log_grid(per_axis)
    r1, r2 = np.meshgrid(ratios_coarse, ratios_coarse)
    r1f, r2f = r1.ravel(), r2.ravel()
    n_ratios = len(r1f)

    best_mean_rho = 0.0
    best_indices: Optional[List[int]] = None
    best_alpha: Optional[np.ndarray] = None
    best_per_task: Optional[Dict[str, float]] = None

    batch_size = max(1, min(500, 100_000_000 // max(1, n_ratios * 20)))

    for batch_start in range(0, n_combos, batch_size):
        batch = combos[batch_start:batch_start + batch_size]
        n_batch = len(batch)
        combo_arr = np.array(batch)

        task_rhos_all = []
        for task in tasks:
            X = X_per_task[task]
            y = y_per_task[task]
            n_models = X.shape[0]

            X_f0 = X[:, combo_arr[:, 0]].T
            X_f1 = X[:, combo_arr[:, 1]].T
            X_f2 = X[:, combo_arr[:, 2]].T

            scores = (r1f[None, :, None] * X_f0[:, None, :] +
                      r2f[None, :, None] * X_f1[:, None, :] +
                      X_f2[:, None, :])  # (n_batch, n_ratios, n_models)
            scores_flat = scores.reshape(-1, n_models)
            rhos_flat = _vectorized_spearman(scores_flat, y)
            rhos = rhos_flat.reshape(n_batch, n_ratios)
            task_rhos_all.append(rhos)

        mean_rhos = np.mean(task_rhos_all, axis=0)
        flat_best = int(np.argmax(np.abs(mean_rhos)))
        b_combo = flat_best // n_ratios
        b_ratio = flat_best % n_ratios
        b_rho = float(mean_rhos[b_combo, b_ratio])
        if abs(b_rho) > abs(best_mean_rho):
            best_mean_rho = b_rho
            best_indices = list(batch[b_combo])
            best_alpha = np.array([r1f[b_ratio], r2f[b_ratio], 1.0])
            best_per_task = {
                task: float(task_rhos_all[i][b_combo, b_ratio])
                for i, task in enumerate(tasks)
            }

    return best_indices, best_alpha, best_mean_rho, best_per_task


def exhaustive_search_signed_per_K(
    X_per_task: Dict[str, np.ndarray],
    y_per_task: Dict[str, np.ndarray],
    tasks: List[str],
    K: int,
    n_features: int,
    n_grid: int,
) -> Tuple[List[int], np.ndarray, float, Dict[str, float]]:
    if K == 1:
        return _k1_search(X_per_task, y_per_task, tasks, n_features)
    if K == 2:
        return _k2_search_signed(X_per_task, y_per_task, tasks, n_features, n_grid)
    if K == 3:
        return _k3_search_signed(X_per_task, y_per_task, tasks, n_features, n_grid)
    raise ValueError(f"Signed exhaustive grid only supports K <= 3, got K={K}")


def _fit_subset_eval_full(
    X_fit: Dict[str, np.ndarray],
    y_fit: Dict[str, np.ndarray],
    X_eval: Dict[str, np.ndarray],
    y_eval: Dict[str, np.ndarray],
    fit_tasks: List[str],
    eval_tasks: List[str],
    K: int,
    n_features: int,
    n_grid: int,
) -> Dict[str, Any]:
    fit_indices, fit_alpha, fit_rho, _ = exhaustive_search_signed_per_K(
        X_fit, y_fit, fit_tasks, K, n_features, n_grid,
    )
    if fit_rho < 0:
        fit_alpha = -fit_alpha
        fit_rho = -fit_rho
    eval_mean, eval_per_task = _mean_spearman_for_alpha(
        X_eval, y_eval, eval_tasks, fit_indices, fit_alpha,
    )
    eval_per_task_scatter: Dict[str, Dict[str, np.ndarray]] = {}
    for t in eval_tasks:
        Xt = X_eval[t][:, fit_indices]
        eval_per_task_scatter[t] = {
            "proxy": Xt @ fit_alpha,
            "y": y_eval[t],
        }
    return {
        "fit_indices": fit_indices,
        "fit_mean_rho": fit_rho,
        "eval_mean_rho": eval_mean,
        "eval_per_task_rho": eval_per_task,
        "eval_per_task_scatter": eval_per_task_scatter,
    }


def _cv_fold_worker(args_tuple):
    (X_fit, y_fit, X_full, y_full, all_tasks, held_out_idx,
     seed, K, n_features, n_grid) = args_tuple
    held_out = [all_tasks[i] for i in held_out_idx]
    held_in = [t for t in all_tasks if t not in held_out]
    res = _fit_subset_eval_full(
        X_fit, y_fit, X_full, y_full,
        held_in, held_out, K, n_features, n_grid,
    )
    res["seed"] = seed
    res["K"] = K
    res["held_out"] = held_out
    return res


def _feature_stability(
    per_seed_indices: List[List[int]],
    feature_names: List[Tuple[str, str]],
) -> Dict[str, int]:
    counter: Counter = Counter()
    for indices in per_seed_indices:
        for idx in indices:
            feat_name = f"{feature_names[idx][0]}:{feature_names[idx][1]}"
            counter[feat_name] += 1
    return dict(counter.most_common())


def run_cv_mode(
    X_full: Dict[str, np.ndarray],
    y_full: Dict[str, np.ndarray],
    all_tasks: List[str],
    held_out_size: int,
    seed_indices: List[np.ndarray],
    max_K: int,
    n_features: int,
    feature_names: List[Tuple[str, str]],
    n_grid: int,
    n_workers: int,
) -> Dict[str, Any]:
    n_tasks = len(all_tasks)
    folds = list(itertools.combinations(range(n_tasks), held_out_size))
    n_folds = len(folds)
    n_seeds = len(seed_indices)

    print(f"\n{'='*70}")
    print(f"  CV MODE | leave-{held_out_size}-out | {n_seeds} seeds | K=1..{max_K}")
    print(f"{'='*70}")
    print(f"  Tasks: {all_tasks}")
    print(f"  Folds per seed: {n_folds}")
    print(f"  Total jobs (over K): {max_K * n_seeds * n_folds}")

    fit_subsets = [subset_per_task(X_full, y_full, idx) for idx in seed_indices]

    work = []
    for K in range(1, max_K + 1):
        for seed_i, (X_fit, y_fit) in enumerate(fit_subsets):
            for fold in folds:
                work.append((
                    X_fit, y_fit, X_full, y_full,
                    all_tasks, fold, seed_i, K,
                    n_features, n_grid,
                ))

    fold_train_rhos: Dict[int, List[List[float]]] = {
        K: [[] for _ in range(n_seeds)] for K in range(1, max_K + 1)
    }
    fold_test_rhos: Dict[int, List[List[float]]] = {
        K: [[] for _ in range(n_seeds)] for K in range(1, max_K + 1)
    }
    fold_indices: Dict[int, List[List[int]]] = {
        K: [[] for _ in range(n_seeds)] for K in range(1, max_K + 1)
    }
    per_task_fold_rhos: Dict[int, List[Dict[str, List[float]]]] = {
        K: [{t: [] for t in all_tasks} for _ in range(n_seeds)]
        for K in range(1, max_K + 1)
    }
    per_K_task_candidates: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        K: {t: [] for t in all_tasks} for K in range(1, max_K + 1)
    }

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_cv_fold_worker, work):
            K = res["K"]
            s = res["seed"]
            fold_train_rhos[K][s].append(res["fit_mean_rho"])
            fold_test_rhos[K][s].append(res["eval_mean_rho"])
            fold_indices[K][s].extend(res["fit_indices"])
            for task, rho in res["eval_per_task_rho"].items():
                per_task_fold_rhos[K][s][task].append(rho)
            for task, scatter in res["eval_per_task_scatter"].items():
                per_K_task_candidates[K][task].append({
                    "seed": s,
                    "held_out": res["held_out"],
                    "rho": res["eval_per_task_rho"][task],
                    "proxy": scatter["proxy"],
                    "y": scatter["y"],
                })

    per_K: Dict[str, Any] = {}
    for K in range(1, max_K + 1):
        per_seed_train = [float(np.mean(rs)) if rs else 0.0 for rs in fold_train_rhos[K]]
        per_seed_test = [float(np.mean(rs)) if rs else 0.0 for rs in fold_test_rhos[K]]
        mean_train = float(np.mean(per_seed_train))
        std_train = float(np.std(per_seed_train))
        mean_test = float(np.mean(per_seed_test))
        std_test = float(np.std(per_seed_test))
        per_seed_unique = [list(set(idxs)) for idxs in fold_indices[K]]

        stability = _feature_stability(per_seed_unique, feature_names)
        stability_raw = _feature_stability(fold_indices[K], feature_names)

        within_seed_fold_std_train = float(np.median(
            [np.std(rs) for rs in fold_train_rhos[K] if len(rs) > 1]
        )) if any(len(rs) > 1 for rs in fold_train_rhos[K]) else 0.0
        within_seed_fold_std_test = float(np.median(
            [np.std(rs) for rs in fold_test_rhos[K] if len(rs) > 1]
        )) if any(len(rs) > 1 for rs in fold_test_rhos[K]) else 0.0

        per_task_test_mean: Dict[str, float] = {}
        per_task_test_std: Dict[str, float] = {}
        per_task_test_per_seed: Dict[str, List[float]] = {}

        for task in all_tasks:
            per_seed_task = []
            for s in range(n_seeds):
                rs = per_task_fold_rhos[K][s][task]
                if rs:
                    per_seed_task.append(float(np.mean(rs)))
            if per_seed_task:
                per_task_test_mean[task] = float(np.mean(per_seed_task))
                per_task_test_std[task] = float(np.std(per_seed_task))
                per_task_test_per_seed[task] = per_seed_task
            else:
                per_task_test_mean[task] = 0.0
                per_task_test_std[task] = 0.0
                per_task_test_per_seed[task] = []
        print(f"  K={K}: CV train rho = {mean_train:.4f} ± {std_train:.4f}  "
              f"|  CV test rho = {mean_test:.4f} ± {std_test:.4f}")
        print(f"    within-seed fold std (median across seeds): "
              f"train={within_seed_fold_std_train:.4f}, "
              f"test={within_seed_fold_std_test:.4f}")
        print(f"    per-task test rho: "
              + ", ".join(f"{t}={per_task_test_mean[t]:.3f}±{per_task_test_std[t]:.3f}"
                          for t in all_tasks))
        print(f"    per-seed train: {[f'{v:.3f}' for v in per_seed_train]}")
        print(f"    per-seed test:  {[f'{v:.3f}' for v in per_seed_test]}")
        
        denom_slots = K * n_seeds * n_folds
        top3 = list(stability_raw.items())[:3]
        print(f"    Top features (fold-level, out of {denom_slots} slots): "
              f"{', '.join(f'{f}={c} ({c/denom_slots:.2f})' for f, c in top3)}")
        per_K[str(K)] = {
            "per_seed_cv_train_rho": per_seed_train,
            "per_seed_cv_test_rho": per_seed_test,
            "mean_of_cv_train_rho": mean_train,
            "std_of_cv_train_rho": std_train,
            "mean_of_cv_test_rho": mean_test,
            "std_of_cv_test_rho": std_test,
            "within_seed_fold_std_train_median": within_seed_fold_std_train,
            "within_seed_fold_std_test_median": within_seed_fold_std_test,
            "per_task_test_mean": per_task_test_mean,
            "per_task_test_std": per_task_test_std,
            "per_task_test_per_seed": per_task_test_per_seed,
            "per_seed_cv_mean_rho": per_seed_test,
            "mean_of_cv_mean_rho": mean_test,
            "std_of_cv_mean_rho": std_test,
            "feature_stability": stability,
            "feature_stability_raw": stability_raw,
        }

    return {
        "held_out_size": held_out_size,
        "n_folds": n_folds,
        "n_seeds": n_seeds,
        "per_K": per_K,
        "per_K_task_candidates": per_K_task_candidates,
    }

_FEATURE_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "rose_feature",
    ["#FCF1F4", "#F4D2DD", "#E8A6BC", "#C95F87", "#8E2A52"],
)

_METRIC_DISPLAY: Dict[str, str] = {
    "ce_loss": "CE loss",
    "top_1_correct": "Top-1 acc",
    "top_2_correct": "Top-2 acc",
    "top_3_correct": "Top-3 acc",
    "top_5_correct": "Top-5 acc",
    "entropy": "Entropy",
    "rank": "Rank",
    "reciprocal_rank": "Reciprocal rank",
    "margin": "Margin",
    "wrong_confidence": "Wrong-conf mass",
}
_WEIGHT_DISPLAY: Dict[str, str] = {
    "uniform": "Uniform",
    "prob": "Probability",
    "surprise": "Expert-disagreement",
    "entropy": "Entropy",
    "inv_entropy": "Inverse entropy",
    "freq": "Frequency",
    "inv_freq": "Inverse frequency",
    "gauss_nll": "Gaussian-NLL",
}


def plot_metric_weight_heatmap_per_K(
    per_K: Dict[str, Any],
    feature_names: List[Tuple[str, str]],
    n_seeds: int,
    n_folds: int,
    out_path_template: Path,
) -> List[Path]:
    
    _metric_order = list(_METRIC_DISPLAY.keys())
    _weight_order = list(_WEIGHT_DISPLAY.keys())
    seen_metrics = {m for m, _ in feature_names}
    seen_weights = {w for _, w in feature_names}
    metrics = (
        [m for m in _metric_order if m in seen_metrics]
        + sorted(m for m in seen_metrics if m not in _METRIC_DISPLAY)
    )
    weights = (
        [w for w in _weight_order if w in seen_weights]
        + sorted(w for w in seen_weights if w not in _WEIGHT_DISPLAY)
    )
    m_to_i = {m: i for i, m in enumerate(metrics)}
    w_to_j = {w: j for j, w in enumerate(weights)}
    metric_labels = [_METRIC_DISPLAY.get(m, m) for m in metrics]
    weight_labels = [_WEIGHT_DISPLAY.get(w, w) for w in weights]

    Ks = sorted(int(k) for k in per_K.keys())
    saved: List[Path] = []
    for K in Ks:
        denom = max(1, K * n_seeds * n_folds)
        counts = np.zeros((len(metrics), len(weights)), dtype=np.float64)
        stab = per_K[str(K)].get("feature_stability_raw",
                                 per_K[str(K)]["feature_stability"])
        for feat_name, count in stab.items():
            metric, weight = feat_name.split(":", 1)
            if metric in m_to_i and weight in w_to_j:
                counts[m_to_i[metric], w_to_j[weight]] += count
        freq = counts / denom

        vmin = float(freq.min())
        vmax = float(freq.max())
        if vmax <= vmin:
            vmax = vmin + 1e-9
        text_thresh = vmin + 0.55 * (vmax - vmin)

        n_rows, n_cols = len(metrics), len(weights)
        fig, ax = plt.subplots(
            figsize=(max(8.0, 1.05 * n_cols + 2.4),
                     max(4.5, 0.55 * n_rows + 2.2)),
        )
        im = ax.imshow(
            freq, cmap=_FEATURE_HEATMAP_CMAP,
            aspect="equal", vmin=vmin, vmax=vmax,
        )

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(weight_labels, rotation=45, ha="right",
                           fontsize=AXIS_TICK_SIZE)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(metric_labels, fontsize=AXIS_TICK_SIZE)

        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.0)
        ax.tick_params(which="minor", length=0)

        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(which="major", length=0, pad=6)

        for i in range(n_rows):
            for j in range(n_cols):
                v = freq[i, j]
                dark_bg = v > text_thresh
                color = "white" if dark_bg else "#1a1a1a"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=STAT_ANNOTATION_SIZE, color=color)

        ax.set_xlabel("Weight Scheme", fontsize=AXIS_LABEL_SIZE)
        ax.set_ylabel("Core Metric", fontsize=AXIS_LABEL_SIZE)
        title = (
            "Univariate Proxy Feature Selection" if K == 1
            else f"Sparse Proxy Feature Selection Frequency  (K={K})"
        )
        ax.set_title(title, fontsize=PLOT_TITLE_SIZE, pad=14)

        cbar_ticks = np.linspace(vmin, vmax, 5)
        cbar = fig.colorbar(
            im, ax=ax, shrink=0.65, aspect=25, pad=0.02,
            ticks=cbar_ticks,
        )
        cbar.set_label("Selection frequency", fontsize=AXIS_LABEL_SIZE)
        cbar.ax.tick_params(labelsize=AXIS_TICK_SIZE - 2)
        cbar.ax.set_yticklabels([f"{t:.2f}" for t in cbar_ticks])
        cbar.outline.set_visible(False)

        fig.tight_layout()

        out_png = out_path_template.with_name(
            f"{out_path_template.stem}_K{K}{out_path_template.suffix}"
        )
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        saved.append(out_png)
    return saved


# ---- Global fit: all tasks, all models -----

def run_global_fit_all_tasks(
    X_full: Dict[str, np.ndarray],
    y_full: Dict[str, np.ndarray],
    all_tasks: List[str],
    max_K: int,
    n_features: int,
    feature_names: List[Tuple[str, str]],
    n_grid: int,
) -> Dict[str, Any]:

    print(f"\n{'='*70}")
    print(f"  GLOBAL FIT | all {len(all_tasks)} tasks | full model set | K=1..{max_K}")
    print(f"{'='*70}")
    print(f"  Tasks: {all_tasks}")

    per_K: Dict[str, Any] = {}
    for K in range(1, max_K + 1):
        indices, alpha, mean_rho, per_task_rho = exhaustive_search_signed_per_K(
            X_full, y_full, all_tasks, K, n_features, n_grid,
        )
        if mean_rho < 0:
            alpha = -alpha
            mean_rho = -mean_rho
            per_task_rho = {t: -v for t, v in per_task_rho.items()}
        sel_strs = [f"{feature_names[i][0]}:{feature_names[i][1]}" for i in indices]
        per_K[str(K)] = {
            "selected_indices": indices,
            "selected_features": sel_strs,
            "coefficients": alpha.tolist(),
            "mean_rho": mean_rho,
            "per_task_rho": per_task_rho,
        }
        print(f"  K={K}: |rho| = {mean_rho:.4f}")
        print(f"    features: {sel_strs}")
        print(f"    coefficients: {[f'{c:.4g}' for c in alpha]}")
        print(f"    per-task rho: "
              + ", ".join(f"{t}={per_task_rho[t]:.3f}" for t in all_tasks))
    return {"per_K": per_K}


def run_vary_cv_perc_sweep_sparse(
    X_full: Dict[str, np.ndarray],
    y_full: Dict[str, np.ndarray],
    all_tasks: List[str],
    n_models: int,
    n_seeds: int,
    perc_values: List[int],
    cv_held_out_values: List[int],
    n_features: int,
    feature_names: List[Tuple[str, str]],
    n_grid: int,
    n_workers: int,
    plot_dir: Path,
) -> Dict[str, Any]:

    n_tasks = len(all_tasks)
    print(f"\n{'='*70}")
    print(f"  SPARSE K=3 | Sweep | "
          f"K_held ∈ {cv_held_out_values} × perc ∈ {perc_values} | {n_seeds} seeds")
    print(f"{'='*70}")

    mean_matrix = np.full((len(cv_held_out_values), len(perc_values)), np.nan)
    std_matrix = np.full_like(mean_matrix, np.nan)

    for i, K_held in enumerate(cv_held_out_values):
        if K_held < 1 or K_held >= n_tasks:
            print(f"  K_held={K_held}: skipped (need 1 ≤ K_held < n_tasks={n_tasks})")
            continue
        for j, perc in enumerate(perc_values):
            seed_indices = sample_model_indices(n_models, float(perc), k=n_seeds)
            res = run_cv_mode(
                X_full, y_full, all_tasks,
                held_out_size=K_held,
                seed_indices=seed_indices,
                max_K=3,
                n_features=n_features,
                feature_names=feature_names,
                n_grid=n_grid,
                n_workers=n_workers,
            )
            d = res["per_K"]["3"]
            mean_matrix[i, j] = d["mean_of_cv_test_rho"]
            std_matrix[i, j] = d["std_of_cv_test_rho"]
            print(f"  K_held={K_held} perc={perc}: "
                  f"{mean_matrix[i, j]:.4f} ± {std_matrix[i, j]:.4f}")

    plot_cv_perc_sweep(
        "sparse_K3", mean_matrix, std_matrix,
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
        description="Sampled K-sparse signed-grid proxy fitting",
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
    parser.add_argument(
        "--max-sparsity", type=int, default=3,
        help="Max K for the exhaustive signed-grid search. Capped at 3.",
    )
    parser.add_argument(
        "--n-grid", type=int, default=200,
        help="Total signed grid size (half negative, half positive). K=3 "
             "uses per-axis sqrt(n_grid).",
    )
    parser.add_argument(
        "--perc-models", type=float, default=None,
        help="Percent of models to sample for fitting, in (0, 100]. "
             "Required unless --vary-cv-perc is set.",
    )
    parser.add_argument(
        "--vary-cv-perc", action="store_true",
        help="Sweep (cv_held_out, perc_models) grid at fixed K=3 sparsity "
             "and emit a heatmap. Mutually exclusive with single-cell run.",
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
    parser.add_argument(
        "--n-seeds", type=int, default=10,
        help="Number of resampling seeds. Default: 10.",
    )
    parser.add_argument(
        "--cv-held-out", type=int, default=3,
        help="K for leave-K-out CV mode over --tasks.",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel workers for CV-mode folds. Default: cpu_count.",
    )
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    if args.vary_cv_perc:
        if args.perc_models is not None:
            parser.error("--perc-models is ignored under --vary-cv-perc; remove it.")
    else:
        if args.perc_models is None:
            parser.error("--perc-models is required (unless --vary-cv-perc is set).")
        if not (0.0 < args.perc_models <= 100.0):
            parser.error("--perc-models must be in (0, 100]")
    if not (1 <= args.max_sparsity <= 3):
        parser.error("--max-sparsity must be in [1, 3] for signed-grid search")
    if args.cv_held_out < 1:
        parser.error("--cv-held-out must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    all_tasks = list(args.tasks)

    plot_dir = Path(__file__).resolve().parent.parent / "plots" / "fit_sampled_sparse_proxy"
    plot_dir.mkdir(parents=True, exist_ok=True)
    tee = TeeStream(sys.stdout, plot_dir / "log.txt")
    sys.stdout = tee

    print(f"NTP results dir: {args.ntp_results_dir}")
    print(f"Scores dir:      {args.scores_dir}")
    print(f"Tasks:           {all_tasks}")
    print(f"Max sparsity:    {args.max_sparsity}")
    print(f"N grid (signed): {args.n_grid}")
    print(f"Perc models:     {args.perc_models}")
    print(f"N seeds:         {args.n_seeds}")
    print(f"CV held-out K:   {args.cv_held_out}")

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

    n_workers = args.workers or (os.cpu_count() or 4)
    print(f"Workers: {n_workers}")

    if args.vary_cv_perc:
        perc_values = list(args.vary_cv_perc_values)
        held_out_values = list(args.vary_cv_held_out_values)

        sweep_dir = plot_dir / "sweep_K3"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        sweep_res = run_vary_cv_perc_sweep_sparse(
            X_per_task, y_per_task, all_tasks,
            n_models=n_models, n_seeds=args.n_seeds,
            perc_values=perc_values,
            cv_held_out_values=held_out_values,
            n_features=n_features,
            feature_names=feature_names,
            n_grid=args.n_grid,
            n_workers=n_workers,
            plot_dir=sweep_dir,
        )

        sweep_output = {
            "metadata": {
                "tasks": all_tasks,
                "models": model_names,
                "n_features": n_features,
                "feature_names": [f"{m}:{w}" for m, w in feature_names],
                "n_grid": args.n_grid,
                "n_models_total": n_models,
                "n_seeds": args.n_seeds,
                "perc_values": perc_values,
                "cv_held_out_values": held_out_values,
                "fixed_K_sparsity": 3,
            },
            "sweep": sweep_res,
        }
        out_path = args.output or (
            Path(__file__).resolve().parent.parent / "proxy_results"
            / "sampled_sparse_proxy_sweep.json"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(sweep_output, f, indent=2, ensure_ascii=False,
                      default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)
        print(f"\nSweep results: {out_path}")
        print(f"Sweep plot:    {sweep_dir / 'cv_perc_sweep.png'}")
        sys.stdout = tee.stream
        tee.close()
        return

    seed_indices = sample_model_indices(n_models, args.perc_models, k=args.n_seeds)
    n_sampled = len(seed_indices[0])
    print(f"Sampled per seed: {n_sampled} / {n_models} models")

    output: Dict[str, Any] = {
        "metadata": {
            "tasks": all_tasks,
            "models": model_names,
            "n_features": n_features,
            "feature_names": [f"{m}:{w}" for m, w in feature_names],
            "max_sparsity": args.max_sparsity,
            "n_grid": args.n_grid,
            "perc_models": args.perc_models,
            "n_models_total": n_models,
            "n_models_sampled": n_sampled,
            "n_seeds": args.n_seeds,
            "cv_held_out": args.cv_held_out,
            "seed_indices": [idx.tolist() for idx in seed_indices],
            "signed_grid": True,
        },
    }

    cv_res = run_cv_mode(
        X_per_task, y_per_task, all_tasks,
        held_out_size=args.cv_held_out,
        seed_indices=seed_indices,
        max_K=args.max_sparsity,
        n_features=n_features,
        feature_names=feature_names,
        n_grid=args.n_grid,
        n_workers=n_workers,
    )
    output["cv_mode"] = cv_res
    cv_heatmaps = plot_metric_weight_heatmap_per_K(
        cv_res["per_K"], feature_names, args.n_seeds,
        n_folds=cv_res["n_folds"],
        out_path_template=plot_dir / "cv_metric_weight_heatmap.png",
    )
    for p in cv_heatmaps:
        print(f"  - {p.name} (+ .pdf)")

    per_K_task_candidates = cv_res.pop("per_K_task_candidates", {})
    if 3 in per_K_task_candidates:
        cv_k3_dir = plot_dir / "cv_K3"
        cv_k3_dir.mkdir(parents=True, exist_ok=True)
        plot_cv_combined_scatter(
            per_K_task_candidates[3], all_tasks, cv_k3_dir,
            mean_cv_rho=cv_res["per_K"]["3"]["mean_of_cv_test_rho"],
        )
        print(f"  - cv_K3/cv_combined_scatter.{{png,pdf}}")

    global_res = run_global_fit_all_tasks(
        X_per_task, y_per_task, all_tasks,
        max_K=args.max_sparsity,
        n_features=n_features,
        feature_names=feature_names,
        n_grid=args.n_grid,
    )
    output["global_fit_all_tasks"] = global_res

    print(f"\n{'='*78}")
    print(f"HEADLINE  (perc_models={args.perc_models}, n_seeds={args.n_seeds})")
    print(f"{'='*78}")
    print("\nCV mode (leave-{}-out):".format(args.cv_held_out))
    for K in range(1, args.max_sparsity + 1):
        d = output["cv_mode"]["per_K"][str(K)]
        print(f"  K={K}: train {d['mean_of_cv_train_rho']:.4f} ± "
              f"{d['std_of_cv_train_rho']:.4f}  |  test "
              f"{d['mean_of_cv_test_rho']:.4f} ± "
              f"{d['std_of_cv_test_rho']:.4f}")

    print(f"\nGlobal fit (all {len(all_tasks)} tasks, full model set, no CV):")
    for K in range(1, args.max_sparsity + 1):
        d = output["global_fit_all_tasks"]["per_K"][str(K)]
        print(f"  K={K}: |rho| = {d['mean_rho']:.4f}")
        print(f"    features:     {d['selected_features']}")
        print(f"    coefficients: {[f'{c:.4g}' for c in d['coefficients']]}")
        print(f"    per-task rho: "
              + ", ".join(f"{t}={d['per_task_rho'][t]:.3f}" for t in all_tasks))

    output_path = args.output or (
        Path(__file__).resolve().parent.parent / "proxy_results"
        / f"sampled_sparse_proxy_results_perc{int(round(args.perc_models))}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False,
                  default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)
    print(f"\nResults saved to: {output_path}")
    print(f"Plots saved to:   {plot_dir}")
    print(f"Log saved to:     {plot_dir / 'log.txt'}")

    sys.stdout = tee.stream
    tee.close()


if __name__ == "__main__":
    main()

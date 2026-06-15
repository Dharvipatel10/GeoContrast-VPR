"""
visualization.py
────────────────
Plotting utilities for GeoContrast-VPR.

  - plot_training_curves   : loss + LR over epochs
  - plot_recall_curves     : R@K bar chart
  - plot_embedding_umap    : UMAP of street vs satellite embeddings
  - plot_spatial_benchmark : R-tree vs brute-force speed comparison
  - plot_coreset_comparison: full vs coreset accuracy bars
  - plot_hard_negatives    : visualise sampled negatives on a map
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")    # headless
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

logger = logging.getLogger(__name__)

# ── Style ─────────────────────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#2E86AB",
    "secondary": "#E84855",
    "accent":    "#3BB273",
    "neutral":   "#8D99AE",
    "bg":        "#F8F9FA",
    "dark":      "#1B1B2F",
}
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor":   PALETTE["bg"],
})


def _save(fig, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: %s", path)


# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    history: Dict[str, list],
    save_path: str = "outputs/plots/training_curves.png",
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Training Progress", fontsize=14, fontweight="bold", color=PALETTE["dark"])

    ax1 = axes[0]
    ax1.plot(history["train_loss"], color=PALETTE["primary"], lw=2, label="Train Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("GeoNCE Loss")
    ax1.set_title("Training Loss"); ax1.legend()

    ax2 = axes[1]
    if "val_recall1" in history and history["val_recall1"]:
        ax2.plot(history["val_recall1"], color=PALETTE["accent"], lw=2, label="Val R@1")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Recall@1")
        ax2.set_title("Validation Recall@1"); ax2.legend()

    plt.tight_layout()
    _save(fig, save_path)


def plot_recall_curves(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: str = "outputs/plots/recall_comparison.png",
):
    """
    metrics_dict: {"Random Neg": {"R@1": .42, "R@5": .61}, "Geo-Hard Neg": {...}}
    """
    methods = list(metrics_dict.keys())
    all_keys = sorted({k for d in metrics_dict.values() for k in d.keys()
                       if k.startswith("R@")})
    x = np.arange(len(all_keys))
    width = 0.8 / len(methods)
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"],
              PALETTE["neutral"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Recall@K Comparison", fontsize=14, fontweight="bold", color=PALETTE["dark"])

    for i, (method, color) in enumerate(zip(methods, colors)):
        vals = [metrics_dict[method].get(k, 0) for k in all_keys]
        offset = (i - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=method, color=color, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(all_keys)
    ax.set_ylabel("Recall"); ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.tight_layout()
    _save(fig, save_path)


def plot_spatial_benchmark(
    dataset_sizes: List[int],
    brute_times: List[float],
    rtree_times: List[float],
    save_path: str = "outputs/plots/spatial_benchmark.png",
):
    """
    Speedup comparison: brute-force O(N) vs R-tree O(log N) spatial query.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Spatial Query Benchmark: R-tree vs Brute-Force",
                 fontsize=14, fontweight="bold", color=PALETTE["dark"])

    ax1 = axes[0]
    ax1.plot(dataset_sizes, brute_times, "o-", color=PALETTE["secondary"],
             lw=2, label="Brute-Force O(N)")
    ax1.plot(dataset_sizes, rtree_times, "s-", color=PALETTE["accent"],
             lw=2, label="R-tree O(log N)")
    ax1.set_xlabel("Dataset Size (images)"); ax1.set_ylabel("Query Time (ms)")
    ax1.set_title("Query Latency"); ax1.legend()
    ax1.set_xscale("log"); ax1.set_yscale("log")

    ax2 = axes[1]
    speedup = [b / r for b, r in zip(brute_times, rtree_times)]
    ax2.bar(range(len(dataset_sizes)), speedup, color=PALETTE["primary"], alpha=0.85)
    ax2.set_xticks(range(len(dataset_sizes)))
    ax2.set_xticklabels([str(n) for n in dataset_sizes], rotation=45)
    ax2.set_xlabel("Dataset Size"); ax2.set_ylabel("Speedup (×)")
    ax2.set_title("R-tree Speedup Factor")
    for i, s in enumerate(speedup):
        ax2.text(i, s + 0.5, f"{s:.1f}×", ha="center", va="bottom", fontsize=9,
                 fontweight="bold")

    plt.tight_layout()
    _save(fig, save_path)


def plot_coreset_comparison(
    full_metrics: Dict[str, float],
    coreset_metrics: Dict[str, float],
    save_path: str = "outputs/plots/coreset_comparison.png",
):
    """Side-by-side bar chart: full dataset vs 10% coreset."""
    keys = [k for k in sorted(full_metrics.keys()) if k.startswith("R@") or k == "mAP"]
    x    = np.arange(len(keys))
    w    = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Full Dataset vs 10% Coreset — Accuracy Retention",
                 fontsize=14, fontweight="bold", color=PALETTE["dark"])

    b1 = ax.bar(x - w/2, [full_metrics.get(k, 0) for k in keys],
                w, label="Full Dataset (100%)", color=PALETTE["primary"], alpha=0.9)
    b2 = ax.bar(x + w/2, [coreset_metrics.get(k, 0) for k in keys],
                w, label="Coreset (10%)", color=PALETTE["secondary"], alpha=0.9)

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(keys)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
    ax.legend()
    plt.tight_layout()
    _save(fig, save_path)


def plot_embedding_umap(
    street_embs: np.ndarray,
    sat_embs: np.ndarray,
    n_samples: int = 500,
    save_path: str = "outputs/plots/embedding_umap.png",
):
    """Project paired embeddings with UMAP and visualise alignment."""
    try:
        from umap import UMAP
    except ImportError:
        logger.warning("umap-learn not installed. Skipping UMAP plot.")
        return

    n = min(n_samples, len(street_embs))
    idx = np.random.choice(len(street_embs), n, replace=False)
    combined = np.vstack([street_embs[idx], sat_embs[idx]])

    reducer  = UMAP(n_components=2, random_state=42, n_neighbors=15)
    proj     = reducer.fit_transform(combined)

    street_proj = proj[:n]
    sat_proj    = proj[n:]

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.suptitle("UMAP: Street vs Satellite Embeddings",
                 fontsize=14, fontweight="bold", color=PALETTE["dark"])

    # Draw lines between matched pairs
    for s, k in zip(street_proj[:100], sat_proj[:100]):
        ax.plot([s[0], k[0]], [s[1], k[1]], color=PALETTE["neutral"],
                alpha=0.15, lw=0.8)

    ax.scatter(street_proj[:, 0], street_proj[:, 1], s=15, alpha=0.6,
               color=PALETTE["primary"], label="Street View", zorder=3)
    ax.scatter(sat_proj[:, 0],    sat_proj[:, 1],    s=15, alpha=0.6,
               color=PALETTE["secondary"], label="Satellite", zorder=3)

    ax.legend(fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    _save(fig, save_path)

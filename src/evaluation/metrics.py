"""
metrics.py
──────────
Retrieval evaluation metrics for cross-view geo-localization.

  - Recall@K  : fraction of queries with correct match in top-K retrieved
  - AP        : average precision for one query
  - mAP       : mean average precision over all queries
  - compute_all : convenience wrapper
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────

def recall_at_k(
    sim_matrix,
    k_values: List[int] = [1, 5, 10],
) -> Dict[str, float]:
    """Compute Recall@K. Accepts torch.Tensor or np.ndarray.
    Assumes sim_matrix[i, i] is the correct positive for query i."""
    if HAS_TORCH and hasattr(sim_matrix, 'numpy'):
        sm = sim_matrix.numpy()
    else:
        sm = np.asarray(sim_matrix)
    N_q = sm.shape[0]
    sorted_indices = np.argsort(-sm, axis=1)
    results = {}
    for k in k_values:
        top_k = sorted_indices[:, :k]
        labels = np.arange(N_q)[:, None]
        hit = (top_k == labels).any(axis=1).astype(float)
        results[f"R@{k}"] = float(hit.mean())
    return results


def average_precision(ranked_relevance: np.ndarray) -> float:
    """
    Compute Average Precision for one query.

    Parameters
    ----------
    ranked_relevance : binary array (1 = relevant, 0 = not), sorted by rank.

    Returns
    -------
    AP value in [0, 1]
    """
    hits = np.cumsum(ranked_relevance)
    n_relevant = ranked_relevance.sum()
    if n_relevant == 0:
        return 0.0
    positions = np.arange(1, len(ranked_relevance) + 1)
    precision_at_rank = hits / positions
    ap = (precision_at_rank * ranked_relevance).sum() / n_relevant
    return float(ap)


def mean_average_precision(
    sim_matrix: torch.Tensor,
    top_k: Optional[int] = None,
) -> float:
    """
    Compute mAP assuming sim_matrix[i, i] is the positive pair.

    Parameters
    ----------
    sim_matrix : (N, N) tensor
    top_k : if set, compute mAP@top_k
    """
    N = sim_matrix.shape[0]
    sim_np = sim_matrix.cpu().numpy()

    aps = []
    for i in range(N):
        row = sim_np[i].copy()
        sorted_idx = np.argsort(-row)                          # descending
        if top_k is not None:
            sorted_idx = sorted_idx[:top_k]
        relevance = (sorted_idx == i).astype(float)
        aps.append(average_precision(relevance))

    return float(np.mean(aps))


def compute_all(
    q_embs: torch.Tensor,
    k_embs: torch.Tensor,
    k_values: List[int] = [1, 5, 10, 20],
    compute_map: bool = True,
) -> Dict[str, float]:
    """
    Full evaluation given query and gallery embeddings.

    Parameters
    ----------
    q_embs : (N_q, D) L2-normalised query embeddings
    k_embs : (N_g, D) L2-normalised gallery embeddings
    k_values : Recall@K values to compute
    compute_map : whether to compute mAP (slow for large N)

    Returns
    -------
    dict with "R@1", "R@5", ..., "mAP"
    """
    sim = q_embs @ k_embs.T       # (N_q, N_g)
    metrics = recall_at_k(sim, k_values)

    if compute_map:
        metrics["mAP"] = mean_average_precision(sim)

    return metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    """Pretty-print metrics dict."""
    parts = [f"{k}: {v:.4f}" for k, v in sorted(metrics.items())]
    return " | ".join(parts)

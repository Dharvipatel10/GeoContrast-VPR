"""
coreset.py
──────────
Coreset selection for dataset compression.

Two methods:
  1. FacilityLocation (submodular greedy)  — guaranteed (1 - 1/e) approximation
  2. KMeans clustering                     — fast, scalable
  3. Random baseline                       — control

Mathematical guarantee (Facility Location):
    S* = argmax_{S, |S|=m} Σ_i max_{j∈S} sim(e_i, e_j)

This is a monotone submodular function, so greedy achieves ≥ 63.2% of optimal.

Usage:
    selector = CoresetSelector(method="facility_location", ratio=0.1)
    indices = selector.select(embeddings)
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Facility Location (greedy submodular)
# ─────────────────────────────────────────────────────────────────────────────

def facility_location_greedy(
    embeddings: np.ndarray,
    m: int,
    batch_size: int = 512,
) -> List[int]:
    """
    Greedy facility location coreset selection.

    Parameters
    ----------
    embeddings : (N, D) float32, L2-normalised
    m : int
        Number of coreset points to select.
    batch_size : int
        Process similarity in batches to save memory.

    Returns
    -------
    List of m selected indices.
    """
    N = len(embeddings)
    emb = normalize(embeddings, norm="l2")    # ensure L2-normalised

    selected: List[int] = []
    # current_max[i] = max_{j ∈ S} sim(e_i, e_j), initialised to -∞
    current_max = np.full(N, -np.inf, dtype=np.float32)

    t0 = time.time()

    for step in range(m):
        # Compute marginal gains: Δ(j) = Σ_i max(sim(e_i, e_j), current_max[i]) - current_max[i]
        best_gain = -np.inf
        best_j    = -1

        # Evaluate all candidates in batches
        candidates = [j for j in range(N) if j not in set(selected)]

        for start in range(0, len(candidates), batch_size):
            batch_idx = candidates[start: start + batch_size]
            batch_emb = emb[batch_idx]               # (B, D)
            sim_batch = emb @ batch_emb.T            # (N, B)  — cosine sims

            # Marginal gain for each candidate in batch
            gain = np.maximum(sim_batch, current_max[:, None]) - current_max[:, None]
            gains = gain.sum(axis=0)                 # (B,)

            local_best = gains.argmax()
            if gains[local_best] > best_gain:
                best_gain = gains[local_best]
                best_j    = batch_idx[local_best]

        # Add best facility
        selected.append(best_j)
        sim_to_new = emb @ emb[best_j]               # (N,)
        current_max = np.maximum(current_max, sim_to_new)

        if (step + 1) % max(1, m // 10) == 0:
            logger.info("  Facility Location: %d/%d selected (%.1fs)",
                        step + 1, m, time.time() - t0)

    return selected


# ─────────────────────────────────────────────────────────────────────────────
# K-Means Coreset
# ─────────────────────────────────────────────────────────────────────────────

def kmeans_coreset(
    embeddings: np.ndarray,
    m: int,
    n_init: int = 10,
    max_iter: int = 300,
    use_minibatch: bool = False,
) -> List[int]:
    """
    Select m coreset points as the training-set images closest to each
    cluster centroid.

    Parameters
    ----------
    embeddings : (N, D) float32
    m : int  — number of clusters = coreset size

    Returns
    -------
    List of m selected indices.
    """
    N = len(embeddings)
    emb = normalize(embeddings, norm="l2")

    KM = MiniBatchKMeans if use_minibatch else KMeans
    km = KM(n_clusters=m, n_init=n_init, max_iter=max_iter, random_state=42)
    km.fit(emb)

    centers = km.cluster_centers_                     # (m, D)
    centers = normalize(centers, norm="l2")

    # For each centroid, find the nearest actual data point
    selected = []
    for c in centers:
        sims  = emb @ c                               # (N,)
        idx   = int(np.argmax(sims))
        selected.append(idx)

    # Deduplicate (rare but possible)
    seen = set()
    unique = []
    for i in selected:
        if i not in seen:
            seen.add(i)
            unique.append(i)

    # If we lost some due to dedup, fill with next-best random
    if len(unique) < m:
        remaining = [i for i in range(N) if i not in seen]
        rng = np.random.default_rng(42)
        rng.shuffle(remaining)
        unique += remaining[: m - len(unique)]

    return unique[:m]


# ─────────────────────────────────────────────────────────────────────────────
# Main Selector Class
# ─────────────────────────────────────────────────────────────────────────────

class CoresetSelector:
    """
    Unified coreset selection interface.

    Parameters
    ----------
    method : "facility_location" | "kmeans" | "random"
    ratio  : float in (0, 1]  — fraction of dataset to keep
    """

    def __init__(self, method: str = "facility_location", ratio: float = 0.1):
        if method not in ("facility_location", "kmeans", "random"):
            raise ValueError(f"Unknown method: {method!r}")
        self.method = method
        self.ratio  = ratio

    def select(
        self,
        embeddings: np.ndarray,
        m: Optional[int] = None,
    ) -> List[int]:
        """
        Select coreset indices.

        Parameters
        ----------
        embeddings : (N, D) array of L2-normalised embeddings
        m : explicit coreset size (overrides ratio)

        Returns
        -------
        List[int] of selected indices (length m)
        """
        N = len(embeddings)
        if m is None:
            m = max(1, int(N * self.ratio))

        logger.info(
            "CoresetSelector: method=%s, N=%d, m=%d (%.1f%%)",
            self.method, N, m, 100 * m / N
        )

        t0 = time.time()
        if self.method == "facility_location":
            selected = facility_location_greedy(embeddings, m)
        elif self.method == "kmeans":
            selected = kmeans_coreset(embeddings, m)
        else:  # random
            rng = np.random.default_rng(42)
            selected = rng.choice(N, size=m, replace=False).tolist()

        elapsed = time.time() - t0
        logger.info("Coreset selected in %.1fs: %d points", elapsed, len(selected))
        return selected

    def coverage_score(
        self,
        all_embeddings: np.ndarray,
        selected_indices: List[int],
    ) -> float:
        """
        Compute facility location objective score (embedding space coverage).

        Higher = better coverage of full dataset.
        """
        emb      = normalize(all_embeddings, norm="l2")
        sel_emb  = emb[selected_indices]
        sim      = emb @ sel_emb.T                     # (N, m)
        coverage = sim.max(axis=1).mean()
        return float(coverage)

    def compare_accuracy(
        self,
        full_metrics: dict,
        coreset_metrics: dict,
    ) -> None:
        """Print side-by-side comparison of full vs coreset model metrics."""
        print("\n══ Coreset Compression Comparison ══")
        print(f"{'Metric':<12}  {'Full Dataset':>14}  {'Coreset 10%':>12}  {'Δ':>8}")
        print("─" * 52)
        for k in sorted(full_metrics.keys()):
            v_full   = full_metrics[k]
            v_core   = coreset_metrics.get(k, float("nan"))
            delta    = v_core - v_full
            print(f"{k:<12}  {v_full:>14.4f}  {v_core:>12.4f}  {delta:>+8.4f}")
        print("═" * 52)

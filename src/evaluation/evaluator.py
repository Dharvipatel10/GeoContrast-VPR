"""
evaluator.py
────────────
Full evaluation pipeline: extracts embeddings, computes Recall@K / mAP,
generates retrieval visualisations, and writes a JSON report.

Usage (standalone):
    from src.evaluation.evaluator import Evaluator
    ev = Evaluator(model, val_loader, device="cuda")
    report = ev.run(k_values=[1, 5, 10])
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Optional heavy imports ────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

from .metrics import compute_all, format_metrics


# ─────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """
    End-to-end evaluator for cross-view geo-localisation.

    Steps
    ─────
    1. Extract street and satellite embeddings from the loader.
    2. Build a FAISS / numpy similarity index over satellite embeddings.
    3. For each street query, retrieve top-K satellites.
    4. Compute Recall@K and mAP.
    5. Optionally save a JSON report and retrieval grid images.

    Parameters
    ----------
    model : nn.Module with .encode_street() and .encode_satellite()
    loader : DataLoader returning dicts with keys "street", "sat_pos"
    device : "cuda" | "cpu"
    output_dir : where to save reports and plots
    """

    def __init__(
        self,
        model,
        loader,
        device: str = "cpu",
        output_dir: str = "outputs/eval",
    ):
        self.model     = model
        self.loader    = loader
        self.device    = device
        self.out_dir   = Path(output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # populated after extract()
        self.q_embs: Optional[np.ndarray] = None
        self.k_embs: Optional[np.ndarray] = None
        self._faiss_idx = None

    # ── Embedding Extraction ──────────────────────────────────────────────────

    def extract(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run the model over the full loader and collect embeddings.

        Returns
        -------
        q_embs : (N, D)  street embeddings
        k_embs : (N, D)  satellite embeddings
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for embedding extraction.")

        self.model.eval()
        self.model.to(self.device)

        q_list, k_list = [], []
        t0 = time.time()

        with torch.no_grad():
            for batch in self.loader:
                street  = batch["street"].to(self.device)
                sat_pos = batch["sat_pos"].to(self.device)

                q  = self.model.encode_street(street)
                kp = self.model.encode_satellite(sat_pos)

                q_list.append(q.cpu().numpy())
                k_list.append(kp.cpu().numpy())

        self.q_embs = np.vstack(q_list).astype(np.float32)
        self.k_embs = np.vstack(k_list).astype(np.float32)

        logger.info(
            "Embeddings extracted: %d samples, dim=%d (%.1fs)",
            len(self.q_embs), self.q_embs.shape[1], time.time() - t0
        )
        return self.q_embs, self.k_embs

    # ── FAISS Index ───────────────────────────────────────────────────────────

    def build_retrieval_index(self):
        """Build FAISS (or numpy fallback) index over satellite embeddings."""
        if self.k_embs is None:
            raise RuntimeError("Call extract() first.")

        D = self.k_embs.shape[1]
        if HAS_FAISS:
            self._faiss_idx = faiss.IndexFlatIP(D)
            self._faiss_idx.add(self.k_embs)
            logger.info("FAISS index built (D=%d, N=%d)", D, len(self.k_embs))
        else:
            logger.info("Numpy similarity fallback (faiss not installed).")

    def retrieve(self, query_emb: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Retrieve top-K satellites for one or many query embeddings.

        Parameters
        ----------
        query_emb : (D,) or (B, D)
        top_k : int

        Returns
        -------
        similarities : (B, K)
        indices      : (B, K)
        """
        if query_emb.ndim == 1:
            query_emb = query_emb[np.newaxis]

        if HAS_FAISS and self._faiss_idx is not None:
            sims, idxs = self._faiss_idx.search(query_emb, top_k)
        else:
            sims = query_emb @ self.k_embs.T      # (B, N)
            idxs = np.argsort(-sims, axis=1)[:, :top_k]
            sims = np.take_along_axis(sims, idxs, axis=1)

        return sims, idxs

    # ── Main Evaluation ───────────────────────────────────────────────────────

    def run(
        self,
        k_values: List[int] = [1, 5, 10, 20],
        compute_map: bool = True,
        save_report: bool = True,
        epoch: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Full evaluation pass.

        Returns
        -------
        metrics : dict {"R@1": float, "R@5": float, ..., "mAP": float}
        """
        if self.q_embs is None:
            self.extract()

        self.build_retrieval_index()

        # Convert to tensors for metric computation
        if HAS_TORCH:
            import torch
            q_t = torch.from_numpy(self.q_embs)
            k_t = torch.from_numpy(self.k_embs)
        else:
            # Pure numpy fallback
            q_t = self.q_embs
            k_t = self.k_embs

        metrics = compute_all(q_t, k_t, k_values=k_values, compute_map=compute_map)

        logger.info("Eval results: %s", format_metrics(metrics))

        if save_report:
            self._save_report(metrics, epoch)

        return metrics

    # ── Per-Query Analysis ────────────────────────────────────────────────────

    def hardest_failures(self, top_k: int = 5, n_show: int = 10) -> List[Dict]:
        """
        Find queries where the correct match is ranked lowest (hardest failures).

        Returns a list of dicts with {query_idx, correct_rank, top_k_retrieved}.
        """
        if self.q_embs is None:
            self.extract()

        N = len(self.q_embs)
        sim = self.q_embs @ self.k_embs.T        # (N, N)
        ranks = (-sim).argsort(axis=1)           # (N, N) rank order

        failures = []
        for i in range(N):
            correct_rank = int(np.where(ranks[i] == i)[0][0])
            failures.append({
                "query_idx":     i,
                "correct_rank":  correct_rank,
                "top_retrieved": ranks[i, :top_k].tolist(),
            })

        # Sort by worst rank first
        failures.sort(key=lambda x: -x["correct_rank"])
        return failures[:n_show]

    def rank_distribution(self) -> Dict[str, float]:
        """Return statistics on the rank of the correct match across all queries."""
        if self.q_embs is None:
            self.extract()

        N   = len(self.q_embs)
        sim = self.q_embs @ self.k_embs.T
        ranks = []
        for i in range(N):
            row  = sim[i]
            rank = int((row > row[i]).sum()) + 1   # 1-indexed rank of correct match
            ranks.append(rank)

        ranks = np.array(ranks)
        return {
            "mean_rank":   float(ranks.mean()),
            "median_rank": float(np.median(ranks)),
            "min_rank":    int(ranks.min()),
            "max_rank":    int(ranks.max()),
            "std_rank":    float(ranks.std()),
        }

    # ── I/O ───────────────────────────────────────────────────────────────────

    def _save_report(self, metrics: Dict[str, float], epoch: Optional[int]):
        report = {
            "epoch":   epoch,
            "metrics": metrics,
            "n_queries": int(len(self.q_embs)) if self.q_embs is not None else 0,
        }
        suffix = f"_epoch{epoch}" if epoch is not None else ""
        path   = self.out_dir / f"eval_report{suffix}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Eval report saved: %s", path)

    def save_embeddings(self, prefix: str = "embeddings"):
        """Save extracted embeddings to .npy files."""
        if self.q_embs is None:
            raise RuntimeError("Call extract() first.")
        np.save(self.out_dir / f"{prefix}_query.npy",   self.q_embs)
        np.save(self.out_dir / f"{prefix}_gallery.npy", self.k_embs)
        logger.info("Embeddings saved to %s/", self.out_dir)

    def load_embeddings(self, prefix: str = "embeddings"):
        """Load previously saved embeddings (skip model inference)."""
        self.q_embs = np.load(self.out_dir / f"{prefix}_query.npy")
        self.k_embs = np.load(self.out_dir / f"{prefix}_gallery.npy")
        logger.info(
            "Embeddings loaded: q=%s, k=%s", self.q_embs.shape, self.k_embs.shape
        )

"""
hard_negative_sampler.py
────────────────────────
Implements Geo-Aware Hard Negative Sampling.

Two-stage strategy
──────────────────
Stage 1 – Visual Confusion:
    Use a frozen ViT encoder to embed all satellite images and build a FAISS
    index.  For each anchor, retrieve the top-M visually similar satellites.

Stage 2 – Spatial Exclusion:
    Filter stage-1 results through the SpatialIndex to keep only those that
    are ≥ τ_dist metres away from the anchor GPS location.

The surviving set H_i is the geo-aware hard negative pool for anchor i.

Hardness score:
    s(i, j) = cosine_sim(e_i, e_j) * 1[d_geo(i,j) >= τ_dist]

Negatives are sorted by s descending (hardest first).
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .spatial_index import SpatialIndex

logger = logging.getLogger(__name__)

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    logger.warning("faiss not available; falling back to numpy cosine similarity.")


# ─────────────────────────────────────────────────────────────────────────────

class HardNegativeSampler:
    """
    Builds and maintains a geo-aware hard-negative lookup table.

    Parameters
    ----------
    spatial_index : SpatialIndex
        Pre-built spatial index over satellite images.
    min_geo_distance_m : float
        τ_dist — negatives must be at least this far away (metres).
    num_hard_negatives : int
        K — number of hard negatives to return per anchor.
    num_random_negatives : int
        Extra random negatives added to the pool (diversity buffer).
    visual_sim_threshold : float
        Minimum cosine similarity for a candidate to count as a "visual hard" negative.
    device : str
        "cuda" or "cpu".
    """

    def __init__(
        self,
        spatial_index: SpatialIndex,
        min_geo_distance_m: float = 5000.0,
        num_hard_negatives: int = 8,
        num_random_negatives: int = 4,
        visual_sim_threshold: float = 0.4,
        device: str = "cpu",
    ):
        self.spatial_index      = spatial_index
        self.min_geo_dist       = min_geo_distance_m
        self.K_hard             = num_hard_negatives
        self.K_random           = num_random_negatives
        self.vis_threshold      = visual_sim_threshold
        self.device             = device

        self._embeddings: Optional[np.ndarray] = None   # (N, D) float32
        self._faiss_index = None
        self._hard_neg_cache: Optional[Dict[int, List[int]]] = None

        logger.info(
            "HardNegativeSampler: τ_dist=%.0f m, K_hard=%d, K_rand=%d",
            min_geo_distance_m, num_hard_negatives, num_random_negatives,
        )

    # ── Embedding Construction ────────────────────────────────────────────────

    @torch.no_grad()
    def build_embedding_index(
        self,
        encoder: nn.Module,
        satellite_dataset: Dataset,
        batch_size: int = 64,
    ):
        """
        Encode all satellite images with `encoder` and build a FAISS index.

        encoder : nn.Module
            Any model with .encode_satellite() or forward() → (B, D) tensor.
        satellite_dataset : Dataset
            Returns (image_tensor, idx) pairs.
        """
        encoder.eval()
        encoder.to(self.device)

        loader = DataLoader(satellite_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=2, pin_memory=True)

        all_embeddings = []
        for batch in tqdm(loader, desc="Building satellite embedding index"):
            if isinstance(batch, (list, tuple)):
                imgs = batch[0].to(self.device)
            else:
                imgs = batch.to(self.device)

            # Support both dual-stream and single-encoder architectures
            if hasattr(encoder, "encode_satellite"):
                emb = encoder.encode_satellite(imgs)
            else:
                emb = encoder(imgs)

            emb = nn.functional.normalize(emb, dim=-1)
            all_embeddings.append(emb.cpu().numpy())

        self._embeddings = np.vstack(all_embeddings).astype(np.float32)
        self._build_faiss()
        logger.info("Embedding index built: shape=%s", self._embeddings.shape)

    def _build_faiss(self):
        D = self._embeddings.shape[1]
        if HAS_FAISS:
            self._faiss_index = faiss.IndexFlatIP(D)   # inner product on L2-normed = cosine
            self._faiss_index.add(self._embeddings)
            logger.debug("FAISS IndexFlatIP built (D=%d, n=%d)", D, len(self._embeddings))
        else:
            logger.debug("Using numpy fallback for similarity search (slow for large N).")

    def _cosine_topk(self, query_emb: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (similarities, indices) for top-k most similar satellites.
        query_emb : (D,) float32
        """
        if HAS_FAISS and self._faiss_index is not None:
            sims, idxs = self._faiss_index.search(query_emb[None], k)
            return sims[0], idxs[0]
        else:
            sims = self._embeddings @ query_emb          # (N,)
            top_k_idx = np.argsort(sims)[::-1][:k]
            return sims[top_k_idx], top_k_idx

    # ── Hard Negative Mining ──────────────────────────────────────────────────

    def mine_hard_negatives(
        self,
        anchor_indices: Optional[List[int]] = None,
        visual_topk: int = 50,
    ) -> Dict[int, List[int]]:
        """
        Mine geo-aware hard negatives for all (or selected) anchors.

        Returns
        -------
        dict mapping anchor_idx → list of hard-negative satellite indices
        """
        if self._embeddings is None:
            raise RuntimeError("Call build_embedding_index() first.")

        N = len(self._embeddings)
        if anchor_indices is None:
            anchor_indices = list(range(N))

        hard_negs: Dict[int, List[int]] = {}
        rng = np.random.default_rng(42)

        for anchor_i in tqdm(anchor_indices, desc="Mining hard negatives"):
            lat_a = self.spatial_index.lats[anchor_i]
            lon_a = self.spatial_index.lons[anchor_i]

            # Stage 1: visual top-K candidates
            q_emb = self._embeddings[anchor_i]
            _, visual_candidates = self._cosine_topk(q_emb, k=visual_topk + 1)
            # remove self
            visual_candidates = [c for c in visual_candidates if c != anchor_i]

            # Stage 2: spatial filter — keep only distant ones
            far_indices = set(
                self.spatial_index.query_beyond(lat_a, lon_a, self.min_geo_dist)
            )

            # Intersection: visually confusing AND geographically far
            geo_hard = [c for c in visual_candidates if c in far_indices]

            # Rank by visual similarity (hardest first)
            if len(geo_hard) > 0:
                sims = self._embeddings[geo_hard] @ q_emb
                order = np.argsort(sims)[::-1]
                geo_hard = [geo_hard[o] for o in order[: self.K_hard]]
            else:
                # fallback: pure spatial negatives
                far_list = list(far_indices)
                geo_hard = rng.choice(
                    far_list, size=min(self.K_hard, len(far_list)), replace=False
                ).tolist()

            # Add random negatives (diversity)
            far_list_all = list(far_indices - set(geo_hard))
            if len(far_list_all) > 0:
                n_rand = min(self.K_random, len(far_list_all))
                rand_negs = rng.choice(far_list_all, size=n_rand, replace=False).tolist()
            else:
                rand_negs = []

            hard_negs[anchor_i] = (geo_hard + rand_negs)[: self.K_hard + self.K_random]

        self._hard_neg_cache = hard_negs
        logger.info(
            "Hard negative mining complete: %d anchors, avg %.1f negatives each",
            len(hard_negs),
            np.mean([len(v) for v in hard_negs.values()]),
        )
        return hard_negs

    # ── Cache I/O ─────────────────────────────────────────────────────────────

    def save_cache(self, path: str):
        if self._hard_neg_cache is not None:
            np.save(path, self._hard_neg_cache)
            logger.info("Hard-negative cache saved to %s", path)

    def load_cache(self, path: str):
        self._hard_neg_cache = np.load(path, allow_pickle=True).item()
        logger.info("Hard-negative cache loaded from %s", path)

    def get_negatives(self, anchor_idx: int) -> List[int]:
        """Return cached hard negatives for one anchor."""
        if self._hard_neg_cache is None:
            raise RuntimeError("Call mine_hard_negatives() or load_cache() first.")
        return self._hard_neg_cache.get(anchor_idx, [])

    # ── Stats ─────────────────────────────────────────────────────────────────

    def print_stats(self):
        if self._hard_neg_cache is None:
            print("Cache empty.")
            return
        counts = [len(v) for v in self._hard_neg_cache.values()]
        print(f"Hard negative cache stats:")
        print(f"  Anchors      : {len(counts)}")
        print(f"  Mean negs    : {np.mean(counts):.1f}")
        print(f"  Min negs     : {np.min(counts)}")
        print(f"  Max negs     : {np.max(counts)}")
        print(f"  Zero-neg (%)  : {100*np.mean(np.array(counts)==0):.1f}%")

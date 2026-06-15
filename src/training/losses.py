"""
losses.py
─────────
Contrastive loss functions for cross-view geo-localization.

Losses implemented:
  1. GeoNCELoss     — Geo-constrained InfoNCE (primary loss)
  2. TripletLoss    — Hard-margin triplet (auxiliary)
  3. CombinedLoss   — λ * GeoNCE + (1-λ) * Triplet
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Geo-Constrained InfoNCE Loss
# ─────────────────────────────────────────────────────────────────────────────

class GeoNCELoss(nn.Module):
    r"""
    Geo-Constrained InfoNCE Loss.

    For a batch of B query–positive pairs with K hard negatives each:

        L = -1/B * Σ_i log[
              exp(q_i · k+_i / τ) /
              ( exp(q_i · k+_i / τ) + Σ_{j∈H_i} exp(q_i · k-_j / τ) )
            ]

    Hard negatives H_i are provided by the DataLoader (pre-mined).
    In-batch negatives from other positives are optionally added.

    Parameters
    ----------
    temperature : float
        τ — softmax temperature (lower → sharper, more aggressive).
    use_inbatch_negatives : bool
        Whether to treat other batch positives as additional negatives.
    """

    def __init__(self, temperature: float = 0.07, use_inbatch_negatives: bool = True):
        super().__init__()
        self.tau = temperature
        self.use_inbatch = use_inbatch_negatives
        logger.debug("GeoNCELoss(tau=%.3f, in_batch=%s)", temperature, use_inbatch_negatives)

    def forward(
        self,
        q: torch.Tensor,           # (B, D)  street embeddings
        k_pos: torch.Tensor,       # (B, D)  positive satellite embeddings
        k_neg: Optional[torch.Tensor] = None,  # (B*K, D) or (B, K, D) hard negatives
    ) -> torch.Tensor:
        """
        Returns scalar loss.
        All embeddings are assumed L2-normalised.
        """
        B, D = q.shape

        # ── Positive logits ──────────────────────────────────────────────────
        pos_logits = (q * k_pos).sum(dim=-1, keepdim=True) / self.tau  # (B, 1)

        # ── Negative logits ──────────────────────────────────────────────────
        neg_list = []

        # Hard negatives from sampler
        if k_neg is not None:
            if k_neg.dim() == 2:
                # (B*K, D) → (B, K, D)
                K = k_neg.shape[0] // B
                k_neg = k_neg.view(B, K, D)
            # (B, K, D) × (B, D, 1) → (B, K)
            hard_logits = torch.bmm(k_neg, q.unsqueeze(-1)).squeeze(-1) / self.tau
            neg_list.append(hard_logits)

        # In-batch negatives (other batch positives)
        if self.use_inbatch:
            # (B, D) × (D, B) → (B, B), mask diagonal
            inbatch_logits = q @ k_pos.T / self.tau              # (B, B)
            mask = ~torch.eye(B, dtype=torch.bool, device=q.device)
            inbatch_neg = inbatch_logits[mask].view(B, B - 1)    # (B, B-1)
            neg_list.append(inbatch_neg)

        if len(neg_list) == 0:
            raise ValueError("GeoNCELoss requires at least one source of negatives. "
                             "Either pass k_neg or set use_inbatch_negatives=True.")

        all_neg_logits = torch.cat(neg_list, dim=1)              # (B, N_neg)

        # ── InfoNCE ──────────────────────────────────────────────────────────
        # log_softmax over [pos, neg1, neg2, ...]
        logits = torch.cat([pos_logits, all_neg_logits], dim=1)  # (B, 1+N_neg)
        labels = torch.zeros(B, dtype=torch.long, device=q.device)  # class 0 = positive
        loss = F.cross_entropy(logits, labels)
        return loss


# ─────────────────────────────────────────────────────────────────────────────
# 2. Hard-Margin Triplet Loss
# ─────────────────────────────────────────────────────────────────────────────

class TripletLoss(nn.Module):
    r"""
    Hard-margin triplet loss (batch-hard variant).

        L = mean(max(d(q, k+) - d(q, k-) + margin, 0))

    where d is L2 distance on normalised embeddings.

    Parameters
    ----------
    margin : float
        Minimum distance gap between positive and negative pair.
    hard_mining : bool
        If True, mine the hardest positive/negative in the batch.
    """

    def __init__(self, margin: float = 0.3, hard_mining: bool = True):
        super().__init__()
        self.margin      = margin
        self.hard_mining = hard_mining

    def forward(
        self,
        q: torch.Tensor,        # (B, D) street embeddings
        k_pos: torch.Tensor,    # (B, D) positive satellite embeddings
        k_neg: torch.Tensor,    # (B*K, D) or (B, K, D) negative satellite embeddings
    ) -> torch.Tensor:
        B, D = q.shape

        if k_neg.dim() == 2:
            K = k_neg.shape[0] // B
            k_neg = k_neg.view(B, K, D)

        # L2 distance (on L2-normalised vecs: d = sqrt(2 - 2cos) ≈ 2 - 2cos for small d)
        # Using cosine distance for stability: d = 1 - cosine_sim
        d_pos = 1.0 - (q * k_pos).sum(dim=-1)                      # (B,)

        # (B, K) negative distances
        d_neg = 1.0 - torch.bmm(k_neg, q.unsqueeze(-1)).squeeze(-1) # (B, K)

        if self.hard_mining:
            hardest_neg_dist, _ = d_neg.min(dim=1)                   # (B,) — closest (hardest)
        else:
            hardest_neg_dist = d_neg.mean(dim=1)

        triplet = F.relu(d_pos - hardest_neg_dist + self.margin)
        return triplet.mean()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Combined Loss
# ─────────────────────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    λ * GeoNCELoss + (1 - λ) * TripletLoss

    Parameters
    ----------
    lambda_nce : float
        Weight on the NCE term (0 → pure triplet, 1 → pure NCE).
    """

    def __init__(
        self,
        temperature: float = 0.07,
        margin: float = 0.3,
        lambda_nce: float = 0.5,
    ):
        super().__init__()
        self.nce     = GeoNCELoss(temperature)
        self.triplet = TripletLoss(margin)
        self.lam     = lambda_nce

    def forward(
        self,
        q: torch.Tensor,
        k_pos: torch.Tensor,
        k_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        l_nce     = self.nce(q, k_pos, k_neg)
        if k_neg is not None:
            l_triplet = self.triplet(q, k_pos, k_neg)
        else:
            l_triplet = torch.tensor(0.0, device=q.device)
        return self.lam * l_nce + (1 - self.lam) * l_triplet


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_loss(cfg: dict) -> nn.Module:
    loss_type = cfg.get("type", "geo_nce")
    tau       = cfg.get("temperature", 0.07)
    margin    = cfg.get("margin", 0.3)
    lam       = cfg.get("lambda_triplet", 0.5)

    if loss_type == "geo_nce":
        return GeoNCELoss(temperature=tau)
    elif loss_type == "triplet":
        return TripletLoss(margin=margin)
    elif loss_type == "combined":
        return CombinedLoss(temperature=tau, margin=margin, lambda_nce=lam)
    else:
        raise ValueError(f"Unknown loss type: {loss_type!r}")

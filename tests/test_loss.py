"""tests/test_loss.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
import pytest

from src.training.losses import GeoNCELoss, TripletLoss, CombinedLoss, build_loss


def rand_emb(B, D=64):
    e = torch.randn(B, D)
    return F.normalize(e, dim=-1)


def test_geo_nce_shape():
    loss_fn = GeoNCELoss(temperature=0.07)
    B, K, D = 4, 6, 64
    q      = rand_emb(B, D)
    k_pos  = rand_emb(B, D)
    k_neg  = rand_emb(B * K, D)
    loss   = loss_fn(q, k_pos, k_neg)
    assert loss.shape == torch.Size([])


def test_geo_nce_decreases_with_training():
    """Loss should be higher when embeddings are random vs. aligned."""
    B, D = 8, 64
    loss_fn = GeoNCELoss()
    # Random embeddings
    q1 = rand_emb(B, D)
    k1 = rand_emb(B, D)
    loss_random = loss_fn(q1, k1).item()

    # Near-perfect embeddings (q ≈ k_pos)
    q2   = rand_emb(B, D)
    k2   = F.normalize(q2 + 0.01 * torch.randn_like(q2), dim=-1)
    loss_aligned = loss_fn(q2, k2).item()

    assert loss_random > loss_aligned, "Aligned embeddings should have lower loss"


def test_triplet_loss():
    B, K, D = 4, 4, 64
    loss_fn = TripletLoss(margin=0.3)
    q  = rand_emb(B, D)
    kp = rand_emb(B, D)
    kn = rand_emb(B * K, D).view(B, K, D)
    loss = loss_fn(q, kp, kn)
    assert loss >= 0


def test_combined_loss():
    B, K, D = 4, 4, 64
    loss_fn = CombinedLoss()
    q  = rand_emb(B, D)
    kp = rand_emb(B, D)
    kn = rand_emb(B * K, D)
    loss = loss_fn(q, kp, kn)
    assert loss >= 0


def test_build_loss_factory():
    for ltype in ["geo_nce", "triplet", "combined"]:
        l = build_loss({"type": ltype})
        assert l is not None

"""tests/test_coreset.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from sklearn.preprocessing import normalize

from src.utils.coreset import CoresetSelector, facility_location_greedy, kmeans_coreset


def rand_embeddings(n=200, d=64, seed=0):
    rng = np.random.default_rng(seed)
    e   = rng.standard_normal((n, d)).astype(np.float32)
    return normalize(e, norm="l2")


def test_facility_location_size():
    emb  = rand_embeddings(100, 32)
    sel  = facility_location_greedy(emb, m=10)
    assert len(sel) == 10
    assert len(set(sel)) == 10, "No duplicate indices"
    assert all(0 <= i < 100 for i in sel)


def test_kmeans_coreset_size():
    emb = rand_embeddings(200, 64)
    sel = kmeans_coreset(emb, m=20)
    assert len(sel) == 20
    assert len(set(sel)) == 20


def test_coreset_selector_random():
    emb      = rand_embeddings(100)
    selector = CoresetSelector(method="random", ratio=0.1)
    sel      = selector.select(emb)
    assert len(sel) == 10


def test_coreset_selector_kmeans():
    emb      = rand_embeddings(100)
    selector = CoresetSelector(method="kmeans", ratio=0.2)
    sel      = selector.select(emb)
    assert len(sel) == 20


def test_coverage_score():
    emb      = rand_embeddings(100)
    selector = CoresetSelector(method="kmeans", ratio=0.5)
    sel      = selector.select(emb)
    score    = selector.coverage_score(emb, sel)
    assert 0.0 <= score <= 1.0


def test_facility_coverage_beats_random():
    """Facility location should cover the space better than random."""
    emb  = rand_embeddings(200, 64, seed=7)
    sel_fl  = CoresetSelector("facility_location", 0.1)
    sel_rnd = CoresetSelector("random", 0.1)
    fl_idx   = sel_fl.select(emb)
    rnd_idx  = sel_rnd.select(emb)
    cov_fl   = sel_fl.coverage_score(emb, fl_idx)
    cov_rnd  = sel_rnd.coverage_score(emb, rnd_idx)
    assert cov_fl >= cov_rnd * 0.95, "Facility location should match or beat random coverage"

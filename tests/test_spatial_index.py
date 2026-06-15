"""tests/test_spatial_index.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from src.data.spatial_index import SpatialIndex, auto_utm_epsg


def make_index(n=100, method="brute"):
    rng = np.random.default_rng(0)
    lats = rng.uniform(30.0, 45.0, n)
    lons = rng.uniform(-110.0, -80.0, n)
    return SpatialIndex(lats, lons, method=method), lats, lons


def test_auto_utm():
    epsg = auto_utm_epsg(40.0, -105.0)
    assert epsg.startswith("EPSG:")


def test_brute_query_radius():
    idx, lats, lons = make_index(200, "brute")
    result = idx.query_radius(lats[0], lons[0], radius_m=1e6)
    assert len(result) > 0
    assert 0 in result  # anchor should be in radius


def test_brute_query_beyond():
    idx, lats, lons = make_index(200, "brute")
    near  = set(idx.query_radius(lats[0], lons[0], 1e6))
    far   = set(idx.query_beyond(lats[0], lons[0], 1e6))
    assert len(near & far) == 0, "Near and far sets must not overlap"
    # Together they should cover all indices
    assert len(near | far) == 200


def test_rtree_matches_brute():
    pytest.importorskip("rtree")
    rng  = np.random.default_rng(1)
    lats = rng.uniform(30.0, 45.0, 500)
    lons = rng.uniform(-110.0, -80.0, 500)
    b    = SpatialIndex(lats, lons, method="brute")
    r    = SpatialIndex(lats, lons, method="rtree")
    q_lat, q_lon = float(lats[42]), float(lons[42])
    rad = 200_000   # 200 km
    b_res = set(b.query_radius(q_lat, q_lon, rad))
    r_res = set(r.query_radius(q_lat, q_lon, rad))
    assert b_res == r_res, "R-tree and brute-force should return identical results"


def test_pairwise_distances():
    idx, _, _ = make_index(10, "brute")
    D = idx.pairwise_distances()
    assert D.shape == (10, 10)
    assert np.allclose(np.diag(D), 0), "Self-distance should be 0"
    assert (D >= 0).all()

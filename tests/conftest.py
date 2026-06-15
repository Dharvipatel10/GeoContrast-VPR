"""
conftest.py
───────────
Shared pytest fixtures for GeoContrast-VPR tests.

All tests can use these fixtures via dependency injection:

    def test_something(small_spatial_index, rand_embeddings_64d):
        ...
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest

# ── Optional torch ────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ─────────────────────────────────────────────────────────────────────────────
# GPS fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def us_gps_100():
    """100 random GPS points in continental US."""
    rng  = np.random.default_rng(42)
    lats = rng.uniform(30.0, 45.0, 100)
    lons = rng.uniform(-110.0, -80.0, 100)
    return lats, lons


@pytest.fixture(scope="session")
def us_gps_500():
    rng  = np.random.default_rng(1)
    lats = rng.uniform(25.0, 49.0, 500)
    lons = rng.uniform(-124.0, -66.0, 500)
    return lats, lons


# ─────────────────────────────────────────────────────────────────────────────
# Spatial index fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def small_spatial_index(us_gps_100):
    from src.data.spatial_index import SpatialIndex
    lats, lons = us_gps_100
    return SpatialIndex(lats, lons, method="brute")


@pytest.fixture(scope="session")
def rtree_spatial_index(us_gps_500):
    pytest.importorskip("rtree")
    from src.data.spatial_index import SpatialIndex
    lats, lons = us_gps_500
    return SpatialIndex(lats, lons, method="rtree")


# ─────────────────────────────────────────────────────────────────────────────
# Embedding fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def rand_embeddings_64d():
    """(200, 64) L2-normalised float32 embeddings."""
    from sklearn.preprocessing import normalize
    rng = np.random.default_rng(7)
    e   = rng.standard_normal((200, 64)).astype(np.float32)
    return normalize(e, norm="l2")


@pytest.fixture(scope="session")
def rand_embeddings_256d():
    from sklearn.preprocessing import normalize
    rng = np.random.default_rng(8)
    e   = rng.standard_normal((500, 256)).astype(np.float32)
    return normalize(e, norm="l2")


# ─────────────────────────────────────────────────────────────────────────────
# Torch tensor fixtures (skipped if torch not installed)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def torch_emb_batch():
    """(B=8, D=64) L2-normalised torch embeddings."""
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    e = torch.randn(8, 64)
    return F.normalize(e, dim=-1)


@pytest.fixture
def torch_neg_batch():
    """(B*K=32, D=64) L2-normalised negative embeddings."""
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    e = torch.randn(32, 64)
    return F.normalize(e, dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def synthetic_dataset():
    """Small synthetic cross-view dataset (no disk I/O)."""
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    from src.data.dataset import SyntheticCrossViewDataset
    return SyntheticCrossViewDataset(n_samples=64, image_size=32, n_negatives=4)


@pytest.fixture(scope="session")
def synthetic_train_loader(synthetic_dataset):
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    from torch.utils.data import DataLoader
    return DataLoader(synthetic_dataset, batch_size=8, shuffle=False)


# ─────────────────────────────────────────────────────────────────────────────
# Model fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def tiny_model():
    """Tiny DualStreamVPR (CNN backbone, no timm) for fast tests."""
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    from src.models.dual_stream import DualStreamVPR
    # timm unavailable → falls back to SimpleCNNBackbone
    return DualStreamVPR(
        backbone_name="vit_base_patch16_224",
        pretrained=False,
        embedding_dim=64,
        projection_hidden_dim=128,
        projection_layers=2,
    )

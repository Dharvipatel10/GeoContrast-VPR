"""
geo_utils.py
────────────
GPS / geospatial utility functions used throughout GeoContrast-VPR.

Functions
─────────
  haversine_distance   : great-circle distance (metres) between two GPS points
  haversine_matrix     : all-pairs distance matrix
  gps_to_utm           : convert lat/lon arrays → UTM easting/northing
  utm_to_gps           : inverse
  bearing              : compass bearing between two GPS points
  bounding_box         : axis-aligned bounding box around a set of GPS points
  jitter_gps           : add small random offset to GPS (data augmentation)
  cluster_gps_kmeans   : cluster GPS points and return centroid coordinates
  coverage_radius      : mean distance from each point to its nearest neighbour
  h3_encode / h3_decode: H3 cell encoding (graceful no-op if h3 not installed)
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Optional dependencies ─────────────────────────────────────────────────────
try:
    from pyproj import Transformer
    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False
    logger.warning("pyproj not installed — UTM conversion unavailable.")

try:
    import h3 as h3lib
    HAS_H3 = True
except ImportError:
    HAS_H3 = False

# Earth radius (metres)
_R = 6_371_000.0


# ─────────────────────────────────────────────────────────────────────────────
# Haversine distance
# ─────────────────────────────────────────────────────────────────────────────

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Great-circle distance in metres between two GPS points (WGS84).

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float  (degrees)

    Returns
    -------
    distance : float  (metres)
    """
    φ1 = math.radians(lat1)
    φ2 = math.radians(lat2)
    Δφ = math.radians(lat2 - lat1)
    Δλ = math.radians(lon2 - lon1)

    a = math.sin(Δφ / 2) ** 2 + math.cos(φ1) * math.cos(φ2) * math.sin(Δλ / 2) ** 2
    return _R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def haversine_matrix(
    lats: np.ndarray,
    lons: np.ndarray,
    lats2: Optional[np.ndarray] = None,
    lons2: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Vectorised haversine distance matrix.

    If lats2/lons2 are None, computes all-pairs (N×N) matrix.
    Otherwise computes N×M cross-distance matrix.

    Returns
    -------
    D : (N, N) or (N, M) float64 array in metres
    """
    lats  = np.asarray(lats,  dtype=np.float64)
    lons  = np.asarray(lons,  dtype=np.float64)
    lats2 = np.asarray(lats2, dtype=np.float64) if lats2 is not None else lats
    lons2 = np.asarray(lons2, dtype=np.float64) if lons2 is not None else lons

    φ1 = np.radians(lats)[:, None]
    φ2 = np.radians(lats2)[None, :]
    Δφ = φ2 - φ1
    Δλ = np.radians(lons2)[None, :] - np.radians(lons)[:, None]

    a = np.sin(Δφ / 2) ** 2 + np.cos(φ1) * np.cos(φ2) * np.sin(Δλ / 2) ** 2
    return _R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ─────────────────────────────────────────────────────────────────────────────
# UTM Projection
# ─────────────────────────────────────────────────────────────────────────────

def auto_utm_zone(lat: float, lon: float) -> str:
    """Return EPSG code of the UTM zone covering (lat, lon)."""
    zone        = int((lon + 180) / 6) + 1
    hemisphere  = "326" if lat >= 0 else "327"
    return f"EPSG:{hemisphere}{zone:02d}"


def gps_to_utm(
    lats: np.ndarray,
    lons: np.ndarray,
    epsg: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Convert WGS84 lat/lon → UTM easting (x) / northing (y) in metres.

    Parameters
    ----------
    lats, lons : (N,) arrays in degrees
    epsg       : UTM EPSG code (auto-detected from centroid if None)

    Returns
    -------
    xs   : (N,) easting  in metres
    ys   : (N,) northing in metres
    epsg : str  EPSG code used
    """
    if not HAS_PYPROJ:
        # Approximate flat-earth conversion (±1% error within ~500 km)
        lat0 = float(np.median(lats))
        lon0 = float(np.median(lons))
        cos_lat = math.cos(math.radians(lat0))
        xs = (np.asarray(lons) - lon0) * cos_lat * (_R * math.pi / 180)
        ys = (np.asarray(lats) - lat0) * (_R * math.pi / 180)
        epsg = "flat_earth_approx"
        return xs, ys, epsg

    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    if epsg is None:
        epsg = auto_utm_zone(float(np.median(lats)), float(np.median(lons)))
    t = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    xs, ys = t.transform(lons, lats)
    return xs.astype(np.float64), ys.astype(np.float64), epsg


def utm_to_gps(
    xs: np.ndarray,
    ys: np.ndarray,
    epsg: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert UTM easting/northing → WGS84 lat/lon."""
    if not HAS_PYPROJ or epsg == "flat_earth_approx":
        raise RuntimeError("UTM→GPS requires pyproj and a valid EPSG code.")
    t = Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
    lons, lats = t.transform(xs, ys)
    return np.asarray(lats), np.asarray(lons)


# ─────────────────────────────────────────────────────────────────────────────
# Geometric utilities
# ─────────────────────────────────────────────────────────────────────────────

def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compass bearing (degrees, 0=North, clockwise) from point 1 to point 2.
    """
    φ1 = math.radians(lat1)
    φ2 = math.radians(lat2)
    Δλ = math.radians(lon2 - lon1)
    x  = math.sin(Δλ) * math.cos(φ2)
    y  = math.cos(φ1) * math.sin(φ2) - math.sin(φ1) * math.cos(φ2) * math.cos(Δλ)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def bounding_box(
    lats: np.ndarray,
    lons: np.ndarray,
    padding_m: float = 0.0,
) -> Tuple[float, float, float, float]:
    """
    Axis-aligned bounding box.

    Returns
    -------
    (min_lat, min_lon, max_lat, max_lon) — expanded by padding_m metres.
    """
    lats = np.asarray(lats)
    lons = np.asarray(lons)
    pad_deg_lat = padding_m / _R * (180 / math.pi)
    pad_deg_lon = pad_deg_lat / math.cos(math.radians(float(lats.mean())))
    return (
        float(lats.min()) - pad_deg_lat,
        float(lons.min()) - pad_deg_lon,
        float(lats.max()) + pad_deg_lat,
        float(lons.max()) + pad_deg_lon,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GPS Data Augmentation
# ─────────────────────────────────────────────────────────────────────────────

def jitter_gps(
    lats: np.ndarray,
    lons: np.ndarray,
    max_noise_m: float = 10.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Add small random GPS noise to simulate GPS measurement error.

    Parameters
    ----------
    max_noise_m : float  — maximum offset in metres (uniform draw)

    Returns
    -------
    lats_noisy, lons_noisy : (N,) arrays
    """
    rng = np.random.default_rng(seed)
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)

    noise_m     = rng.uniform(-max_noise_m, max_noise_m, (len(lats), 2))
    noise_lat   = noise_m[:, 0] / _R * (180 / math.pi)
    noise_lon   = noise_m[:, 1] / (_R * np.cos(np.radians(lats))) * (180 / math.pi)
    return lats + noise_lat, lons + noise_lon


# ─────────────────────────────────────────────────────────────────────────────
# GPS Clustering
# ─────────────────────────────────────────────────────────────────────────────

def cluster_gps_kmeans(
    lats: np.ndarray,
    lons: np.ndarray,
    n_clusters: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    K-Means clustering of GPS coordinates.

    Returns
    -------
    labels          : (N,) int cluster assignment per point
    centroid_lats   : (K,) float centroid latitudes
    centroid_lons   : (K,) float centroid longitudes
    """
    from sklearn.cluster import KMeans

    coords = np.stack([lats, lons], axis=1)
    km     = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(coords)
    return labels, km.cluster_centers_[:, 0], km.cluster_centers_[:, 1]


def coverage_radius(lats: np.ndarray, lons: np.ndarray) -> float:
    """
    Mean nearest-neighbour distance in metres.

    A proxy for spatial coverage density — lower = denser dataset.
    Uses haversine_matrix with O(N²) complexity; sample if N > 5000.
    """
    lats = np.asarray(lats)
    lons = np.asarray(lons)

    if len(lats) > 5000:
        rng  = np.random.default_rng(0)
        idx  = rng.choice(len(lats), 5000, replace=False)
        lats, lons = lats[idx], lons[idx]

    D   = haversine_matrix(lats, lons)
    np.fill_diagonal(D, np.inf)
    return float(D.min(axis=1).mean())


# ─────────────────────────────────────────────────────────────────────────────
# H3 Utilities
# ─────────────────────────────────────────────────────────────────────────────

def h3_encode(lat: float, lon: float, resolution: int = 9) -> str:
    """Encode (lat, lon) to H3 cell string at given resolution."""
    if not HAS_H3:
        # Fallback: grid cell string using rounded coords
        scale = 10 ** (resolution - 5)
        return f"{int(lat*scale):+d}_{int(lon*scale):+d}"
    return h3lib.geo_to_h3(lat, lon, resolution)


def h3_decode(cell: str) -> Tuple[float, float]:
    """Decode H3 cell string → (lat, lon) centroid."""
    if not HAS_H3:
        parts = cell.split("_")
        return float(parts[0]) / 1000, float(parts[1]) / 1000
    return h3lib.h3_to_geo(cell)


def h3_encode_batch(
    lats: np.ndarray,
    lons: np.ndarray,
    resolution: int = 9,
) -> List[str]:
    """Batch encode GPS arrays to H3 cell strings."""
    return [h3_encode(float(la), float(lo), resolution) for la, lo in zip(lats, lons)]

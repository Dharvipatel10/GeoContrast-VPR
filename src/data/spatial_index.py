"""
spatial_index.py
────────────────
Spatial indexing for satellite image coordinates.

Supports:
  - R-tree index (exact bounding-box queries, fast range search)
  - Uber H3 grid index (approximate hexagonal cells)
  - WGS84 → UTM projection for true metric distances in meters

Usage:
    idx = SpatialIndex(lats, lons, method="rtree")
    neighbors = idx.query_radius(lat, lon, radius_m=5000)
    far_away  = idx.query_beyond(lat, lon, min_dist_m=5000)
"""

from __future__ import annotations

import logging
import warnings
from typing import List, Tuple, Optional

import numpy as np
try:
    import geopandas as gpd
    from shapely.geometry import Point
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False
    gpd = None
try:
    from pyproj import Transformer, CRS
    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False
    Transformer = None

logger = logging.getLogger(__name__)

try:
    from rtree import index as rtree_index
    HAS_RTREE = True
except ImportError:
    HAS_RTREE = False
    warnings.warn("rtree not installed. R-tree index unavailable.")

try:
    import h3
    HAS_H3 = True
except ImportError:
    HAS_H3 = False
    warnings.warn("h3 not installed. H3 index unavailable.")


# ─────────────────────────────────────────────────────────────────────────────
# UTM Auto-Detection
# ─────────────────────────────────────────────────────────────────────────────

def auto_utm_epsg(lat: float, lon: float) -> str:
    """Return the EPSG code of the UTM zone covering (lat, lon)."""
    zone = int((lon + 180) / 6) + 1
    hemisphere = "326" if lat >= 0 else "327"
    return f"EPSG:{hemisphere}{zone:02d}"


def build_utm_transformer(lats: np.ndarray, lons: np.ndarray):
    """Build a pyproj Transformer from WGS84 → best-fit UTM for the dataset."""
    center_lat = float(np.median(lats))
    center_lon = float(np.median(lons))
    utm_epsg   = auto_utm_epsg(center_lat, center_lon)
    logger.info("Auto-selected CRS: %s (centre lat=%.4f lon=%.4f)",
                utm_epsg, center_lat, center_lon)
    if HAS_PYPROJ:
        return Transformer.from_crs("EPSG:4326", utm_epsg, always_xy=True)
    else:
        # Flat-earth approximation transformer object
        import math
        cos_lat = math.cos(math.radians(center_lat))
        R = 6_371_000.0
        class _FlatTransformer:
            def __init__(self, lat0, lon0, cos_lat, R):
                self._lat0=lat0; self._lon0=lon0; self._cos=cos_lat; self._R=R
            def transform(self, lons, lats):
                import numpy as np
                xs = (np.asarray(lons)-self._lon0)*self._cos*(self._R*3.14159265/180)
                ys = (np.asarray(lats)-self._lat0)*(self._R*3.14159265/180)
                return xs, ys
        return _FlatTransformer(center_lat, center_lon, cos_lat, R)


# ─────────────────────────────────────────────────────────────────────────────
# Core Class
# ─────────────────────────────────────────────────────────────────────────────

class SpatialIndex:
    """
    Spatial index over a collection of GPS-tagged images.

    Parameters
    ----------
    lats, lons : array-like, shape (N,)
        Latitude and longitude of each image (WGS84).
    method : {"rtree", "h3", "brute"}
        Indexing backend.
    h3_resolution : int
        H3 resolution (0–15). Resolution 9 ≈ 174 m edge length.
    """

    def __init__(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        method: str = "rtree",
        h3_resolution: int = 9,
    ):
        self.lats = np.asarray(lats, dtype=np.float64)
        self.lons = np.asarray(lons, dtype=np.float64)
        self.n    = len(self.lats)
        self.method = method
        self.h3_resolution = h3_resolution

        # Build UTM transformer for metric distance calculations
        self._utm = build_utm_transformer(self.lats, self.lons)
        self._xs, self._ys = self._utm.transform(self.lons, self.lats)  # metres

        if method == "rtree":
            self._build_rtree()
        elif method == "h3":
            self._build_h3()
        elif method == "brute":
            pass  # no pre-build needed
        else:
            raise ValueError(f"Unknown spatial index method: {method!r}")

        logger.info("SpatialIndex built: method=%s, n=%d", method, self.n)

    # ── R-tree ───────────────────────────────────────────────────────────────

    def _build_rtree(self):
        if not HAS_RTREE:
            raise RuntimeError("rtree package is required for method='rtree'")
        p = rtree_index.Property()
        p.dimension = 2
        self._rtree = rtree_index.Index(properties=p)
        for i, (x, y) in enumerate(zip(self._xs, self._ys)):
            self._rtree.insert(i, (x, y, x, y))

    def _rtree_query_box(self, x: float, y: float, radius_m: float) -> List[int]:
        """Bounding-box query in UTM (overestimates — refine with true distance)."""
        return list(self._rtree.intersection(
            (x - radius_m, y - radius_m, x + radius_m, y + radius_m)
        ))

    # ── H3 ───────────────────────────────────────────────────────────────────

    def _build_h3(self):
        if not HAS_H3:
            raise RuntimeError("h3 package is required for method='h3'")
        self._h3_cells: dict[str, List[int]] = {}
        for i, (lat, lon) in enumerate(zip(self.lats, self.lons)):
            cell = h3.geo_to_h3(lat, lon, self.h3_resolution)
            self._h3_cells.setdefault(cell, []).append(i)
        self._h3_image_cells = [
            h3.geo_to_h3(lat, lon, self.h3_resolution)
            for lat, lon in zip(self.lats, self.lons)
        ]

    def _h3_neighbors(self, lat: float, lon: float, k_rings: int) -> List[int]:
        cell = h3.geo_to_h3(lat, lon, self.h3_resolution)
        ring_cells = h3.k_ring(cell, k_rings)
        idxs = []
        for c in ring_cells:
            idxs.extend(self._h3_cells.get(c, []))
        return idxs

    # ── Public API ────────────────────────────────────────────────────────────

    def utm_distance(self, idx_a: int, idx_b: int) -> float:
        """Euclidean distance in metres between two indexed images."""
        dx = self._xs[idx_a] - self._xs[idx_b]
        dy = self._ys[idx_a] - self._ys[idx_b]
        return float(np.hypot(dx, dy))

    def utm_distance_to_point(self, x: float, y: float, idx: int) -> float:
        dx = x - self._xs[idx]
        dy = y - self._ys[idx]
        return float(np.hypot(dx, dy))

    def query_radius(self, lat: float, lon: float, radius_m: float) -> List[int]:
        """Return indices of images within `radius_m` metres of (lat, lon)."""
        qx, qy = self._utm.transform(lon, lat)

        if self.method == "rtree":
            candidates = self._rtree_query_box(qx, qy, radius_m)
        elif self.method == "h3":
            # rough k_rings estimate: edge ≈ 174 m at res=9
            edge_m = h3.edge_length(self.h3_resolution, unit="m")
            k = max(1, int(np.ceil(radius_m / edge_m)))
            candidates = self._h3_neighbors(lat, lon, k)
        else:
            candidates = list(range(self.n))

        # Exact distance filter
        return [
            i for i in candidates
            if self.utm_distance_to_point(qx, qy, i) <= radius_m
        ]

    def query_beyond(self, lat: float, lon: float, min_dist_m: float) -> List[int]:
        """Return indices of images farther than `min_dist_m` metres from (lat, lon)."""
        qx, qy = self._utm.transform(lon, lat)

        if self.method == "rtree":
            # Query everything NOT in the close bounding box
            all_close = set(self._rtree_query_box(qx, qy, min_dist_m))
            candidates = [i for i in range(self.n) if i not in all_close]
            # Also include close candidates that passed box but fail true dist
            candidates += [
                i for i in all_close
                if self.utm_distance_to_point(qx, qy, i) > min_dist_m
            ]
        elif self.method == "h3":
            near = set(self.query_radius(lat, lon, min_dist_m))
            candidates = [i for i in range(self.n) if i not in near]
        else:
            candidates = [
                i for i in range(self.n)
                if self.utm_distance_to_point(qx, qy, i) > min_dist_m
            ]

        return candidates

    def to_geodataframe(self):
        """Export index as a GeoDataFrame (requires geopandas)."""
        if not HAS_GEOPANDAS:
            raise RuntimeError("geopandas not installed.")
        from shapely.geometry import Point
        geometry = [Point(lon, lat) for lon, lat in zip(self.lons, self.lats)]
        return gpd.GeoDataFrame(
            {"idx": range(self.n), "lat": self.lats, "lon": self.lons},
            geometry=geometry,
            crs="EPSG:4326",
        )

    # ── Batch distance matrix ─────────────────────────────────────────────────

    def pairwise_distances(self, indices: Optional[List[int]] = None) -> np.ndarray:
        """
        Return NxN UTM distance matrix (metres).
        If `indices` provided, returns len(indices)×len(indices) sub-matrix.
        """
        if indices is not None:
            xs = self._xs[indices]
            ys = self._ys[indices]
        else:
            xs = self._xs
            ys = self._ys
        diff_x = xs[:, None] - xs[None, :]
        diff_y = ys[:, None] - ys[None, :]
        return np.sqrt(diff_x**2 + diff_y**2)

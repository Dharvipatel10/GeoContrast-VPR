#!/usr/bin/env python3
"""
benchmark_spatial.py
─────────────────────
Benchmark: R-tree spatial querying vs brute-force O(N) distance computation.

Measures query latency (ms) at various dataset sizes and plots the speedup.

Usage:
    python scripts/benchmark_spatial.py
    python scripts/benchmark_spatial.py --sizes 100 1000 5000 10000 50000
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.spatial_index import SpatialIndex
from src.utils.visualization import plot_spatial_benchmark

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("benchmark")


# ─────────────────────────────────────────────────────────────────────────────

def brute_force_query(lats, lons, query_lat, query_lon, radius_m, utm_transformer):
    """Pure numpy distance computation — O(N)."""
    qx, qy = utm_transformer.transform(query_lon, query_lat)
    xs, ys = utm_transformer.transform(lons, lats)
    dists  = np.sqrt((xs - qx)**2 + (ys - qy)**2)
    return np.where(dists <= radius_m)[0].tolist()


def time_queries(fn, n_queries: int = 50) -> float:
    """Return mean query time in milliseconds."""
    times = []
    for _ in range(n_queries):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def run_benchmark(sizes: List[int], radius_m: float = 5000.0, n_queries: int = 50):
    rng = np.random.default_rng(42)

    results = []
    for N in sizes:
        logger.info("Benchmarking N=%d …", N)
        lats = rng.uniform(25.0, 49.0, N)
        lons = rng.uniform(-124.0, -66.0, N)

        # Build R-tree index
        idx = SpatialIndex(lats, lons, method="rtree")

        # Random query locations (within the dataset bbox)
        q_lats = rng.uniform(lats.min(), lats.max(), n_queries)
        q_lons = rng.uniform(lons.min(), lons.max(), n_queries)

        # Brute-force timing
        def bf_query():
            i = rng.integers(0, n_queries)
            return brute_force_query(
                lats, lons, q_lats[i], q_lons[i], radius_m, idx._utm
            )

        # R-tree timing
        def rtree_query():
            i = rng.integers(0, n_queries)
            return idx.query_radius(q_lats[i], q_lons[i], radius_m)

        t_bf    = time_queries(bf_query,    n_queries=n_queries)
        t_rtree = time_queries(rtree_query, n_queries=n_queries)
        speedup = t_bf / max(t_rtree, 1e-6)

        row = {
            "N":         N,
            "brute_ms":  round(t_bf, 3),
            "rtree_ms":  round(t_rtree, 3),
            "speedup":   round(speedup, 2),
        }
        results.append(row)

        print(f"  N={N:>7,}  brute={t_bf:7.2f}ms  rtree={t_rtree:7.2f}ms  "
              f"speedup={speedup:.1f}x")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes",    nargs="+", type=int,
                        default=[500, 1000, 2000, 5000, 10000])
    parser.add_argument("--radius",   type=float, default=5000.0,
                        help="Query radius in metres")
    parser.add_argument("--queries",  type=int, default=30,
                        help="Number of query iterations per size")
    parser.add_argument("--out_dir",  default="outputs/benchmark")
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  Spatial Query Benchmark: R-tree vs Brute-Force")
    print("═" * 60)
    print(f"  Radius: {args.radius:.0f} m | Queries per size: {args.queries}")
    print("─" * 60)

    results = run_benchmark(args.sizes, args.radius, args.queries)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    with open(out_dir / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    plot_spatial_benchmark(
        dataset_sizes=[r["N"]        for r in results],
        brute_times  =[r["brute_ms"] for r in results],
        rtree_times  =[r["rtree_ms"] for r in results],
        save_path    =str(out_dir / "spatial_benchmark.png"),
    )

    # Summary
    max_speedup = max(r["speedup"] for r in results)
    print("\n" + "═" * 60)
    print(f"  Max speedup: {max_speedup:.1f}×  (R-tree vs brute-force)")
    print(f"  Results saved to: {out_dir}")
    print("═" * 60)


if __name__ == "__main__":
    main()

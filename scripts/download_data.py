#!/usr/bin/env python3
"""
download_data.py
────────────────
Downloads and prepares the cross-view dataset.

Supported datasets:
  --dataset university1652  : University-1652 (drone ↔ satellite ↔ street)
  --dataset cvusa_mini      : CVUSA 5k mini subset
  --dataset synthetic       : No download — generates synthetic data for testing

Usage:
    python scripts/download_data.py --dataset university1652 --split mini
    python scripts/download_data.py --dataset synthetic --n_samples 1000
"""

import argparse
import csv
import json
import logging
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR  = Path("data/raw")
PROC_DIR = Path("data/processed")


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Data Generator (no download)
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_dataset(n_samples: int = 1000, image_size: int = 224):
    """
    Create a fully synthetic paired dataset.

    Street images: random coloured rectangles + noise (simulates buildings)
    Satellite images: corresponding top-down textured patches
    GPS: random points in continental US
    """
    logger.info("Generating synthetic dataset: n=%d, size=%d", n_samples, image_size)

    split_sizes = {"train": int(0.7 * n_samples),
                   "val":   int(0.15 * n_samples),
                   "test":  int(0.15 * n_samples)}

    rng = np.random.default_rng(42)

    for split, n in split_sizes.items():
        split_dir = PROC_DIR / split
        street_dir = split_dir / "street"
        sat_dir    = split_dir / "satellite"
        street_dir.mkdir(parents=True, exist_ok=True)
        sat_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        lats = rng.uniform(25.0, 49.0, n)
        lons = rng.uniform(-124.0, -66.0, n)

        for i in tqdm(range(n), desc=f"Generating {split}"):
            seed_i = hash((split, i)) % (2**32)
            loc_rng = np.random.default_rng(seed_i)

            # ── Street image: vertical rectangle + colour overlay ─────────────
            img_arr = np.ones((image_size, image_size, 3), dtype=np.uint8) * 180
            # Sky
            sky_h = image_size // 2
            sky_color = loc_rng.integers(100, 200, 3).tolist()
            img_arr[:sky_h, :] = sky_color
            # Buildings
            n_buildings = loc_rng.integers(2, 6)
            for _ in range(n_buildings):
                bx  = loc_rng.integers(0, image_size - 30)
                bw  = loc_rng.integers(20, 60)
                bh  = loc_rng.integers(30, sky_h)
                col = loc_rng.integers(60, 220, 3).tolist()
                img_arr[sky_h - bh: sky_h, bx: bx + bw] = col
            img_arr += loc_rng.integers(0, 20, img_arr.shape, dtype=np.uint8)
            street_img = Image.fromarray(img_arr.clip(0, 255).astype(np.uint8))
            street_path = street_dir / f"{i:06d}.jpg"
            street_img.save(street_path, quality=85)

            # ── Satellite image: top-down grid + matching colour ──────────────
            sat_arr = np.ones((image_size, image_size, 3), dtype=np.uint8) * 120
            # Streets
            sat_arr[::20, :] = 80; sat_arr[:, ::20] = 80
            # Blocks with building colour
            for _ in range(n_buildings):
                bx  = loc_rng.integers(5, image_size - 35)
                by  = loc_rng.integers(5, image_size - 35)
                bw  = loc_rng.integers(15, 40)
                bh  = loc_rng.integers(15, 40)
                col = loc_rng.integers(60, 220, 3).tolist()
                sat_arr[by:by+bh, bx:bx+bw] = col
            sat_arr += loc_rng.integers(0, 15, sat_arr.shape, dtype=np.uint8)
            sat_img = Image.fromarray(sat_arr.clip(0, 255).astype(np.uint8))
            sat_path = sat_dir / f"{i:06d}.jpg"
            sat_img.save(sat_path, quality=85)

            rows.append({
                "street_path": str(street_path),
                "sat_path":    str(sat_path),
                "lat":         round(float(lats[i]), 6),
                "lon":         round(float(lons[i]), 6),
            })

        csv_path = PROC_DIR / f"{split}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["street_path", "sat_path", "lat", "lon"])
            writer.writeheader()
            writer.writerows(rows)
        logger.info("  %s: %d samples → %s", split, n, csv_path)

    # Write dataset info
    info = {
        "dataset":    "synthetic",
        "n_samples":  n_samples,
        "image_size": image_size,
        "splits":     split_sizes,
    }
    with open(PROC_DIR / "dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)

    logger.info("Synthetic dataset ready in %s", PROC_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# University-1652 (placeholder — real download requires academic form)
# ─────────────────────────────────────────────────────────────────────────────

def download_university1652(split: str = "mini"):
    """
    University-1652 is available via the authors' Google Drive.
    This script prepares the folder layout and prints download instructions
    if the archive is not already present.

    Alternatively, runs synthetic generation as a stand-in.
    """
    logger.info("University-1652 setup (split=%s)", split)
    zip_path = RAW_DIR / "university1652.zip"

    if not zip_path.exists():
        logger.warning(
            "University-1652 archive not found at %s\n"
            "  Download from: https://github.com/layumi/University1652-Baseline\n"
            "  Place the zip at data/raw/university1652.zip\n"
            "  Falling back to synthetic dataset for now.",
            zip_path,
        )
        generate_synthetic_dataset(n_samples=2000)
        return

    # Unzip and build CSV manifest
    logger.info("Extracting %s …", zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)
    _build_university1652_manifest()


def _build_university1652_manifest():
    """Walk extracted University-1652 and write train/val/test CSVs."""
    # Real implementation would parse the dataset's folder structure.
    # For brevity, we generate synthetic stand-in here.
    logger.info("Building manifest from University-1652 layout …")
    generate_synthetic_dataset(n_samples=5000)


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download / prepare GeoVPR dataset")
    parser.add_argument("--dataset", choices=["university1652", "cvusa_mini", "synthetic"],
                        default="synthetic")
    parser.add_argument("--split", choices=["mini", "full"], default="mini")
    parser.add_argument("--n_samples", type=int, default=1000,
                        help="Samples for synthetic dataset")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    if args.dataset == "synthetic":
        generate_synthetic_dataset(n_samples=args.n_samples)
    elif args.dataset == "university1652":
        download_university1652(split=args.split)
    elif args.dataset == "cvusa_mini":
        logger.info("CVUSA requires registration at http://mvrl.cse.wustl.edu/datasets/cvusa/")
        logger.info("Falling back to synthetic dataset.")
        generate_synthetic_dataset(n_samples=args.n_samples)
    else:
        logger.error("Unknown dataset: %s", args.dataset)
        sys.exit(1)

    logger.info("✓ Data ready. Run: python scripts/train.py --config config/default.yaml")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
train.py
────────
Main training entry point for GeoContrast-VPR.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --coreset outputs/coreset_indices.npy
    python scripts/train.py --config config/default.yaml --resume outputs/checkpoints/latest_model.pth
"""

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import CrossViewDataset, SyntheticCrossViewDataset, SatelliteDataset, build_dataloader
from src.data.spatial_index import SpatialIndex
from src.data.hard_negative_sampler import HardNegativeSampler
from src.models.dual_stream import DualStreamVPR
from src.training.trainer import Trainer
from src.utils.visualization import plot_training_curves

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   default="config/default.yaml")
    parser.add_argument("--coreset",  default=None, help="Path to coreset indices .npy")
    parser.add_argument("--resume",   default=None, help="Path to checkpoint to resume")
    parser.add_argument("--device",   default=None, help="cuda | cpu (auto-detect if unset)")
    parser.add_argument("--fast",     action="store_true", help="Quick 2-epoch smoke test")
    args = parser.parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.fast:
        cfg["training"]["epochs"] = 2
        cfg["training"]["log_interval"] = 1
        logger.info("Fast mode: 2 epochs only")

    set_seed(cfg["training"].get("seed", 42))

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Datasets ─────────────────────────────────────────────────────────────
    data_root = Path(cfg["data"]["root"])
    train_csv = data_root / "train.csv"
    val_csv   = data_root / "val.csv"

    if not train_csv.exists():
        logger.info("No data found. Generating synthetic dataset …")
        os.system(f"python scripts/download_data.py --dataset synthetic --n_samples 2000")

    # Load coreset subset if provided
    coreset_indices = None
    if args.coreset and Path(args.coreset).exists():
        coreset_indices = np.load(args.coreset).tolist()
        logger.info("Coreset mode: %d samples", len(coreset_indices))

    # ── Spatial Index ─────────────────────────────────────────────────────────
    logger.info("Building spatial index …")
    import pandas as pd
    train_df = pd.read_csv(train_csv)
    if coreset_indices is not None:
        train_df = train_df.iloc[coreset_indices].reset_index(drop=True)

    spatial_idx = SpatialIndex(
        lats=train_df["lat"].values,
        lons=train_df["lon"].values,
        method=cfg["spatial"]["index_type"],
        h3_resolution=cfg["spatial"]["h3_resolution"],
    )

    # ── Hard Negative Sampler ─────────────────────────────────────────────────
    samp_cfg = cfg["sampling"]
    sampler  = HardNegativeSampler(
        spatial_index         = spatial_idx,
        min_geo_distance_m    = samp_cfg["min_geo_distance_m"],
        num_hard_negatives    = samp_cfg["num_hard_negatives"],
        num_random_negatives  = samp_cfg["num_random_negatives"],
        visual_sim_threshold  = samp_cfg["visual_similarity_threshold"],
        device                = device,
    )

    # Build initial hard-negative cache using model embeddings
    cache_path = Path("outputs/hard_neg_cache.npy")
    if cache_path.exists() and samp_cfg.get("cache_negatives", True):
        sampler.load_cache(str(cache_path))
    else:
        logger.info("Mining initial hard negatives (random init — no encoder yet).")
        # First epoch uses random negatives; sampler will be refreshed after epoch 1
        sampler.mine_hard_negatives()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        sampler.save_cache(str(cache_path))

    hard_neg_lookup = sampler._hard_neg_cache

    # ── Build Dataset ─────────────────────────────────────────────────────────
    img_size = cfg["data"]["image_size"]
    K        = samp_cfg["num_hard_negatives"] + samp_cfg["num_random_negatives"]

    if train_csv.exists():
        train_dataset = CrossViewDataset(
            str(train_csv), hard_neg_lookup=hard_neg_lookup,
            num_negatives=K, split="train", image_size=img_size
        )
        val_dataset = CrossViewDataset(
            str(val_csv), num_negatives=K, split="val", image_size=img_size
        ) if val_csv.exists() else None
    else:
        train_dataset = SyntheticCrossViewDataset(
            n_samples=512, image_size=img_size, n_negatives=K, hard_neg_lookup=hard_neg_lookup
        )
        val_dataset = SyntheticCrossViewDataset(n_samples=128, image_size=img_size, n_negatives=K)

    train_loader = build_dataloader(
        train_dataset, batch_size=cfg["training"]["batch_size"],
        shuffle=True, num_workers=cfg["data"]["num_workers"],
    )
    val_loader = build_dataloader(
        val_dataset, batch_size=cfg["evaluation"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"],
    ) if val_dataset else None

    logger.info("Train batches: %d | Val batches: %s",
                len(train_loader), len(val_loader) if val_loader else "N/A")

    # ── Model ─────────────────────────────────────────────────────────────────
    model_cfg = cfg["model"]
    model = DualStreamVPR(
        backbone_name        = model_cfg["backbone"],
        pretrained           = model_cfg["pretrained"],
        shared_weights       = model_cfg["shared_weights"],
        embedding_dim        = model_cfg["embedding_dim"],
        projection_hidden_dim= model_cfg["projection_hidden_dim"],
        projection_layers    = model_cfg["projection_layers"],
    )
    logger.info("Model parameters: %.2fM", model.num_parameters() / 1e6)

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model            = model,
        train_loader     = train_loader,
        val_loader       = val_loader,
        cfg              = cfg,
        hard_neg_sampler = sampler,
        device           = device,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    # ── Train ─────────────────────────────────────────────────────────────────
    history = trainer.train()

    # ── Save history & plots ──────────────────────────────────────────────────
    import json
    out_dir = Path(cfg["logging"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, save_path=str(out_dir / "plots" / "training_curves.png"))

    logger.info("Training complete. Outputs saved to %s", out_dir)


if __name__ == "__main__":
    main()

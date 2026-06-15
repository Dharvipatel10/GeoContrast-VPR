#!/usr/bin/env python3
"""
build_coreset.py
────────────────
Select a coreset from the training set using a trained model's embeddings.

Usage:
    python scripts/build_coreset.py --checkpoint outputs/checkpoints/best_model.pth
    python scripts/build_coreset.py --checkpoint outputs/checkpoints/best_model.pth \\
        --method kmeans --ratio 0.1
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import CrossViewDataset, SyntheticCrossViewDataset, SatelliteDataset, build_dataloader
from src.models.dual_stream import DualStreamVPR
from src.utils.coreset import CoresetSelector
from src.utils.visualization import plot_coreset_comparison

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("coreset")


@torch.no_grad()
def extract_all_embeddings(model, dataset, device, batch_size=64):
    """Return (N, D) embedding array for the entire dataset."""
    from torch.utils.data import DataLoader
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    embs = []
    for batch in loader:
        if isinstance(batch, dict):
            imgs = batch["sat_pos"].to(device)
        elif isinstance(batch, (list, tuple)):
            imgs = batch[0].to(device)
        else:
            imgs = batch.to(device)
        e = model.encode_satellite(imgs)
        embs.append(e.cpu().numpy())
    return np.vstack(embs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config",     default="config/default.yaml")
    parser.add_argument("--method",     default="facility_location",
                        choices=["facility_location", "kmeans", "random"])
    parser.add_argument("--ratio",      type=float, default=0.1)
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["coreset"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    mc = cfg["model"]
    model = DualStreamVPR(
        backbone_name=mc["backbone"], pretrained=False,
        shared_weights=mc["shared_weights"],
        embedding_dim=mc["embedding_dim"],
        projection_hidden_dim=mc["projection_hidden_dim"],
        projection_layers=mc["projection_layers"],
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    logger.info("Loaded checkpoint (epoch %d)", ckpt.get("epoch", "?"))

    # ── Dataset ───────────────────────────────────────────────────────────────
    data_root = Path(cfg["data"]["root"])
    train_csv = data_root / "train.csv"
    img_size  = cfg["data"]["image_size"]

    if train_csv.exists():
        train_dataset = CrossViewDataset(str(train_csv), split="train", image_size=img_size)
    else:
        logger.warning("No CSV found — using synthetic dataset.")
        train_dataset = SyntheticCrossViewDataset(n_samples=512, image_size=64)

    # ── Extract embeddings ────────────────────────────────────────────────────
    logger.info("Extracting training set embeddings …")
    embeddings = extract_all_embeddings(model, train_dataset, device)
    logger.info("Embeddings shape: %s", embeddings.shape)

    np.save(out_dir / "train_embeddings.npy", embeddings)

    # ── Select coreset ────────────────────────────────────────────────────────
    selector = CoresetSelector(method=args.method, ratio=args.ratio)
    selected = selector.select(embeddings)

    coverage = selector.coverage_score(embeddings, selected)
    logger.info("Coverage score: %.4f (higher = better)", coverage)

    np.save(out_dir / "coreset_indices.npy", np.array(selected))
    logger.info("Coreset saved: %d / %d samples (%.1f%%)",
                len(selected), len(embeddings), 100 * len(selected) / len(embeddings))

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = {
        "method":    args.method,
        "ratio":     args.ratio,
        "n_total":   int(len(embeddings)),
        "n_coreset": int(len(selected)),
        "coverage":  float(coverage),
        "checkpoint": args.checkpoint,
    }
    with open(out_dir / "coreset_info.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "═" * 50)
    print("  Coreset Selection Complete")
    print("═" * 50)
    for k, v in summary.items():
        print(f"  {k:<16} {v}")
    print("═" * 50)
    print(f"\nNext step: retrain on coreset:")
    print(f"  python scripts/train.py --config config/default.yaml \\")
    print(f"    --coreset {out_dir / 'coreset_indices.npy'}")


if __name__ == "__main__":
    main()

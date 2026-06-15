#!/usr/bin/env python3
"""
evaluate.py
───────────
Evaluate a trained GeoContrast-VPR checkpoint on the test split.

Usage:
    python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pth
    python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pth --split val
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import CrossViewDataset, SyntheticCrossViewDataset, build_dataloader
from src.evaluation.metrics import compute_all, format_metrics
from src.models.dual_stream import DualStreamVPR
from src.utils.visualization import plot_recall_curves, plot_embedding_umap

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("evaluate")


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    q_embs, k_embs = [], []
    for batch in loader:
        street  = batch["street"].to(device)
        sat_pos = batch["sat_pos"].to(device)
        q  = model.encode_street(street)
        kp = model.encode_satellite(sat_pos)
        q_embs.append(q.cpu())
        k_embs.append(kp.cpu())
    return torch.cat(q_embs), torch.cat(k_embs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config",     default="config/default.yaml")
    parser.add_argument("--split",      default="test", choices=["val", "test"])
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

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
    csv_path  = data_root / f"{args.split}.csv"
    img_size  = cfg["data"]["image_size"]

    if csv_path.exists():
        dataset = CrossViewDataset(str(csv_path), split=args.split, image_size=img_size)
    else:
        logger.warning("No CSV found — using synthetic dataset for demo.")
        dataset = SyntheticCrossViewDataset(n_samples=256, image_size=64)

    loader = build_dataloader(
        dataset, batch_size=cfg["evaluation"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"],
    )

    # ── Extract embeddings ────────────────────────────────────────────────────
    logger.info("Extracting embeddings …")
    q_embs, k_embs = extract_embeddings(model, loader, device)
    logger.info("Embeddings: q=%s, k=%s", q_embs.shape, k_embs.shape)

    # ── Metrics ───────────────────────────────────────────────────────────────
    k_vals = cfg["evaluation"]["recall_at_k"]
    metrics = compute_all(q_embs, k_embs, k_values=k_vals, compute_map=True)

    print("\n" + "═" * 50)
    print(f"  Evaluation Results ({args.split})")
    print("═" * 50)
    for k, v in sorted(metrics.items()):
        print(f"  {k:<12} {v:.4f}")
    print("═" * 50)

    # ── Plots ──────────────────────────────────────────────────────────────────
    out_dir = Path(cfg["logging"]["output_dir"]) / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_recall_curves(
        {"Model": metrics},
        save_path=str(out_dir / f"recall_{args.split}.png"),
    )
    plot_embedding_umap(
        q_embs.numpy(), k_embs.numpy(),
        save_path=str(out_dir / "embedding_umap.png"),
    )

    logger.info("Evaluation complete. Plots saved to %s", out_dir)


if __name__ == "__main__":
    main()

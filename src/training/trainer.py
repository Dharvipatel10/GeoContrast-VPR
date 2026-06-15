"""
trainer.py
──────────
Full training pipeline for GeoContrast-VPR.

Features:
  - Warmup + cosine LR schedule
  - Gradient clipping
  - Hard-negative cache refresh every N epochs
  - Checkpoint saving (best + latest)
  - Optional W&B logging
  - Mixed-precision training (AMP)
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.dual_stream import DualStreamVPR
from .losses import build_loss

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Orchestrates training of DualStreamVPR.

    Parameters
    ----------
    model : DualStreamVPR
    train_loader : DataLoader
    val_loader   : DataLoader (optional)
    cfg : dict
        Flattened or nested config dict (matching config/default.yaml).
    hard_neg_sampler : optional
        HardNegativeSampler instance — refreshed every cfg.cache_refresh_interval epochs.
    device : str
    """

    def __init__(
        self,
        model: DualStreamVPR,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        cfg: dict,
        hard_neg_sampler=None,
        device: str = "cpu",
    ):
        self.model           = model.to(device)
        self.train_loader    = train_loader
        self.val_loader      = val_loader
        self.cfg             = cfg
        self.hard_neg_sampler = hard_neg_sampler
        self.device          = device

        train_cfg  = cfg.get("training", cfg)
        self.epochs         = train_cfg.get("epochs", 50)
        self.grad_clip      = train_cfg.get("grad_clip", 1.0)
        self.log_interval   = train_cfg.get("log_interval", 10)
        self.val_interval   = train_cfg.get("val_interval", 1)
        self.ckpt_dir       = Path(train_cfg.get("checkpoint_dir", "outputs/checkpoints"))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.refresh_interval = cfg.get("sampling", cfg).get("cache_refresh_interval", 3)

        # Loss
        self.criterion = build_loss(cfg.get("loss", cfg))

        # Optimizer
        lr   = float(train_cfg.get("lr", 1e-4))
        wd   = float(train_cfg.get("weight_decay", 1e-4))
        opt  = train_cfg.get("optimizer", "adamw")
        if opt == "adamw":
            self.optimizer = AdamW(model.param_groups(lr), weight_decay=wd)
        else:
            self.optimizer = SGD(model.param_groups(lr), momentum=0.9, weight_decay=wd)

        # LR scheduler
        warmup_epochs = int(train_cfg.get("warmup_epochs", 5))
        main_epochs   = self.epochs - warmup_epochs
        warmup_sched  = LinearLR(self.optimizer, start_factor=0.1, total_iters=warmup_epochs)
        cosine_sched  = CosineAnnealingLR(self.optimizer, T_max=main_epochs, eta_min=1e-6)
        self.scheduler = SequentialLR(
            self.optimizer, schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_epochs]
        )

        # AMP
        self.scaler  = GradScaler(enabled=(device == "cuda"))

        # State
        self.best_recall = 0.0
        self.history: Dict[str, list] = {"train_loss": [], "val_recall1": [], "lr": []}

        logger.info("Trainer ready: epochs=%d, device=%s, params=%s",
                    self.epochs, device,
                    f"{model.num_parameters()/1e6:.1f}M")

    # ── Training Loop ─────────────────────────────────────────────────────────

    def train(self):
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            # Refresh hard negatives periodically
            if (self.hard_neg_sampler is not None and
                    epoch > 1 and (epoch - 1) % self.refresh_interval == 0):
                logger.info("Epoch %d: refreshing hard-negative cache…", epoch)
                self.hard_neg_sampler.mine_hard_negatives()

            train_loss = self._train_epoch(epoch)
            self.scheduler.step()

            lr_now = self.optimizer.param_groups[-1]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["lr"].append(lr_now)

            elapsed = time.time() - t0
            logger.info(
                "Epoch %d/%d | loss=%.4f | lr=%.2e | %.1fs",
                epoch, self.epochs, train_loss, lr_now, elapsed
            )

            # Validation
            if self.val_loader is not None and epoch % self.val_interval == 0:
                recall1 = self._validate(epoch)
                self.history["val_recall1"].append(recall1)
                if recall1 > self.best_recall:
                    self.best_recall = recall1
                    self._save_checkpoint("best_model.pth", epoch)

            self._save_checkpoint("latest_model.pth", epoch)

        logger.info("Training complete. Best Recall@1: %.4f", self.best_recall)
        return self.history

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        pbar = tqdm(self.train_loader, desc=f"Train epoch {epoch}", leave=False)
        for step, batch in enumerate(pbar):
            street   = batch["street"].to(self.device)
            sat_pos  = batch["sat_pos"].to(self.device)
            sat_negs = batch["sat_negs"].to(self.device)  # (B, K, 3, H, W)

            with autocast(enabled=(self.device == "cuda")):
                q, kp, kn = self.model(street, sat_pos, sat_negs)
                loss = self.criterion(q, kp, kn)

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            n_batches  += 1

            if step % self.log_interval == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _validate(self, epoch: int) -> float:
        """Compute Recall@1 on val set via nearest-neighbour retrieval."""
        self.model.eval()
        q_embs, k_embs = [], []

        for batch in tqdm(self.val_loader, desc=f"  Val epoch {epoch}", leave=False):
            street  = batch["street"].to(self.device)
            sat_pos = batch["sat_pos"].to(self.device)
            q  = self.model.encode_street(street)
            kp = self.model.encode_satellite(sat_pos)
            q_embs.append(q.cpu())
            k_embs.append(kp.cpu())

        q_embs = torch.cat(q_embs)   # (N, D)
        k_embs = torch.cat(k_embs)   # (N, D)

        # Recall@1: for each query, is the closest key the correct one?
        sim_matrix = q_embs @ k_embs.T          # (N, N)
        preds = sim_matrix.argmax(dim=1)
        labels = torch.arange(len(q_embs))
        recall1 = (preds == labels).float().mean().item()

        logger.info("  Val Recall@1 = %.4f", recall1)
        return recall1

    # ── Checkpointing ─────────────────────────────────────────────────────────

    def _save_checkpoint(self, filename: str, epoch: int):
        path = self.ckpt_dir / filename
        torch.save({
            "epoch":      epoch,
            "model":      self.model.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "scheduler":  self.scheduler.state_dict(),
            "best_recall": self.best_recall,
            "history":    self.history,
        }, path)
        logger.debug("Checkpoint saved: %s", path)

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.best_recall = ckpt.get("best_recall", 0.0)
        self.history     = ckpt.get("history", self.history)
        logger.info("Checkpoint loaded from %s (epoch %d)", path, ckpt["epoch"])
        return ckpt["epoch"]

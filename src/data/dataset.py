"""
dataset.py
──────────
CrossViewDataset — loads paired (street-view, satellite) images with GPS.

Returns triplets:
    (street_img, sat_pos_img, [sat_neg_imgs], label)

Supports:
  - University-1652 directory layout
  - CVUSA flat-file layout
  - Synthetic toy dataset for unit tests (no download needed)
"""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Default Transforms
# ─────────────────────────────────────────────────────────────────────────────

def get_transforms(image_size: int = 224, split: str = "train") -> T.Compose:
    if split == "train":
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.3, 0.3, 0.3, 0.1),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])


# ─────────────────────────────────────────────────────────────────────────────
# Main Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CrossViewDataset(Dataset):
    """
    Paired cross-view dataset.

    Each sample contains:
        street_img    : (3, H, W) tensor  — ground-level view
        sat_pos_img   : (3, H, W) tensor  — matching satellite tile
        sat_neg_imgs  : (K, 3, H, W) tensor — hard negative satellites
        lat, lon      : float             — GPS of the location
        idx           : int               — sample index

    Parameters
    ----------
    meta_csv : str or Path
        CSV with columns: [street_path, sat_path, lat, lon]
    hard_neg_lookup : dict, optional
        {anchor_idx: [neg_idx1, neg_idx2, ...]}  from HardNegativeSampler
    num_negatives : int
        Number of hard negatives per sample (K).
    split : "train" | "val" | "test"
    """

    def __init__(
        self,
        meta_csv: str,
        hard_neg_lookup: Optional[Dict[int, List[int]]] = None,
        num_negatives: int = 8,
        split: str = "train",
        image_size: int = 224,
        street_transform: Optional[Callable] = None,
        sat_transform: Optional[Callable] = None,
    ):
        self.df            = pd.read_csv(meta_csv)
        self.hard_neg_lookup = hard_neg_lookup or {}
        self.K             = num_negatives
        self.split         = split

        self.street_tf = street_transform or get_transforms(image_size, split)
        self.sat_tf    = sat_transform    or get_transforms(image_size, split)

        logger.info("CrossViewDataset: split=%s, n=%d", split, len(self.df))

    def __len__(self) -> int:
        return len(self.df)

    def _load_img(self, path: str, transform: Callable) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return transform(img)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]

        street_img  = self._load_img(row["street_path"], self.street_tf)
        sat_pos_img = self._load_img(row["sat_path"],    self.sat_tf)
        lat         = float(row["lat"])
        lon         = float(row["lon"])

        # Hard negatives
        neg_indices = self.hard_neg_lookup.get(idx, [])
        if len(neg_indices) < self.K:
            # Pad with random negatives if not enough hard ones
            all_idx = list(range(len(self.df)))
            extra = random.sample(
                [i for i in all_idx if i != idx and i not in neg_indices],
                k=max(0, self.K - len(neg_indices))
            )
            neg_indices = neg_indices + extra
        neg_indices = neg_indices[: self.K]

        sat_neg_imgs = torch.stack([
            self._load_img(self.df.iloc[ni]["sat_path"], self.sat_tf)
            for ni in neg_indices
        ])

        return {
            "street":   street_img,      # (3, H, W)
            "sat_pos":  sat_pos_img,      # (3, H, W)
            "sat_negs": sat_neg_imgs,     # (K, 3, H, W)
            "lat":      lat,
            "lon":      lon,
            "idx":      idx,
            "neg_idx":  neg_indices,
        }

    @property
    def lats(self) -> np.ndarray:
        return self.df["lat"].values

    @property
    def lons(self) -> np.ndarray:
        return self.df["lon"].values


# ─────────────────────────────────────────────────────────────────────────────
# Satellite-Only Dataset (for building embedding index)
# ─────────────────────────────────────────────────────────────────────────────

class SatelliteDataset(Dataset):
    """Minimal dataset that returns only satellite images and their indices."""

    def __init__(self, meta_csv: str, image_size: int = 224):
        self.df = pd.read_csv(meta_csv)
        self.tf = get_transforms(image_size, split="val")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.iloc[idx]["sat_path"]
        img  = Image.open(path).convert("RGB")
        return self.tf(img), idx


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Toy Dataset (no disk I/O — for testing / CI)
# ─────────────────────────────────────────────────────────────────────────────

class SyntheticCrossViewDataset(Dataset):
    """
    Generates random (street, satellite) pairs with plausible GPS coordinates.
    Used for unit tests and debugging without any real data.
    """

    def __init__(
        self,
        n_samples: int = 256,
        image_size: int = 64,
        n_negatives: int = 4,
        seed: int = 42,
        hard_neg_lookup: Optional[Dict[int, List[int]]] = None,
    ):
        rng = np.random.default_rng(seed)
        self.n        = n_samples
        self.img_size = image_size
        self.K        = n_negatives
        self.hard_neg_lookup = hard_neg_lookup or {}

        # Random GPS in continental US bounding box
        self.lats = rng.uniform(25.0, 49.0, n_samples)
        self.lons = rng.uniform(-124.0, -66.0, n_samples)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx)

        def rand_img():
            arr = rng.integers(0, 255, (3, self.img_size, self.img_size), dtype=np.uint8)
            return torch.from_numpy(arr).float() / 255.0

        street  = rand_img()
        sat_pos = rand_img()

        neg_indices = self.hard_neg_lookup.get(idx, [])
        all_idx = list(range(self.n))
        extra = [i for i in all_idx if i != idx and i not in neg_indices]
        rng.shuffle(extra)
        neg_indices = (neg_indices + extra)[: self.K]

        sat_negs = torch.stack([rand_img() for _ in range(self.K)])

        return {
            "street":   street,
            "sat_pos":  sat_pos,
            "sat_negs": sat_negs,
            "lat":      float(self.lats[idx]),
            "lon":      float(self.lons[idx]),
            "idx":      idx,
            "neg_idx":  neg_indices,
        }


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

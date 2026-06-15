"""
projection_head.py
──────────────────
Reusable MLP projection heads for contrastive learning.

Exported classes
────────────────
  LinearHead        : single linear layer (fast baseline)
  MLPHead           : n-layer MLP with BN + ReLU (standard)
  MoCoHead          : MoCo-v2 style 2-layer head (no BN)
  SimCLRHead        : SimCLR style 2-layer head (BN on hidden only)
  BYOLPredictor     : asymmetric predictor head for self-distillation

All heads output L2-normalised embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────

class LinearHead(nn.Module):
    """Single linear projection + L2 norm."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.fc(x), dim=-1)


class MLPHead(nn.Module):
    """
    n-layer MLP projection head.

    Architecture: Linear → BN → ReLU → (repeat n-1 times) → Linear → L2 norm
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int = 256,
        n_layers: int = 2,
        use_bn: bool = True,
        use_last_bn: bool = False,
    ):
        super().__init__()
        layers: list = []
        current = in_dim
        for i in range(n_layers - 1):
            layers.append(nn.Linear(current, hidden_dim, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            current = hidden_dim
        layers.append(nn.Linear(current, out_dim, bias=not use_last_bn))
        if use_last_bn:
            layers.append(nn.BatchNorm1d(out_dim, affine=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class MoCoHead(nn.Module):
    """
    MoCo-v2 projection head: 2-layer MLP, no BN, ReLU hidden.
    Output: L2-normalised.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class SimCLRHead(nn.Module):
    """
    SimCLR projection head: 2-layer MLP.
    BN + ReLU on hidden layer; no activation on output.
    Output: L2-normalised.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim, affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class BYOLPredictor(nn.Module):
    """
    BYOL asymmetric predictor head.
    Applied only to the online branch; target branch uses only the projector.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 4096, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_projection_head(
    head_type: str,
    in_dim: int,
    hidden_dim: int = 512,
    out_dim: int = 256,
    n_layers: int = 2,
) -> nn.Module:
    """
    Factory function.

    head_type : "mlp" | "linear" | "moco" | "simclr" | "byol"
    """
    t = head_type.lower()
    if t == "linear":
        return LinearHead(in_dim, out_dim)
    elif t in ("mlp", "default"):
        return MLPHead(in_dim, hidden_dim, out_dim, n_layers)
    elif t == "moco":
        return MoCoHead(in_dim, hidden_dim, out_dim)
    elif t == "simclr":
        return SimCLRHead(in_dim, hidden_dim, out_dim)
    elif t == "byol":
        return BYOLPredictor(in_dim, hidden_dim, out_dim)
    else:
        raise ValueError(f"Unknown projection head type: {head_type!r}")

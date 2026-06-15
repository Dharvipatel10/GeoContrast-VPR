"""
dual_stream.py
──────────────
Dual-Stream (Siamese) ViT Network for cross-view geo-localization.

Architecture
────────────
  Street encoder  (ViT-B/16)  →  projection head  →  L2-normalised embedding
  Satellite encoder (ViT-B/16) →  projection head  →  L2-normalised embedding

Options:
  - shared_weights=True  : one shared ViT (standard Siamese)
  - shared_weights=False : separate encoders (recommended for cross-view)

The projection head is a 2-layer MLP: D_feat → D_hidden → D_embed,
followed by L2 normalisation.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Projection Head
# ─────────────────────────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """
    MLP projection head with optional BN and ReLU activations.

    in_dim  → hidden_dim → out_dim (L2 normalised)
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int = 256,
        n_layers: int = 2,
        use_bn: bool = True,
    ):
        super().__init__()
        layers = []
        current_dim = in_dim
        for i in range(n_layers - 1):
            layers += [nn.Linear(current_dim, hidden_dim)]
            if use_bn:
                layers += [nn.BatchNorm1d(hidden_dim)]
            layers += [nn.ReLU(inplace=True)]
            current_dim = hidden_dim
        layers += [nn.Linear(current_dim, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return F.normalize(x, dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Fallback CNN backbone (no timm)
# ─────────────────────────────────────────────────────────────────────────────

class SimpleCNNBackbone(nn.Module):
    """Tiny CNN backbone used when timm is unavailable (tests / CI)."""

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embed_dim = 128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return x.flatten(1)


# ─────────────────────────────────────────────────────────────────────────────
# Dual-Stream Network
# ─────────────────────────────────────────────────────────────────────────────

class DualStreamVPR(nn.Module):
    """
    Dual-Stream cross-view matching network.

    Parameters
    ----------
    backbone_name : str
        timm model name (e.g. "vit_base_patch16_224").
    pretrained : bool
        Load ImageNet-pretrained weights.
    shared_weights : bool
        If True, street and satellite share the same ViT backbone.
    embedding_dim : int
        Output embedding dimension.
    projection_hidden_dim : int
        Hidden size of projection MLP.
    projection_layers : int
        Number of layers in projection head.
    """

    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        shared_weights: bool = False,
        embedding_dim: int = 256,
        projection_hidden_dim: int = 512,
        projection_layers: int = 2,
    ):
        super().__init__()
        self.embedding_dim   = embedding_dim
        self.shared_weights  = shared_weights

        # ── Build Backbones ──────────────────────────────────────────────────
        if HAS_TIMM:
            street_enc = timm.create_model(
                backbone_name, pretrained=pretrained, num_classes=0
            )
            feat_dim = street_enc.num_features
            if shared_weights:
                sat_enc = street_enc
            else:
                sat_enc = timm.create_model(
                    backbone_name, pretrained=pretrained, num_classes=0
                )
        else:
            logger.warning("timm not found; using SimpleCNNBackbone fallback.")
            street_enc = SimpleCNNBackbone()
            feat_dim   = street_enc.embed_dim
            sat_enc    = SimpleCNNBackbone() if not shared_weights else street_enc

        self.street_encoder    = street_enc
        self.satellite_encoder = sat_enc

        # ── Projection Heads ─────────────────────────────────────────────────
        self.street_proj = ProjectionHead(
            feat_dim, projection_hidden_dim, embedding_dim, projection_layers
        )
        if shared_weights:
            self.satellite_proj = self.street_proj
        else:
            self.satellite_proj = ProjectionHead(
                feat_dim, projection_hidden_dim, embedding_dim, projection_layers
            )

        logger.info(
            "DualStreamVPR: backbone=%s, shared=%s, emb_dim=%d, feat_dim=%d",
            backbone_name, shared_weights, embedding_dim, feat_dim,
        )

    # ── Encoding Helpers ──────────────────────────────────────────────────────

    def encode_street(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) → (B, D) L2-normalised embedding."""
        feat = self.street_encoder(x)
        return self.street_proj(feat)

    def encode_satellite(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) → (B, D) L2-normalised embedding."""
        feat = self.satellite_encoder(x)
        return self.satellite_proj(feat)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        street: torch.Tensor,
        sat_pos: torch.Tensor,
        sat_negs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameters
        ----------
        street   : (B, 3, H, W)
        sat_pos  : (B, 3, H, W)
        sat_negs : (B, K, 3, H, W)  optional

        Returns
        -------
        q  : (B, D)      street embeddings
        k+ : (B, D)      positive satellite embeddings
        k- : (B*K, D)    hard-negative satellite embeddings (or None)
        """
        q  = self.encode_street(street)
        kp = self.encode_satellite(sat_pos)

        kn = None
        if sat_negs is not None:
            B, K, C, H, W = sat_negs.shape
            flat = sat_negs.view(B * K, C, H, W)
            kn   = self.encode_satellite(flat)    # (B*K, D)

        return q, kp, kn

    # ── Parameter Groups for Optimiser ───────────────────────────────────────

    def param_groups(self, lr: float = 1e-4, backbone_lr_scale: float = 0.1):
        """
        Return parameter groups with lower LR for pretrained backbone layers.
        """
        backbone_params = (
            list(self.street_encoder.parameters()) +
            ([] if self.shared_weights else list(self.satellite_encoder.parameters()))
        )
        head_params = (
            list(self.street_proj.parameters()) +
            ([] if self.shared_weights else list(self.satellite_proj.parameters()))
        )
        return [
            {"params": backbone_params, "lr": lr * backbone_lr_scale},
            {"params": head_params,     "lr": lr},
        ]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

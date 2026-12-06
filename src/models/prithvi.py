"""
src/models/prithvi.py
=====================
Prithvi-EO foundation model backbone with LoRA adaptation and segmentation head
for desert solar farm mapping.

Prithvi is an Earth Observation Vision Transformer pretrained on Harmonized
Landsat-Sentinel (HLS) imagery by IBM and NASA (arXiv:2310.18660).

Key capabilities:
- Downloads and loads official ibm-nasa-geospatial/Prithvi-100M pretrained weights.
- Supports 6-band multispectral Sentinel-2 input (B2, B3, B4, B8A, B11, B12).
- Primary Spectral Comparison: Supports `input_mode='rgb'` vs `input_mode='6b'`.
  When running in RGB mode, non-RGB channels (NIR, SWIR1, SWIR2) are zero-padded
  in the input representation and their projection weights are frozen, isolating the causal
  value of multispectral information.
- Supports LoRA adaptation via `peft` targeting attention projections (`qkv`).
- Decodes ViT patch representations to binary segmentation logits (B, 1, H, W).

Architecture & Temporal Frame Adaptation:
- Official NASA/IBM Prithvi-100M operates on temporal triplets (T=3, 224x224).
- For static single-date Sentinel-2 benchmarking, this architecture extracts the primary
  temporal slice ('frame0') from the spatiotemporal positional embedding and bicubically
  interpolates patch positions from 14x14 (224px) to 16x16 (256px), preserving all 6
  spectral channels and transformer encoder block weights.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from huggingface_hub import hf_hub_download

from src.utils.logging_utils import sha256_file, extract_hf_snapshot_commit


class NASA_PrithviBlock(nn.Module):
    """Transformer encoder block matching IBM-NASA Prithvi-100M architecture."""

    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Query, key, value linear projection
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        # Pre-LN Attention
        norm_x = self.norm1(x)
        qkv = self.qkv(norm_x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(out)

        # Pre-LN MLP
        x = x + self.mlp(self.norm2(x))
        return x


DEFAULT_PRITHVI_REVISION = "f3a9ea7a1723621b0aeceb4de993093704d712c5"


class NASA_PrithviBackbone(nn.Module):
    """
    12-layer Vision Transformer backbone matching IBM-NASA Prithvi-100M weights.
    """

    def __init__(
        self,
        in_chans: int = 6,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        img_size: int = 256,
        patch_size: int = 16,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid_size = img_size // patch_size  # 16 for 256x256
        self.num_patches = self.grid_size * self.grid_size  # 256

        self.patch_proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(1, patch_size, patch_size),
            stride=(1, patch_size, patch_size),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([
            NASA_PrithviBlock(dim=embed_dim, num_heads=num_heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.checkpoint_metadata: Dict[str, str] = {}

    def load_pretrained(
        self,
        repo_id: str = "ibm-nasa-geospatial/Prithvi-100M",
        filename: str = "Prithvi_100M.pt",
        revision: str = DEFAULT_PRITHVI_REVISION,
    ):
        """Download and load official pretrained checkpoint with cryptographic provenance."""
        print(f"Downloading/Loading {repo_id} ({filename}@{revision}) checkpoint from Hugging Face...")
        p = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
        resolved_path = str(Path(p).resolve())
        ckpt_sha256 = sha256_file(resolved_path)
        resolved_commit = extract_hf_snapshot_commit(resolved_path)
        if not resolved_commit:
            try:
                from huggingface_hub import HfApi

                resolved_commit = HfApi().model_info(repo_id, revision=revision).sha
            except Exception:
                resolved_commit = "unknown"

        self.checkpoint_metadata = {
            "backbone": repo_id,
            "requested_revision": revision,
            "resolved_commit": resolved_commit or "unknown",
            "checkpoint_file": resolved_path,
            "checkpoint_sha256": ckpt_sha256,
        }

        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(p, map_location="cpu")

        with torch.no_grad():
            self.patch_proj.weight.copy_(ckpt["encoder.patch_embed.proj.weight"])
            self.patch_proj.bias.copy_(ckpt["encoder.patch_embed.proj.bias"])
            self.cls_token.copy_(ckpt["encoder.cls_token"])

            # Interpolate pos embed from 14x14 grid (224x224) to 16x16 grid (256x256)
            pos = ckpt["encoder.pos_embed"]
            cls_pos = pos[:, :1]
            frame0 = pos[:, 1:].reshape(1, 3, 14, 14, self.embed_dim)[:, 0].permute(0, 3, 1, 2)
            interp = F.interpolate(frame0, size=(self.grid_size, self.grid_size), mode="bicubic", align_corners=False)
            interp = interp.permute(0, 2, 3, 1).reshape(1, self.num_patches, self.embed_dim)
            self.pos_embed.copy_(torch.cat([cls_pos, interp], dim=1))

            for i, blk in enumerate(self.blocks):
                blk.norm1.weight.copy_(ckpt[f"encoder.blocks.{i}.norm1.weight"])
                blk.norm1.bias.copy_(ckpt[f"encoder.blocks.{i}.norm1.bias"])
                blk.qkv.weight.copy_(ckpt[f"encoder.blocks.{i}.attn.qkv.weight"])
                blk.qkv.bias.copy_(ckpt[f"encoder.blocks.{i}.attn.qkv.bias"])
                blk.proj.weight.copy_(ckpt[f"encoder.blocks.{i}.attn.proj.weight"])
                blk.proj.bias.copy_(ckpt[f"encoder.blocks.{i}.attn.proj.bias"])
                blk.norm2.weight.copy_(ckpt[f"encoder.blocks.{i}.norm2.weight"])
                blk.norm2.bias.copy_(ckpt[f"encoder.blocks.{i}.norm2.bias"])
                blk.mlp[0].weight.copy_(ckpt[f"encoder.blocks.{i}.mlp.fc1.weight"])
                blk.mlp[0].bias.copy_(ckpt[f"encoder.blocks.{i}.mlp.fc1.bias"])
                blk.mlp[2].weight.copy_(ckpt[f"encoder.blocks.{i}.mlp.fc2.weight"])
                blk.mlp[2].bias.copy_(ckpt[f"encoder.blocks.{i}.mlp.fc2.bias"])

            self.norm.weight.copy_(ckpt["encoder.norm.weight"])
            self.norm.bias.copy_(ckpt["encoder.norm.bias"])
        print("Successfully loaded IBM-NASA Prithvi-100M foundation weights!")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 6, H, W) -> add singleton time dimension for 3D patch projection
        B, C, H, W = x.shape
        x = x.unsqueeze(2)
        x = self.patch_proj(x)  # (B, 768, 1, H/16, W/16)
        x = x.squeeze(2).flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 1:]  # Drop CLS token, return patch tokens (B, num_patches, embed_dim)


class PrithviSegmentor(nn.Module):
    """
    Prithvi-EO Model for Solar Segmentation with LoRA adaptation and Segmentation Head.
    Supports both 6-band multispectral and deconfounded 3-band RGB input modes.
    """

    def __init__(
        self,
        img_size: int = 256,
        input_mode: str = "6b",  # '6b', 'no_swir', or 'rgb'
        num_classes: int = 1,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        pretrained: bool = True,
        backbone: str = "ibm-nasa-geospatial/Prithvi-100M",
        revision: str = DEFAULT_PRITHVI_REVISION,
        use_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: Optional[int] = None,
        lora_dropout: float = 0.1,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        assert input_mode in ("6b", "no_swir", "rgb"), f"input_mode must be '6b', 'no_swir', or 'rgb', got {input_mode}"
        self.input_mode = input_mode
        self.num_classes = num_classes
        self.img_size = img_size
        self.patch_size = 16
        self.embed_dim = embed_dim
        self.backbone_name = backbone
        self.revision = revision

        # Instantiate 12-layer backbone
        self.backbone = NASA_PrithviBackbone(
            in_chans=6,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            img_size=img_size,
            patch_size=self.patch_size,
        )

        if pretrained:
            self.backbone.load_pretrained(repo_id=self.backbone_name, revision=self.revision)
            self.checkpoint_metadata: Dict[str, str] = dict(self.backbone.checkpoint_metadata)
        else:
            self.checkpoint_metadata = {
                "backbone": self.backbone_name,
                "requested_revision": self.revision,
                "resolved_commit": "unpretrained",
                "checkpoint_file": "unpretrained",
                "checkpoint_sha256": "unpretrained",
            }

        # Handle spectral channel isolation modes
        if input_mode == "rgb":
            with torch.no_grad():
                # Zero out weights corresponding to NIR(3), SWIR1(4), SWIR2(5)
                self.backbone.patch_proj.weight[:, 3:6].zero_()
        elif input_mode == "no_swir":
            with torch.no_grad():
                # Keep B2, B3, B4, B8A (0:4); zero out weights corresponding to SWIR1(4), SWIR2(5)
                self.backbone.patch_proj.weight[:, 4:6].zero_()

        # Apply LoRA if requested
        if use_lora:
            if lora_alpha is None:
                lora_alpha = lora_rank * 2

            peft_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=["qkv"],
                lora_dropout=lora_dropout,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, peft_config)
            print(f"LoRA (rank={lora_rank}) successfully injected into Prithvi-100M attention layers.")
        elif freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Segmentation Head (decodes 768-dim tokens to pixel mask)
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 6, H, W) for '6b' mode, or (B, 3, H, W) for 'rgb' mode.
        Returns:
            Logits of shape (B, num_classes, H, W).
        """
        B, C, H, W = x.shape

        if self.input_mode == "rgb":
            assert C == 3, f"Prithvi-RGB expects 3 channels (RGB), got {C}"
            # Convert input [R(B4), G(B3), B(B2)] -> Prithvi's HLS [B2, B3, B4] and zero-pad NIR/SWIR
            x_bgr = x[:, [2, 1, 0], :, :]
            b_pad = torch.zeros((B, 3, H, W), dtype=x.dtype, device=x.device)
            x_6b = torch.cat([x_bgr, b_pad], dim=1)
        elif self.input_mode == "no_swir":
            assert C in (4, 6), f"Prithvi no_swir expects 4 [B2,B3,B4,B8A] or 6 channels, got {C}"
            # Keep [B2, B3, B4, B8A] and zero-pad SWIR1/SWIR2 (4:6)
            x_keep = x[:, :4, :, :]
            swir_pad = torch.zeros((B, 2, H, W), dtype=x.dtype, device=x.device)
            x_6b = torch.cat([x_keep, swir_pad], dim=1)
        else:
            assert C == 6, f"Prithvi-6B expects 6 channels, got {C}"
            x_6b = x

        # Extract patch tokens through IBM-NASA ViT backbone
        tokens = self.backbone(x_6b)  # (B, 256, 768)

        grid_h = self.img_size // self.patch_size
        grid_w = self.img_size // self.patch_size
        feats = tokens.transpose(1, 2).reshape(B, self.embed_dim, grid_h, grid_w)

        # Decode and upsample to (H, W)
        logits = self.head(feats)
        return F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)


def build_prithvi_model(config: dict) -> PrithviSegmentor:
    """Build a Prithvi model from experiment config dict."""
    model_cfg = config.get("model", {})
    adapt_cfg = config.get("adaptation", {})

    input_mode = model_cfg.get("input_bands", "6b")  # '6b' or 'rgb'
    lora_rank = model_cfg.get("lora_rank", adapt_cfg.get("lora_ranks", [8])[0])
    lora_alpha = adapt_cfg.get("lora_alpha_multiplier", 2) * lora_rank
    lora_dropout = adapt_cfg.get("lora_dropout", 0.1)

    is_probe = adapt_cfg.get("probe_only", False)
    pretrained = model_cfg.get("pretrained", True)
    backbone = model_cfg.get("backbone", "ibm-nasa-geospatial/Prithvi-100M")
    revision = model_cfg.get("revision", DEFAULT_PRITHVI_REVISION)

    return PrithviSegmentor(
        img_size=config.get("data", {}).get("chip_size", 256),
        input_mode=input_mode,
        num_classes=model_cfg.get("classes", 1),
        embed_dim=768,
        depth=12,
        pretrained=pretrained,
        backbone=backbone,
        revision=revision,
        use_lora=not is_probe,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        freeze_backbone=is_probe,
    )


if __name__ == "__main__":
    print("Testing PrithviSegmentor with official NASA weights...")
    model_6b = build_prithvi_model({"model": {"input_bands": "6b"}})
    x_6b = torch.randn(2, 6, 256, 256)
    out_6b = model_6b(x_6b)
    print(f"Prithvi-6B output shape: {out_6b.shape}")
    assert out_6b.shape == (2, 1, 256, 256)
    print("Prithvi-6B self-test: PASS!")

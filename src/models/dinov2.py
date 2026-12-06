"""
src/models/dinov2.py
====================
DINOv2 foundation model backbone with LoRA adaptation and segmentation head
for solar farm mapping.

Uses Meta's `facebook/dinov2-base` ViT-B/14.
Takes 3-channel RGB imagery (Sentinel-2 B4, B3, B2) and produces binary
segmentation logits at the original resolution (e.g. 256x256).

Supports:
- Pretrained backbone feature extraction.
- Linear probe / Head-only training (backbone frozen).
- LoRA parameter-efficient fine-tuning via Hugging Face `peft`.
- Full fine-tuning.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model, Dinov2Config
from peft import LoraConfig, get_peft_model, PeftModel

from src.utils.logging_utils import sha256_file, extract_hf_snapshot_commit


class SegmentationHead(nn.Module):
    """Convolutional decoder head to project ViT patch tokens to segmentation mask."""

    def __init__(
        self,
        in_channels: int = 768,
        mid_channels: int = 256,
        num_classes: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(mid_channels, mid_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels // 4, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """
        Args:
            x: Patch feature map of shape (B, C, H_patch, W_patch)
            target_size: (H_out, W_out)
        """
        feats = self.decoder(x)
        return F.interpolate(feats, size=target_size, mode="bilinear", align_corners=False)


DEFAULT_DINOV2_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


class DINOv2Segmentor(nn.Module):
    """
    DINOv2 ViT backbone + segmentation decoder.
    """

    def __init__(
        self,
        backbone_name: str = "facebook/dinov2-base",
        revision: str = DEFAULT_DINOV2_REVISION,
        num_classes: int = 1,
        use_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: Optional[int] = None,
        lora_dropout: float = 0.1,
        lora_target_modules: Optional[List[str]] = None,
        freeze_backbone: bool = False,
        pretrained: bool = True,
        resize_strategy: str = "resize_224",
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.revision = revision
        self.num_classes = num_classes
        self.use_lora = use_lora
        self.freeze_backbone = freeze_backbone
        self.resize_strategy = resize_strategy

        resolved_commit = None
        ckpt_file = None
        ckpt_sha256 = "unpretrained"

        if pretrained:
            self.backbone = Dinov2Model.from_pretrained(backbone_name, revision=revision)
            resolved_commit = getattr(self.backbone.config, "_commit_hash", None)
            raw_ckpt_file = None
            try:
                from huggingface_hub import try_to_load_from_cache, hf_hub_download

                for candidate in ("model.safetensors", "pytorch_model.bin"):
                    cached = try_to_load_from_cache(
                        repo_id=backbone_name,
                        filename=candidate,
                        revision=resolved_commit or revision,
                    )
                    if isinstance(cached, str) and Path(cached).is_file():
                        raw_ckpt_file = str(cached)
                        ckpt_file = str(Path(cached).resolve())
                        break
                    # Fallback lookup on requested revision if resolved_commit differed
                    if resolved_commit and revision != resolved_commit:
                        cached = try_to_load_from_cache(
                            repo_id=backbone_name,
                            filename=candidate,
                            revision=revision,
                        )
                        if isinstance(cached, str) and Path(cached).is_file():
                            raw_ckpt_file = str(cached)
                            ckpt_file = str(Path(cached).resolve())
                            break
                if ckpt_file is None:
                    for candidate in ("model.safetensors", "pytorch_model.bin"):
                        try:
                            dl_path = hf_hub_download(
                                repo_id=backbone_name,
                                filename=candidate,
                                revision=resolved_commit or revision,
                                local_files_only=True,
                            )
                            if dl_path and Path(dl_path).is_file():
                                raw_ckpt_file = str(dl_path)
                                ckpt_file = str(Path(dl_path).resolve())
                                break
                        except Exception:
                            continue
                if ckpt_file:
                    ckpt_sha256 = sha256_file(ckpt_file)
                    if not resolved_commit and raw_ckpt_file:
                        resolved_commit = extract_hf_snapshot_commit(raw_ckpt_file)
                    if not resolved_commit:
                        resolved_commit = extract_hf_snapshot_commit(ckpt_file)
                if not resolved_commit:
                    try:
                        from huggingface_hub import HfApi

                        resolved_commit = HfApi().model_info(backbone_name, revision=revision).sha
                    except Exception:
                        pass
            except Exception as exc:
                print(f"[WARN] Could not resolve DINOv2 cached weight hash: {exc}")
                ckpt_sha256 = "unknown"
        else:
            config = Dinov2Config.from_pretrained(backbone_name, revision=revision)
            self.backbone = Dinov2Model(config)

        self.checkpoint_metadata: Dict[str, str] = {
            "backbone": backbone_name,
            "requested_revision": revision,
            "resolved_commit": resolved_commit or "unknown",
            "checkpoint_file": ckpt_file or "unknown",
            "checkpoint_sha256": ckpt_sha256,
        }

        self.hidden_size = self.backbone.config.hidden_size
        self.patch_size = self.backbone.config.patch_size  # 14 for ViT-B/14

        # Configure LoRA or parameter freezing
        if use_lora:
            if lora_alpha is None:
                lora_alpha = lora_rank * 2

            # Dynamically resolve target modules from the backbone's linear layers
            target_candidates = ["query", "value", "q_proj", "v_proj"]
            matching_modules = set()
            for name, module in self.backbone.named_modules():
                if isinstance(module, nn.Linear):
                    last_name = name.split(".")[-1]
                    if last_name in target_candidates:
                        matching_modules.add(last_name)

            if matching_modules:
                actual_targets = list(matching_modules)
            elif lora_target_modules:
                actual_targets = lora_target_modules
            else:
                actual_targets = "all-linear"

            peft_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=actual_targets,
                lora_dropout=lora_dropout,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, peft_config)
        elif freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        else:
            # Full fine-tuning: freeze unused masked-modeling/pooler parameters so gradient checks stay strict
            for pname, param in self.backbone.named_parameters():
                if "mask_token" in pname or "pooler" in pname:
                    param.requires_grad = False

        self.head = SegmentationHead(
            in_channels=self.hidden_size,
            mid_channels=256,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, 3, H, W). Assumes 3 RGB channels.
        Returns:
            Logits of shape (B, num_classes, H, W).
        """
        B, C, H, W = x.shape
        assert C == 3, f"DINOv2Segmentor requires 3 channels (RGB), got {C}"

        # DINOv2 requires H and W to be divisible by patch_size (14).
        # Default protocol: resize_224 resizes 256x256 to 224x224 (16x16 patch grid) for ViT-B/14.
        # Optional: pad_252 resizes/crops to 252x252 (18x18 patch grid) to preserve native resolution.
        if self.resize_strategy == "pad_252":
            target_grid_h, target_grid_w = 252, 252
            x_in = F.interpolate(x, size=(target_grid_h, target_grid_w), mode="bilinear", align_corners=False)
        else:
            target_grid_h, target_grid_w = 224, 224
            if H != target_grid_h or W != target_grid_w:
                x_in = F.interpolate(x, size=(target_grid_h, target_grid_w), mode="bilinear", align_corners=False)
            else:
                x_in = x

        # Explicitly instruct Hugging Face Dinov2Model to dynamically interpolate positional
        # embeddings for non-default input resolutions (e.g. 252x252 -> 18x18 patch tokens).
        try:
            outputs = self.backbone(pixel_values=x_in, interpolate_pos_encoding=True)
        except TypeError:
            outputs = self.backbone(pixel_values=x_in)
        last_hidden_state = outputs.last_hidden_state  # (B, 1 + num_patches, hidden_size)

        # Drop CLS token (index 0), extract spatial patch tokens
        patch_tokens = last_hidden_state[:, 1:, :]  # (B, 14*14=196, hidden_size)
        grid_h = target_grid_h // self.patch_size
        grid_w = target_grid_w // self.patch_size

        # Reshape to (B, hidden_size, grid_h, grid_w)
        patch_feature_map = patch_tokens.transpose(1, 2).reshape(B, self.hidden_size, grid_h, grid_w)

        # Decode and upsample back to original (H, W)
        logits = self.head(patch_feature_map, target_size=(H, W))
        return logits


def build_dinov2_model(config: dict) -> DINOv2Segmentor:
    """Build a DINOv2 model from experiment config dict."""
    model_cfg = config.get("model", {})
    adapt_cfg = config.get("adaptation", {})

    backbone_name = model_cfg.get("backbone", "facebook/dinov2-base")
    revision = model_cfg.get("revision", DEFAULT_DINOV2_REVISION)
    lora_rank = model_cfg.get("lora_rank", adapt_cfg.get("lora_ranks", [8])[0])
    lora_alpha = adapt_cfg.get("lora_alpha_multiplier", 2) * lora_rank
    lora_dropout = adapt_cfg.get("lora_dropout", 0.1)
    lora_target_modules = adapt_cfg.get("lora_target_modules", ["query", "value"])

    # If protocol is linear probe, use_lora is False and freeze_backbone is True.
    # If full_finetune is True, use_lora is False and freeze_backbone is False.
    is_full_ft = bool(adapt_cfg.get("full_finetune", False))
    is_probe = bool(adapt_cfg.get("probe_only", False)) and not is_full_ft
    resize_strategy = model_cfg.get("resize_strategy", adapt_cfg.get("resize_strategy", "pad_252"))

    return DINOv2Segmentor(
        backbone_name=backbone_name,
        revision=revision,
        num_classes=model_cfg.get("classes", 1),
        use_lora=(not is_probe) and (not is_full_ft),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_target_modules=lora_target_modules,
        freeze_backbone=is_probe,
        pretrained=model_cfg.get("pretrained", True),
        resize_strategy=resize_strategy,
    )


if __name__ == "__main__":
    print("Testing DINOv2Segmentor...")
    # Test with synthetic initialization
    cfg = Dinov2Config(num_hidden_layers=2)
    model = DINOv2Segmentor.__new__(DINOv2Segmentor)
    super(DINOv2Segmentor, model).__init__()
    model.backbone_name = "facebook/dinov2-base"
    model.num_classes = 1
    model.use_lora = True
    model.freeze_backbone = False
    model.backbone = Dinov2Model(cfg)
    model.hidden_size = cfg.hidden_size
    model.patch_size = cfg.patch_size
    model.resize_strategy = "pad_252"
    model.checkpoint_metadata = {}
    
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["query", "value"],
        lora_dropout=0.1,
    )
    model.backbone = get_peft_model(model.backbone, peft_config)
    model.head = SegmentationHead(in_channels=model.hidden_size, mid_channels=256, num_classes=1)

    dummy_input = torch.randn(2, 3, 256, 256)
    out = model(dummy_input)
    print(f"DINOv2 dummy forward pass output shape: {out.shape}")
    assert out.shape == (2, 1, 256, 256), f"Expected (2, 1, 256, 256), got {out.shape}"
    print("DINOv2Segmentor self-test: PASS!")

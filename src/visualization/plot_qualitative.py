"""
src/visualization/plot_qualitative.py
=====================================
Generates Figure 5 (fig4_qualitative_predictions.png): Qualitative segmentation overlays
on representative held-out 2022 test chips spanning Egypt (Benban utility), Algeria
(Sahara utility), Egypt small urban/agricultural PV, and a Zero-Panel Desert Control.

Primary protocol (`--protocol fixed-final`, default):
  Loads Fixed-Final (`final_model.pt`) checkpoints matching the manuscript's primary
  evaluation protocol (DINOv2-LoRA All, Target U-Net 6B All, CV-selected low-LR
  Source-FT 6B All) alongside epoch-free zero-step Source U-Net (Target-Welford and
  Source-Welford) and the non-learned Physical Spectral Threshold baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data.chips import ChipDataset
from src.data.normalization import resolve_norm_stats
from src.models.dinov2 import build_dinov2_model
from src.models.spectral_baseline import RandomForestPixelBaseline, SpectralThresholdDetector
from src.models.unet import SolarUNet

OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_unet(ckpt_path: str | Path, device: torch.device) -> SolarUNet:
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required trained U-Net checkpoint not found: {ckpt_path}. "
            "Cannot render authentic qualitative U-Net predictions without trained weights."
        )
    unet = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=6, classes=1).to(device)
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    unet.load_state_dict(sd, strict=True)
    unet.eval()
    return unet


def _load_optional_unet(candidates: list[Path], device: torch.device) -> tuple[Optional[SolarUNet], Optional[Path]]:
    for p in candidates:
        if p.is_file():
            return _load_unet(p, device), p
    return None, None


def _load_dinov2_lora(candidates: list[Path], device: torch.device) -> tuple[Optional[torch.nn.Module], Optional[Path]]:
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return None, None
    cfg_path = PROJECT_ROOT / "configs/dinov2_lora.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for base_name in cfg.pop("defaults", []):
        base_cfg = yaml.safe_load((cfg_path.parent / f"{base_name}.yaml").read_text(encoding="utf-8")) or {}
        for k, v in base_cfg.items():
            if k == "defaults":
                continue
            if k not in cfg:
                cfg[k] = v
            elif isinstance(v, dict) and isinstance(cfg[k], dict):
                cfg[k] = {**v, **cfg[k]}
    model = build_dinov2_model(cfg).to(device)
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, path


def _resolve_cv_lr_tag(cv_json_path: Path) -> Optional[str]:
    if not cv_json_path.is_file():
        return None
    try:
        data = json.loads(cv_json_path.read_text(encoding="utf-8"))
        sel = data.get("selection") or {}
        if sel.get("selected_lr") is not None:
            return str(float(sel["selected_lr"]))
    except Exception:
        return None
    return None


def _select_representative_chips(manifest: list) -> list:
    test_chips = [c for c in manifest if c.get("split") == "test"]
    pos_eg = sorted(
        [c for c in test_chips if c.get("is_positive", True) and c.get("region") == "EG"],
        key=lambda c: float(c.get("panel_pixel_fraction", 0.0)),
        reverse=True,
    )
    pos_dz = sorted(
        [c for c in test_chips if c.get("is_positive", True) and c.get("region") == "DZ"],
        key=lambda c: float(c.get("panel_pixel_fraction", 0.0)),
        reverse=True,
    )
    neg_ctrl = [c for c in test_chips if not c.get("is_positive", True)]

    selected = []
    # 1. Clean desert EG utility site
    clean_eg = next((c for c in pos_eg if c.get("site_id") == "test_10916"), None)
    if clean_eg is not None:
        selected.append(clean_eg)
    elif pos_eg:
        selected.append(pos_eg[0])

    # 2. Algeria Sahara utility facility
    if pos_dz:
        selected.append(pos_dz[0])

    # 3. Compact / small EG urban-agricultural case (test_55520 or median EG)
    small_eg = next((c for c in pos_eg if c.get("site_id") == "test_55520"), None)
    if small_eg is not None and small_eg not in selected:
        selected.append(small_eg)
    elif len(pos_eg) > 2:
        selected.append(pos_eg[len(pos_eg) // 2])
    elif len(pos_dz) > 2:
        selected.append(pos_dz[len(pos_dz) // 2])

    # 4. Zero-panel desert control
    if neg_ctrl:
        selected.append(neg_ctrl[0])

    if not selected:
        selected = test_chips[:3]
    return selected


def plot_qualitative_grid(
    protocol: str = "fixed-final",
    device_str: str = "auto",
    seed: int = 42,
    cv_json: str = "experiments/logs/gulf_loco_lr_cv.json",
    output_path: str = "reports/figures/fig4_qualitative_predictions.png",
) -> Path:
    manifest_path = Path("data/processed/chips/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    try:
        norm_stats, _ = resolve_norm_stats("target_welford")
    except FileNotFoundError:
        norm_stats = {}

    try:
        src_norm_stats, _ = resolve_norm_stats("source_welford")
    except FileNotFoundError:
        src_norm_stats = norm_stats

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    val_manifest = [c for c in manifest if c.get("split") == "val"]
    val_imgs = np.stack([np.load(str(c["img_path"]).replace("\\", "/")).astype(np.float32) for c in val_manifest])
    val_masks = np.stack([np.load(str(c["mask_path"]).replace("\\", "/")).astype(np.uint8) for c in val_manifest])
    detector = SpectralThresholdDetector()
    detector.fit_on_val(val_imgs, val_masks)

    unet_src = _load_unet("experiments/checkpoints/unet_source/best_model.pt", device)

    use_final = (protocol == "fixed-final")
    ckpt_fname = "final_model.pt" if use_final else "best_model.pt"

    dino_all, dino_all_p = _load_dinov2_lora(
        [
            Path(f"experiments/checkpoints/dinov2_lora_all_seed{seed}/{ckpt_fname}"),
            Path(f"experiments/checkpoints/dinov2_lora_all_seed{seed}/best_model.pt"),
        ],
        device,
    )
    unet_tgt, unet_tgt_p = _load_optional_unet(
        [
            Path(f"experiments/checkpoints/unet_target_all_seed{seed}/{ckpt_fname}"),
            Path("experiments/checkpoints/unet_target/final_model.pt"),
            Path("experiments/checkpoints/unet_target/best_model.pt"),
        ],
        device,
    )

    cv_lr_tag = _resolve_cv_lr_tag(Path(cv_json))
    sft_cands: list[Path] = []
    if cv_lr_tag is not None:
        sft_cands.append(Path(f"experiments/checkpoints/unet_source_ft_srcpaired_all_lr{cv_lr_tag}_seed{seed}/{ckpt_fname}"))
    sft_cands.extend([
        Path(f"experiments/checkpoints/unet_source_ft_all_seed{seed}/{ckpt_fname}"),
        Path(f"experiments/checkpoints/unet_source_ft_20_lr5e-05_seed{seed}/{ckpt_fname}"),
    ])
    unet_sft, unet_sft_p = _load_optional_unet(sft_cands, device)

    print(f"[Qualitative Fig. 5 | protocol={protocol} | device={device}]")
    print(f"  DINOv2-LoRA (All):  {dino_all_p}")
    print(f"  Target U-Net (All): {unet_tgt_p}")
    print(f"  Source-FT (All):    {unet_sft_p}")
    print("  Source U-Net (0s):  experiments/checkpoints/unet_source/best_model.pt")

    selected_chips = _select_representative_chips(manifest)

    cols = ["Sentinel-2 (RGB)", "Ground Truth"]
    if dino_all is not None:
        cols.append("DINOv2-LoRA\n(All, Fin)" if use_final else "DINOv2-LoRA\n(All)")
    if unet_tgt is not None:
        cols.append("Target U-Net 6B\n(All, Fin)" if use_final else "Target U-Net 6B")
    if unet_sft is not None:
        sft_lbl = "Source-FT 6B\n(CV-LR, Fin)" if (cv_lr_tag and unet_sft_p and f"lr{cv_lr_tag}" in str(unet_sft_p)) else "Source-FT 6B\n(All, Fin)"
        cols.append(sft_lbl)
    cols.extend(["Source U-Net\n(TgtW, 0-step)", "Source U-Net\n(SrcW, 0-step)", "Spectral\nThreshold"])

    fig, axes = plt.subplots(
        len(selected_chips),
        len(cols),
        figsize=(2.95 * len(cols), 3.15 * len(selected_chips)),
        dpi=300,
    )
    axes = np.atleast_2d(axes)

    for col_idx, col_name in enumerate(cols):
        axes[0, col_idx].set_title(col_name, fontsize=10.5, fontweight="bold", pad=7)

    bands_6 = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    bands_rgb = ["B4", "B3", "B2"]
    for row_idx, chip in enumerate(selected_chips):
        p_img = str(chip["img_path"]).replace("\\", "/")
        p_mask = str(chip["mask_path"]).replace("\\", "/")

        raw_img = np.load(p_img).astype(np.float32)
        mask = np.load(p_mask).astype(np.uint8).squeeze()

        rgb = raw_img[[2, 1, 0]].transpose(1, 2, 0)
        p2, p98 = np.percentile(rgb, (2, 98))
        rgb_disp = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)

        pred_thresh = detector.predict(raw_img).squeeze()

        src_ds = ChipDataset([chip], norm_stats=src_norm_stats, band_names=bands_6, augment=False)
        tgt_ds = ChipDataset([chip], norm_stats=norm_stats, band_names=bands_6, augment=False)
        rgb_ds = ChipDataset([chip], norm_stats=norm_stats, band_names=bands_rgb, augment=False) if dino_all is not None else None
        with torch.no_grad():
            x_src = src_ds[0][0].unsqueeze(0).to(device)
            x_tgt = tgt_ds[0][0].unsqueeze(0).to(device)
            pred_unet_src_srcw = (torch.sigmoid(unet_src(x_src).float()) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
            pred_unet_src_tgtw = (torch.sigmoid(unet_src(x_tgt).float()) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
            pred_unet_tgt = (
                (torch.sigmoid(unet_tgt(x_tgt).float()) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
                if unet_tgt is not None else None
            )
            pred_unet_sft = (
                (torch.sigmoid(unet_sft(x_tgt).float()) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
                if unet_sft is not None else None
            )
            pred_dino_all = (
                (torch.sigmoid(dino_all(rgb_ds[0][0].unsqueeze(0).to(device)).float()) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
                if dino_all is not None else None
            )

        human_row_labels = {
            "test_10916": "(1) Egypt Utility",
            "test_8113": "(2) Algeria Utility",
            "test_55520": "(3) Egypt Small\n(conf=B)",
            "test_8114": "(4) Algeria Adjacent\nControl",
        }
        reg = chip.get("region", "")
        if chip["site_id"] in human_row_labels:
            tag = human_row_labels[chip["site_id"]]
        else:
            tag = f"({row_idx + 1}) {reg or chip['site_id']}"
            if not chip.get("is_positive", True):
                tag += "\nControl"

        axes[row_idx, 0].imshow(rgb_disp)
        axes[row_idx, 0].set_ylabel(tag, fontsize=9.2, fontweight="semibold")

        axes[row_idx, 1].imshow(rgb_disp)
        if mask.sum() > 0:
            axes[row_idx, 1].imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.65)
        else:
            axes[row_idx, 1].text(
                128, 128, "Zero-Panel\nControl", color="white", fontsize=9.5, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="round", facecolor="black", alpha=0.6),
            )

        panels = []
        if pred_dino_all is not None:
            panels.append((pred_dino_all, "spring", "deepskyblue"))
        if pred_unet_tgt is not None:
            panels.append((pred_unet_tgt, "plasma", "orange"))
        if pred_unet_sft is not None:
            panels.append((pred_unet_sft, "viridis", "gold"))
        panels.extend([
            (pred_unet_src_tgtw, "cool", "cyan"),
            (pred_unet_src_srcw, "Wistia", "yellow"),
            (pred_thresh, "winter", "lime"),
        ])
        for offset, (pred_arr, cmap_name, txt_col) in enumerate(panels, start=2):
            axes[row_idx, offset].imshow(rgb_disp)
            if pred_arr.sum() > 0:
                axes[row_idx, offset].imshow(np.ma.masked_where(pred_arr == 0, pred_arr), cmap=cmap_name, alpha=0.65)
            else:
                axes[row_idx, offset].text(
                    128, 128, "No Detection\n(0 positive px)", color=txt_col, fontsize=9.2, ha="center", va="center", weight="bold",
                    bbox=dict(boxstyle="round", facecolor="black", alpha=0.6),
                )

        for col_idx in range(len(cols)):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 5 qualitative predictions grid.")
    parser.add_argument("--protocol", default="fixed-final", choices=["fixed-final", "best-val"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-json", default="experiments/logs/gulf_loco_lr_cv.json")
    parser.add_argument("--output", default="reports/figures/fig4_qualitative_predictions.png")
    args = parser.parse_args()
    plot_qualitative_grid(
        protocol=args.protocol,
        device_str=args.device,
        seed=args.seed,
        cv_json=args.cv_json,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

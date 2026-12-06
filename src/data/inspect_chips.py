"""
src/data/inspect_chips.py
=========================
Visual chip inspection & +/-1 px boundary-quantization / label integrity audit.

Usage:
  python src/data/inspect_chips.py                     # 20 random chips across dataset
  python src/data/inspect_chips.py --split test --boundary-audit
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.training.evaluate import boundary_quantization_sensitivity, compute_iou, _binary_dilate_1px, _binary_erode_1px


def robust_scale(img):
    """Percentile clip to 2-98% for clean satellite display."""
    p2, p98 = np.percentile(img, (2, 98))
    if p98 > p2:
        scaled = np.clip((img - p2) / (p98 - p2), 0.0, 1.0)
    else:
        scaled = np.zeros_like(img)
    return scaled


def run_boundary_audit(entries: list, output_json: Path) -> dict:
    """Compute per-chip and pooled +/-1 px morphological IoU sensitivity and raster sanity checks."""
    per_chip = []
    all_masks = []
    all_eroded = []
    all_dilated = []

    for c in entries:
        img_p = str(c["img_path"]).replace("\\", "/")
        mask_p = str(c["mask_path"]).replace("\\", "/")
        img = np.load(img_p)
        mask = np.load(mask_p).squeeze()

        finite_ok = bool(np.all(np.isfinite(img)))
        valid_ratio = float((img > 1e-4).any(axis=0).mean())
        sens = boundary_quantization_sensitivity(mask, radius_px=1)

        m_bool = (mask > 0.5)
        all_masks.append(m_bool)
        all_eroded.append(_binary_erode_1px(m_bool, iterations=1))
        all_dilated.append(_binary_dilate_1px(m_bool, iterations=1))

        rec = {
            "chip_id": c["chip_id"],
            "site_id": c["site_id"],
            "region": c.get("region", "unknown"),
            "is_positive": bool(c.get("is_positive", True)),
            "panel_pixel_fraction": float(c.get("panel_pixel_fraction", 0.0)),
            "finite_ok": finite_ok,
            "valid_ratio": valid_ratio,
            **sens,
        }
        per_chip.append(rec)

    pooled_erode_iou = compute_iou(np.stack(all_masks), np.stack(all_eroded)) if all_masks else 0.0
    pooled_dilate_iou = compute_iou(np.stack(all_masks), np.stack(all_dilated)) if all_masks else 0.0

    pos_records = [r for r in per_chip if r["n_positive_pixels"] > 0]
    summary = {
        "n_chips_audited": len(per_chip),
        "n_positive_chips": len(pos_records),
        "all_finite": all(r["finite_ok"] for r in per_chip),
        "min_valid_ratio": min((r["valid_ratio"] for r in per_chip), default=0.0),
        "pooled_iou_1px_erosion": float(pooled_erode_iou),
        "pooled_iou_1px_dilation": float(pooled_dilate_iou),
        "mean_chip_iou_1px_erosion": float(np.mean([r["iou_vs_eroded"] for r in pos_records])) if pos_records else 0.0,
        "mean_chip_iou_1px_dilation": float(np.mean([r["iou_vs_dilated"] for r in pos_records])) if pos_records else 0.0,
        "chips": per_chip,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Boundary Quantization & Label Sanity Audit ===")
    print(f"Chips audited: {summary['n_chips_audited']} (positive={summary['n_positive_chips']}) | All finite={summary['all_finite']} | Min valid ratio={summary['min_valid_ratio']:.3f}")
    print(f"Pooled 10 m (+/-1 px) Ground-Truth Sensitivity:")
    print(f"  - Pooled IoU vs. 1-px ERODED  masks: {pooled_erode_iou:.4f} (chip mean={summary['mean_chip_iou_1px_erosion']:.4f})")
    print(f"  - Pooled IoU vs. 1-px DILATED masks: {pooled_dilate_iou:.4f} (chip mean={summary['mean_chip_iou_1px_dilation']:.4f})")
    print(f"Saved audit report to {output_json}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect Sentinel-2 solar chips and run boundary quantization audit.")
    parser.add_argument("--split", type=str, default="all", choices=["all", "test", "val", "train", "source"],
                        help="Inspect a specific split or random 20 chips across all splits")
    parser.add_argument("--boundary-audit", action="store_true",
                        help="Run +/-1 px morphological quantization audit and save JSON summary")
    args = parser.parse_args()

    manifest_path = Path("data/processed/chips/manifest.json")
    if not manifest_path.exists():
        print(f"Manifest {manifest_path} does not exist yet!")
        return

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    print(f"Total chips in manifest: {len(manifest)}")
    if len(manifest) == 0:
        return

    if args.split != "all":
        selected = [c for c in manifest if c.get("split") == args.split]
        print(f"Selected all {len(selected)} chips in split '{args.split}'.")
        out_fig = Path(f"data/processed/chip_inspection_{args.split}.png")
    else:
        random.seed(42)
        n_sample = min(20, len(manifest))
        pos = [c for c in manifest if c.get("is_positive", True)]
        neg = [c for c in manifest if not c.get("is_positive", True)]

        sample_pos = random.sample(pos, min(14, len(pos)))
        sample_neg = random.sample(neg, min(6, len(neg)))
        selected = sample_pos + sample_neg
        if len(selected) < n_sample:
            selected = random.sample(manifest, n_sample)
        random.shuffle(selected)
        selected = selected[:n_sample]
        out_fig = Path("data/processed/chip_inspection_20.png")

    if not selected:
        print(f"No chips found for split '{args.split}'.")
        return

    if args.boundary_audit:
        audit_name = "boundary_quantization_audit.json" if args.split == "test" else f"boundary_quantization_{args.split}_audit.json"
        run_boundary_audit(selected, Path("reports") / audit_name)

    n_cols = 4
    n_rows = (len(selected) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for i, chip_info in enumerate(selected):
        ax = axes[i]
        img = np.load(str(chip_info["img_path"]).replace("\\", "/"))
        mask = np.load(str(chip_info["mask_path"]).replace("\\", "/")).squeeze()

        rgb = np.stack([img[2], img[1], img[0]], axis=-1)
        rgb_disp = robust_scale(rgb)

        ax.imshow(rgb_disp)
        if mask.sum() > 0:
            overlay = np.zeros((*mask.shape, 4))
            overlay[mask > 0] = [1.0, 0.1, 0.1, 0.45]
            ax.imshow(overlay)

        split = chip_info.get("split", "unknown")
        reg = chip_info.get("region", "")
        reg_tag = f"-{reg}" if reg else ""
        pos_str = f"POS ({chip_info['panel_pixel_fraction']*100:.2f}%)" if chip_info.get("is_positive", True) else f"NEG ({chip_info.get('stratum', 'ctrl')})"
        ax.set_title(f"[{split.upper()}{reg_tag}] {chip_info['chip_id']}\n{pos_str}", fontsize=8.5)
        ax.axis("off")

    for j in range(len(selected), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved visual inspection plot to {out_fig} successfully!")


if __name__ == "__main__":
    main()

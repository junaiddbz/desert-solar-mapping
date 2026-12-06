"""
src/data/freeze_manifest.py
===========================
Dataset Integrity Validation & Immutable SHA-256 Lock Generator.

Validates every chip referenced in data/processed/chips/manifest.json,
verifies zero cross-split leakage across updated splits (including EG+DZ test
and pure-negative desert controls), recomputes domain normalization statistics
strictly from the TRAIN split, and freezes data/processed/chips/dataset_lock.json.

Usage:
  python src/data/freeze_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import argparse
from src.data.chips import compute_normalization_stats_from_chips
from src.data.normalization import CANONICAL_S2_BANDS, compute_band_spatial_stats, save_stats, verify_stats


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Validate chip arrays, compute train norm stats, and freeze manifest lock.")
    parser.add_argument("--strict-20m-variance", action="store_true",
                        help="Fail if median within-chip std on any optical/SWIR band is < 1e-3.")
    args = parser.parse_args()
    manifest_path = Path("data/processed/chips/manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    if not manifest:
        raise ValueError("Manifest is empty.")

    print(f"Validating {len(manifest)} chips in {manifest_path}...")
    bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]

    chip_ids = set()
    sites_by_split = {}
    pos_sites_by_split = {}
    split_summary = {}
    region_summary = Counter()
    split_band_stds: dict[str, list[list[float]]] = {}

    for idx, entry in enumerate(manifest):
        cid = entry.get("chip_id")
        if cid in chip_ids:
            raise ValueError(f"Duplicate chip_id detected: {cid}")
        chip_ids.add(cid)

        split = entry.get("split", "unknown")
        sid = str(entry.get("site_id", ""))
        is_pos = bool(entry.get("is_positive", True))
        reg = str(entry.get("region", "unknown"))

        sites_by_split.setdefault(split, set()).add(sid)
        if is_pos:
            pos_sites_by_split.setdefault(split, set()).add(sid)
        if split == "test":
            region_summary[(reg, "pos" if is_pos else "neg")] += 1

        sp_rec = split_summary.setdefault(split, {"total_chips": 0, "positive_chips": 0, "negative_chips": 0})
        sp_rec["total_chips"] += 1
        if is_pos:
            sp_rec["positive_chips"] += 1
        else:
            sp_rec["negative_chips"] += 1

        img_p = Path(str(entry["img_path"]).replace("\\", "/"))
        mask_p = Path(str(entry["mask_path"]).replace("\\", "/"))
        if not img_p.exists() or not mask_p.exists():
            raise FileNotFoundError(f"Missing chip raster/mask for #{idx} ({cid}): {img_p}, {mask_p}")

        img = np.load(img_p)
        mask = np.load(mask_p)
        b_stats = compute_band_spatial_stats(img, list(CANONICAL_S2_BANDS), min_std=1e-4)
        split_band_stds.setdefault(split, []).append(
            [b_stats["bands"][b]["std"] for b in CANONICAL_S2_BANDS]
        )
        if img.shape != (6, 256, 256):
            raise ValueError(f"Invalid image shape for {cid}: {img.shape}")
        if mask.shape not in ((256, 256), (1, 256, 256)):
            raise ValueError(f"Invalid mask shape for {cid}: {mask.shape}")
        if not np.all(np.isfinite(img)):
            raise ValueError(f"Non-finite values in image for {cid}")
        if not np.isin(mask, [0, 1]).all():
            raise ValueError(f"Non-binary values in mask for {cid}")

        actual_frac = float((mask > 0).mean())
        if not is_pos and actual_frac != 0.0:
            raise ValueError(f"Negative chip {cid} has non-zero mask pixels ({actual_frac:.6f})!")
        if is_pos and actual_frac == 0.0:
            raise ValueError(f"Positive chip {cid} has empty mask!")

    # Leakage checks across root site IDs (for non-negative chips)
    def root_uids(split_name: str) -> set:
        return {
            s.split("_")[-1]
            for s in sites_by_split.get(split_name, set())
            if not s.startswith("neg_")
        }

    for a, b in (("train", "test"), ("val", "test"), ("source", "test"), ("train", "val")):
        overlap = root_uids(a).intersection(root_uids(b))
        if overlap:
            raise AssertionError(f"Spatial leakage detected between {a} and {b}: {sorted(list(overlap))[:10]}")

    # Check non-test pure negatives don't accidentally exist outside test
    bad_pure_neg = [
        e["chip_id"] for e in manifest
        if str(e.get("site_id", "")).startswith("neg_") and e.get("split") != "test"
    ]
    if bad_pure_neg:
        raise AssertionError(f"Pure-negative control chips found outside test split: {bad_pure_neg[:5]}")

    # Recompute target TRAIN normalization statistics strictly from train chips
    train_paths = [str(e["img_path"]).replace("\\", "/") for e in manifest if e.get("split") == "train"]
    if not train_paths:
        raise ValueError("No train chips found to compute norm_stats.json!")
    norm_stats = compute_normalization_stats_from_chips(train_paths, band_names=bands)

    splits_norm = Path("data/splits/norm_stats.json")
    proc_norm = Path("data/processed/norm_stats.json")
    save_stats(norm_stats, str(splits_norm))
    if proc_norm.parent.exists():
        save_stats(norm_stats, str(proc_norm))
    verify_stats(str(splits_norm))

    src_norm = Path("data/splits/norm_stats_source.json")
    proc_src_norm = Path("data/processed/norm_stats_source.json")
    source_paths = [str(e["img_path"]).replace("\\", "/") for e in manifest if e.get("split") == "source"]
    # Preserve an existing strict 80% source-train norm_stats_source.json (computed by train.py without
    # source-val leakage); only initialize from all source chips if no source stats file exists yet.
    if src_norm.exists():
        verify_stats(str(src_norm))
        if proc_src_norm.parent.exists() and not proc_src_norm.exists():
            save_stats(json.loads(src_norm.read_text(encoding="utf-8")), str(proc_src_norm))
    elif source_paths:
        src_stats = compute_normalization_stats_from_chips(source_paths, band_names=bands)
        save_stats(src_stats, str(src_norm))
        if proc_src_norm.parent.exists():
            save_stats(src_stats, str(proc_src_norm))
        verify_stats(str(src_norm))
    elif proc_src_norm.exists():
        src_norm = proc_src_norm

    band_std_summary = {}
    for sp, rows in sorted(split_band_stds.items()):
        med_stds = np.median(np.asarray(rows, dtype=np.float64), axis=0)
        band_std_summary[sp] = {b: round(float(v), 6) for b, v in zip(CANONICAL_S2_BANDS, med_stds)}
        if args.strict_20m_variance:
            low = [b for b, v in band_std_summary[sp].items() if v < 1e-3]
            if low:
                raise AssertionError(
                    f"Split '{sp}' fails --strict-20m-variance: median within-chip std < 1e-3 for bands {low} ({band_std_summary[sp]})"
                )

    for sp, rec in split_summary.items():
        rec["unique_sites"] = len(sites_by_split.get(sp, set()))
        rec["positive_sites"] = len(pos_sites_by_split.get(sp, set()))

    manifest_sha256 = _sha256(manifest_path)
    lock_payload = {
        "frozen_at_epoch": time.time(),
        "manifest_path": str(manifest_path).replace("\\", "/"),
        "manifest_sha256": manifest_sha256,
        "total_chips": len(manifest),
        "splits": split_summary,
        "band_within_chip_median_std": band_std_summary,
        "test_region_breakdown": {f"{reg}_{kind}": cnt for (reg, kind), cnt in sorted(region_summary.items())},
        "norm_stats_sha256": _sha256(splits_norm),
        "norm_stats_source_sha256": _sha256(src_norm) if src_norm.exists() else "missing",
    }

    lock_path = manifest_path.with_name("dataset_lock.json")
    tmp_p = lock_path.with_name(f".{lock_path.name}.tmp")
    with open(tmp_p, "w") as f:
        json.dump(lock_payload, f, indent=2)
    os.replace(tmp_p, lock_path)

    print("\n=== Dataset Frozen & Certified ===")
    print(f"Manifest SHA-256: {manifest_sha256}")
    for sp, rec in sorted(split_summary.items()):
        print(f"  - {sp:<8s}: {rec['total_chips']:>4d} chips (pos={rec['positive_chips']}, neg={rec['negative_chips']}, sites={rec['unique_sites']})")
    print(f"Test region breakdown: {lock_payload['test_region_breakdown']}")
    print(f"Saved immutable lock to {lock_path}")


if __name__ == "__main__":
    main()

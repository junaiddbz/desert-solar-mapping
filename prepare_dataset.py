#!/usr/bin/env python3
"""
prepare_dataset.py
==================
End-to-end Google Earth Engine dataset export, boundary quantization audit,
stratified desert control sampling, normalization, and SHA-256 manifest lock.

Requires Python + Earth Engine authentication (`earthengine-api`) for GEE exports.
To run only the local boundary quantization & raster sanity audit without GEE:
  python prepare_dataset.py --audit-only
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _has_test_chips_on_disk() -> bool:
    """Return True only when manifest.json exists and at least one test .npy chip is present on disk."""
    manifest_p = PROJECT_ROOT / "data" / "processed" / "chips" / "manifest.json"
    if not manifest_p.exists():
        return False
    with open(manifest_p, "r") as f:
        manifest = json.load(f)
    return any(
        c.get("split") == "test"
        and (PROJECT_ROOT / str(c.get("img_path", "")).replace("\\", "/")).is_file()
        and (PROJECT_ROOT / str(c.get("mask_path", "")).replace("\\", "/")).is_file()
        for c in manifest
    )


def _splits_needing_hard_neg_refresh(requested: str) -> str:
    """Only refresh splits missing on-disk .npy chips or lacking adjacent hard-negative chips."""
    manifest_p = PROJECT_ROOT / "data" / "processed" / "chips" / "manifest.json"
    if not manifest_p.exists():
        return requested
    with open(manifest_p, "r") as f:
        manifest = json.load(f)
    needs = []
    for sp in [s.strip() for s in requested.split(",") if s.strip()]:
        sp_entries = [c for c in manifest if c.get("split") == sp]
        on_disk_entries = [
            c for c in sp_entries
            if (PROJECT_ROOT / str(c.get("img_path", "")).replace("\\", "/")).is_file()
            and (PROJECT_ROOT / str(c.get("mask_path", "")).replace("\\", "/")).is_file()
        ]
        all_present = bool(sp_entries) and len(on_disk_entries) == len(sp_entries)
        has_adj_neg = any(
            not c.get("is_positive", True) and not str(c.get("site_id", "")).startswith("neg_")
            for c in on_disk_entries
        )
        if not (all_present and has_adj_neg):
            needs.append(sp)
        else:
            print(f"[Resume Skip] Split '{sp}' already has {len(on_disk_entries)} on-disk chips including adjacent hard negatives.")
    return ",".join(needs)


def run_step(cmd: list, desc: str):
    print(f"\n{'='*70}\n>>> {desc}\nCMD: {' '.join(cmd)}\n{'='*70}")
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        print(f"FAILED: {desc} exited with code {res.returncode}")
        sys.exit(res.returncode)
    print(f"COMPLETED: {desc}")


def _run_one_site_verification(gee_project: str, test_geojson: str) -> None:
    """Export one test site composite and verify non-flat 20 m SWIR/NIR spatial variance."""
    import shutil
    import tempfile
    import time
    import urllib.request
    import ee
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import rasterio

    from src.data.gee_pipeline import build_s2_composite, initialize_gee
    from src.data.normalization import compute_band_spatial_stats

    initialize_gee(gee_project)
    gdf = gpd.read_file(test_geojson)
    if gdf.empty:
        raise ValueError(f"Empty GeoJSON for 1-site verification: {test_geojson}")
    row = gdf.iloc[0]
    bounds = row.geometry.bounds
    cx, cy = (bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0
    reg = ee.Geometry.BBox(cx - 0.02, cy - 0.02, cx + 0.02, cy + 0.02)
    bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    t0 = time.time()
    comp = build_s2_composite(reg, "2022-01-01", "2022-12-31", bands)
    url = comp.getDownloadURL({"scale": 10, "crs": "EPSG:4326", "region": reg, "format": "GEO_TIFF"})
    tmp = Path(tempfile.mkdtemp()) / "probe.tif"
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=256 * 1024)
    dt = max(0.01, time.time() - t0)
    size_mb = tmp.stat().st_size / (1024 * 1024)
    print(f"Downloaded 1-site GeoTIFF: {size_mb:.2f} MB in {dt:.1f}s ({size_mb/dt*1024:.0f} KB/s)")
    with rasterio.open(tmp) as src:
        arr = src.read().astype(np.float32)

    st = compute_band_spatial_stats(arr, bands, min_std=1e-3)
    print("1-Site Shape:", arr.shape, "| Stds:", {k: round(v["std"], 5) for k, v in st["bands"].items()})

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=140)
    for ax, idx in zip(axes, (2, 3, 4, 5)):
        band_img = arr[idx]
        lo, hi = np.percentile(band_img[np.isfinite(band_img)], (2, 98))
        scaled = np.clip((band_img - lo) / max(1e-6, hi - lo), 0.0, 1.0)
        ax.imshow(scaled, cmap="gray")
        ax.set_title(f"{bands[idx]} (std={st['bands'][bands[idx]]['std']:.4f})")
        ax.axis("off")
    out_png = Path("scratch/verify_one_site_20m.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 1-site visual check to {out_png}")
    if not st["all_bands_spatially_valid"]:
        raise RuntimeError(f"Flat bands detected in 1-site GEE verification: {st}")


def main():
    parser = argparse.ArgumentParser(description="Execute boundary audit, GEE dataset export, and SHA-256 lock.")
    parser.add_argument("--audit-only", action="store_true", help="Only run local test-chip boundary quantization audit")
    parser.add_argument("--gee-project", type=str, default=os.environ.get("GEE_PROJECT", ""),
                        help="Google Earth Engine cloud project ID (defaults to GEE_PROJECT env var)")
    parser.add_argument("--n-negatives", type=int, default=150, help="Number of pure-negative desert control chips (default: 150)")
    parser.add_argument("--max-source", type=int, default=484, help="Max temperate source sites to export (default: 484)")
    parser.add_argument("--refresh-splits", type=str, default="source,test,val,train",
                        help="Splits to refresh at 0.075 deg if missing on-disk chips or lacking hard negatives")
    parser.add_argument("--force-refresh", action="store_true",
                        help="Force re-download of --refresh-splits even if hard negatives already exist")
    parser.add_argument("--resume", action="store_true",
                        help="Resume interrupted download without wiping already-exported manifest entries")
    parser.add_argument("--test-geojson", type=str, default="data/splits/test_curated_2022.geojson",
                        help="Path to held-out positive test GeoJSON (default: curated 2022 polygons)")
    parser.add_argument("--strict-20m-variance", action="store_true",
                        help="Enforce non-flat spatial variance on 20 m bands during export and manifest freeze")
    parser.add_argument("--verify-one-site", action="store_true",
                        help="Export and verify a single test site first to confirm non-flat B8A/B11/B12 resolution")
    parser.add_argument("--skip-site-export", action="store_true",
                        help="Skip site chip downloads and proceed straight to pure negatives + manifest lock")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent GEE workers (default: 4)")
    parser.add_argument("--drive-backup-dir", type=str, default="",
                        help="Incremental backup dir (auto-detects /content/drive/MyDrive/solar_mapping_checkpoint if mounted)")
    args = parser.parse_args()

    backup_dir = args.drive_backup_dir
    if not backup_dir:
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.is_dir():
            backup_dir = str(drive_root / "solar_mapping_checkpoint")
            print(f"[Auto Checkpoint] Google Drive detected -> incremental backup at {backup_dir}")

    if not args.force_refresh and not args.verify_one_site and _has_test_chips_on_disk():
        # Pre-export boundary check when keeping existing on-disk test chips
        run_step(
            [sys.executable, "src/data/inspect_chips.py", "--split", "test", "--boundary-audit"],
            "Step 1: Test Split Visual Inspection & +/-1 px Boundary Quantization Audit",
        )

    if args.audit_only:
        if args.force_refresh or not (PROJECT_ROOT / "reports/boundary_quantization_audit.json").exists():
            run_step(
                [sys.executable, "src/data/inspect_chips.py", "--split", "test", "--boundary-audit"],
                "Step 1: Test Split Visual Inspection & +/-1 px Boundary Quantization Audit",
            )
        print("\nBoundary audit complete. Inspect reports/boundary_quantization_audit.json and data/processed/chip_inspection_test.png.")
        return

    if not args.gee_project.strip():
        print("ERROR: --gee-project (or GEE_PROJECT environment variable) is required for live Earth Engine exports.")
        sys.exit(2)

    if args.verify_one_site:
        _run_one_site_verification(args.gee_project, args.test_geojson)
        return

    # Step 2: Offline dry-run clearance check for pure-negative sampling
    run_step(
        [sys.executable, "src/data/download_negatives.py", "--dry-run", "--n-total", str(args.n_negatives), "--test-geojson", args.test_geojson],
        "Step 2: Pure-Negative Desert Control Clearance Dry-Run",
    )

    # Step 3: Export multi-region scenes + adjacent hard negatives (0.075 deg boxes)
    if not args.skip_site_export:
        if args.resume:
            refresh_arg = ""
            should_run_sites = True
            print("\n[Resume Export] Keeping already-exported chips in manifest.json and downloading remaining sites only.")
        else:
            refresh_arg = args.refresh_splits if args.force_refresh else _splits_needing_hard_neg_refresh(args.refresh_splits)
            should_run_sites = bool(refresh_arg or not (PROJECT_ROOT / "data" / "processed" / "chips" / "manifest.json").exists())
        if should_run_sites:
            cmd_sites = [
                sys.executable, "src/data/download_chips_full.py",
                "--refresh-splits", refresh_arg,
                "--max-source", str(args.max_source),
                "--test-geojson", args.test_geojson,
                "--box-deg", "0.075",
                "--negative-fraction", "0.30",
                "--workers", str(args.workers),
                "--gee-project", args.gee_project,
            ]
            if args.strict_20m_variance:
                cmd_sites.append("--strict-20m-variance")
            if backup_dir:
                cmd_sites.extend(["--drive-backup-dir", backup_dir])
            run_step(cmd_sites, "Step 3: GEE Multi-Region Site & Adjacent Hard-Negative Export")
        else:
            print("\n[Site Export Skipped] All requested splits already contain adjacent hard negatives.")

    # Step 4: Export stratified pure-negative desert control test chips
    cmd_neg = [
        sys.executable, "src/data/download_negatives.py",
        "--n-total", str(args.n_negatives),
        "--test-geojson", args.test_geojson,
        "--workers", str(args.workers),
        "--gee-project", args.gee_project,
    ]
    if backup_dir:
        cmd_neg.extend(["--drive-backup-dir", backup_dir])
    if args.force_refresh and not args.resume:
        cmd_neg.extend(["--clean", "--force-refresh"])
    if args.strict_20m_variance:
        cmd_neg.append("--strict-20m-variance")
    run_step(cmd_neg, "Step 4: GEE Stratified Pure-Negative Desert Control Export")

    # Step 5: Validate arrays, compute train normalization stats, and freeze manifest lock
    cmd_freeze = [sys.executable, "src/data/freeze_manifest.py"]
    if args.strict_20m_variance:
        cmd_freeze.append("--strict-20m-variance")
    run_step(
        cmd_freeze,
        "Step 5: Validate Dataset Integrity, Compute Train Norm Stats & Freeze Manifest Lock",
    )
    run_step(
        [sys.executable, "src/data/inspect_chips.py", "--split", "test", "--boundary-audit"],
        "Step 6: Post-Export Test Split Inspection & +/-1 px Boundary Quantization Audit",
    )

    print("\n" + "=" * 70)
    print("DATASET PIPELINE COMPLETED SUCCESSFULLY! Manifest and lock frozen cleanly.")
    print("=" * 70)


if __name__ == "__main__":
    main()

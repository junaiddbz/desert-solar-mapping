"""
src/data/download_chips_full.py
================================
Full-scale batch chip download with resume capability.

Downloads all sites from each split (or up to --max-N per split),
skipping sites that already have chips in the manifest.

Targets (Multi-Region Desert Benchmark):
  test:   ~54 candidate sites (Egypt + Algeria) + adjacent hard negatives
  val:    ~44 candidate sites (Morocco validation domain) + adjacent hard negatives
  train:  ~120 candidate sites (MENA adaptation domain) + adjacent hard negatives
  source: ~80 candidate sites (Global temperate source baseline)

Uses 0.09 deg (~10 km) download boxes so tile_site_geotiff() can harvest adjacent
hard negatives while rasterizing ALL intersecting PV polygons in the scene.
"""

import argparse
import concurrent.futures
import os
import shutil
import sys
import threading
import time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pathlib import Path
import json
import urllib.request
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box as shapely_box
import ee
from tqdm import tqdm

from src.data.gee_pipeline import initialize_gee, build_s2_composite
from src.data.chips import tile_site_geotiff, compute_normalization_stats_from_chips
from src.data.normalization import compute_band_spatial_stats, save_stats, verify_stats


def _download_with_timeout(url: str, dest_path: Path, timeout_s: int = 120) -> None:
    """Download URL to dest_path cleanly with a socket timeout and atomic rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "solar-mapping-gee/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp_p, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=256 * 1024)
    if not tmp_p.exists() or tmp_p.stat().st_size == 0:
        raise IOError(f"Empty download from {url}")
    os.replace(tmp_p, dest_path)


def process_site(site_row, split_name, output_chip_dir, temp_raster_dir, bands,
                 all_pv_gdf=None, start_date="2022-01-01", end_date="2022-12-31",
                 box_deg=0.075, negative_fraction=0.30, max_retries=3,
                 strict_20m_variance: bool = False) -> list:
    site_id = str(site_row["unique_id"])
    geom = site_row["geometry"]
    region = str(site_row.get("country") or site_row.get("iso-3166-1") or "unknown")
    composite_window = f"{start_date}..{end_date}"

    minx, miny, maxx, maxy = geom.bounds
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    dx = max((maxx - minx) * 1.5, box_deg) / 2.0
    dy = max((maxy - miny) * 1.5, box_deg) / 2.0
    # Clamp half-width to stay safely within GEE's 48 MiB getDownloadURL limit (float32 6-band)
    max_half_deg = 0.055
    dx = min(dx, max_half_deg)
    dy = min(dy, max_half_deg)
    bbox = [cx - dx, cy - dy, cx + dx, cy + dy]

    ee_geom = ee.Geometry.BBox(*bbox)
    cloud_pct = 30.0
    max_scenes = 25
    comp = build_s2_composite(
        ee_geom, start_date, end_date, bands, max_cloud_pct=cloud_pct, max_scenes=max_scenes
    )

    img_path = temp_raster_dir / f"site_{split_name}_{site_id}_img.tif"
    mask_path = temp_raster_dir / f"site_{split_name}_{site_id}_mask.tif"

    # Download with retry, size/memory fallback, and relaxed cloud fallback on HTTP 400
    for attempt in range(max_retries):
        try:
            url = comp.getDownloadURL({
                "scale": 10,
                "crs": "EPSG:4326",
                "region": ee_geom,
                "format": "GEO_TIFF",
            })
            _download_with_timeout(url, img_path, timeout_s=120)
            break
        except Exception as e:
            err_s = str(e)
            if hasattr(e, "read"):
                try:
                    err_s = f"{err_s} | {e.read().decode('utf-8', 'ignore')}"
                except Exception:
                    pass
            if (
                "Total request size" in err_s or "User memory limit exceeded" in err_s
            ) and attempt < max_retries - 1:
                if "User memory limit exceeded" in err_s:
                    max_scenes = max(8, max_scenes // 2)
                else:
                    dx *= 0.75
                    dy *= 0.75
                    bbox = [cx - dx, cy - dy, cx + dx, cy + dy]
                    ee_geom = ee.Geometry.BBox(*bbox)
                comp = build_s2_composite(
                    ee_geom,
                    start_date,
                    end_date,
                    bands,
                    max_cloud_pct=cloud_pct,
                    max_scenes=max_scenes,
                )
                print(
                    f"  Retrying site {site_id} (max_scenes={max_scenes}, half_deg={dx:.4f}, attempt {attempt+2}/{max_retries})..."
                )
                continue
            if "HTTP Error 400" in err_s:
                if cloud_pct < 60.0 and attempt < max_retries - 1:
                    cloud_pct = 80.0
                    comp = build_s2_composite(
                        ee_geom,
                        start_date,
                        end_date,
                        bands,
                        max_cloud_pct=cloud_pct,
                        max_scenes=max_scenes,
                    )
                    continue
                raise RuntimeError(err_s) from e
            if attempt < max_retries - 1:
                wait = 6 * (attempt + 1)
                print(f"  Retry {attempt+1}/{max_retries} for site {site_id}: {e}. Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise

    # Rasterize the target polygon PLUS any neighboring PV polygons inside the bbox
    # so adjacent parks are never mislabeled as negative background.
    geoms_to_burn = [(geom, 1)]
    if all_pv_gdf is not None and not all_pv_gdf.empty:
        scene_box = shapely_box(*bbox)
        nearby = all_pv_gdf[all_pv_gdf.intersects(scene_box)]
        if not nearby.empty:
            geoms_to_burn = [(g, 1) for g in nearby.geometry if g is not None and not g.is_empty]

    with rasterio.open(img_path) as src:
        meta = src.meta.copy()
        transform = src.transform
        out_shape = (src.height, src.width)
        raw_scene = src.read().astype(np.float32)
        b_stats = compute_band_spatial_stats(raw_scene, bands, min_std=1e-4)
        if strict_20m_variance and not b_stats["all_bands_spatially_valid"]:
            raise RuntimeError(
                f"Flat band spatial variance for site {site_id}: {b_stats['flat_bands']} "
                f"(stds={{k: round(v['std'], 6) for k, v in b_stats['bands'].items()}})"
            )
        mask = rasterize(
            geoms_to_burn,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype=np.uint8,
        )
        meta.update({"count": 1, "dtype": "uint8", "nodata": 0})
        with rasterio.open(mask_path, "w", **meta) as dst:
            dst.write(mask, 1)

    pos_frac = max(0.05, 1.0 - float(negative_fraction))
    chips = tile_site_geotiff(
        img_path, mask_path,
        output_dir=output_chip_dir / split_name,
        min_panel_pixel_fraction=0.001,
        positive_fraction=pos_frac,
        negative_fraction=float(negative_fraction),
        hard_negative_radius_km=10.0,
        site_id=f"{split_name}_{site_id}",
        region=region,
        composite_window=composite_window,
    )

    try:
        os.remove(img_path)
        os.remove(mask_path)
    except Exception:
        pass

    return chips


def _atomic_write_json(path: Path, payload) -> None:
    tmp_p = path.with_name(f".{path.name}.tmp")
    with open(tmp_p, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_p, path)


def _sync_chips_to_backup(new_chips: list, manifest_path: Path, backup_dir: Path | None) -> None:
    if backup_dir is None:
        return
    try:
        for c in new_chips:
            for key in ("img_path", "mask_path"):
                src_p = Path(c[key])
                if src_p.exists():
                    dst_p = backup_dir / src_p
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_p, dst_p)
        dst_m = backup_dir / manifest_path
        dst_m.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, dst_m)
    except Exception as exc:
        print(f"  [WARN] Backup sync failed: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Full-scale chip download with resume & hard-negative extraction")
    parser.add_argument("--max-test",   type=int, default=54,  help="Max test sites (default: all curated EG+DZ)")
    parser.add_argument("--max-val",    type=int, default=44,  help="Max val sites (default: all 44 MA)")
    parser.add_argument("--max-train",  type=int, default=120, help="Max train sites (default: all 120)")
    parser.add_argument("--max-source", type=int, default=484, help="Max source sites (default: all 484 temperate sites)")
    parser.add_argument("--box-deg",    type=float, default=0.075, help="Min download box side in degrees (0.075 ~= 8.3 km)")
    parser.add_argument("--negative-fraction", type=float, default=0.30, help="Target adjacent hard-negative ratio")
    parser.add_argument("--refresh-splits", type=str, default="", help="Comma-separated splits to drop & re-export (e.g. test,val,train)")
    parser.add_argument("--workers",    type=int, default=4,   help="Concurrent GEE download workers (default: 4)")
    parser.add_argument("--drive-backup-dir", type=str, default="", help="Optional incremental backup directory (e.g. Google Drive checkpoint)")
    parser.add_argument("--test-geojson", type=str, default="data/splits/test_curated_2022.geojson")
    parser.add_argument("--val-geojson", type=str, default="data/splits/val.geojson")
    parser.add_argument("--train-geojson", type=str, default="data/splits/train.geojson")
    parser.add_argument("--source-geojson", type=str, default="data/splits/source.geojson")
    parser.add_argument("--all-pv-geojson", type=str, default="data/splits/all_splits.geojson")
    parser.add_argument("--strict-20m-variance", action="store_true",
                        help="Abort site export if any exported band has spatial std < 1e-4.")
    parser.add_argument("--start-date", type=str, default="2022-01-01")
    parser.add_argument("--end-date",   type=str, default="2022-12-31")
    parser.add_argument(
        "--gee-project",
        type=str,
        default=os.environ.get("GEE_PROJECT", ""),
        help="Google Earth Engine project ID (defaults to GEE_PROJECT env var)",
    )
    args = parser.parse_args()

    backup_dir = Path(args.drive_backup_dir) if args.drive_backup_dir else None
    if backup_dir is not None:
        print(f"Incremental backup enabled -> {backup_dir}")

    initialize_gee(args.gee_project)
    bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]

    chips_base_dir = Path("data/processed/chips")
    temp_raster_dir = Path("scratch/temp_rasters")
    manifest_path = chips_base_dir / "manifest.json"
    chips_base_dir.mkdir(parents=True, exist_ok=True)
    temp_raster_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    splits_plan = {
        "test":   (args.test_geojson,   args.max_test),
        "val":    (args.val_geojson,    args.max_val),
        "train":  (args.train_geojson,  args.max_train),
        "source": (args.source_geojson, args.max_source),
    }

    # Build active PV union & split lookup directly from the configured split GeoJSONs
    # (so curated --test-geojson edits/exclusions override any legacy combined GeoJSON).
    pv_frames = []
    uid_to_expected_split = {}
    for sp_name, (gpath, _) in splits_plan.items():
        gp = Path(gpath)
        if not gp.exists():
            raise FileNotFoundError(f"Split GeoJSON for '{sp_name}' not found: {gp}")
        g = gpd.read_file(gp)
        if not g.empty:
            if g.crs is None:
                g = g.set_crs("EPSG:4326")
            elif str(g.crs).upper() != "EPSG:4326":
                g = g.to_crs("EPSG:4326")
            pv_frames.append(g[["geometry"]])
            if "unique_id" in g.columns:
                for _, r in g.iterrows():
                    uid_to_expected_split[str(r["unique_id"])] = sp_name

    all_pv_gdf = (
        gpd.GeoDataFrame(pd.concat(pv_frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
        if pv_frames
        else None
    )

    # Load existing manifest, normalize slashes, and reconcile against active split GeoJSONs
    existing_manifest = []
    if manifest_path.exists():
        with open(manifest_path) as f:
            existing_manifest = json.load(f)

    refresh_set = {s.strip() for s in args.refresh_splits.split(",") if s.strip()}
    reconciled_manifest = []
    purged_cross_split = 0
    purged_refreshed = 0
    purged_missing_on_disk = 0
    for entry in existing_manifest:
        entry["img_path"] = str(entry["img_path"]).replace("\\", "/")
        entry["mask_path"] = str(entry["mask_path"]).replace("\\", "/")
        cur_split = entry.get("split", "")
        sid = str(entry.get("site_id", ""))
        uid = sid.split("_")[-1] if "_" in sid else sid
        is_pure_neg = sid.startswith("neg_")

        drop_reason = None
        if cur_split in refresh_set and not is_pure_neg:
            drop_reason = "refresh"
            purged_refreshed += 1
        elif (not is_pure_neg) and uid_to_expected_split:
            expected_split = uid_to_expected_split.get(uid)
            if expected_split != cur_split:
                drop_reason = "cross_split"
                purged_cross_split += 1
        elif not (Path(entry["img_path"]).is_file() and Path(entry["mask_path"]).is_file()):
            drop_reason = "missing_on_disk"
            purged_missing_on_disk += 1

        if drop_reason is not None:
            if drop_reason != "missing_on_disk":
                for k in ("img_path", "mask_path"):
                    old_p = Path(entry[k])
                    if old_p.exists():
                        try:
                            old_p.unlink()
                        except OSError:
                            pass
            continue
        reconciled_manifest.append(entry)

    # Clean any orphaned non-negative .npy files left in refreshed split directories
    for sp_name in refresh_set:
        sp_dir = chips_base_dir / sp_name
        if sp_dir.exists():
            for npy_p in sp_dir.glob("*.npy"):
                if not npy_p.name.startswith("neg_"):
                    try:
                        npy_p.unlink()
                    except OSError:
                        pass

    if purged_cross_split or purged_refreshed or purged_missing_on_disk:
        print(f"Manifest reconciliation: purged {purged_cross_split} cross-split/excluded stale chips, "
              f"{purged_refreshed} chips queued for refresh ({sorted(refresh_set)}), "
              f"{purged_missing_on_disk} manifest entries missing .npy files on disk.")

    already_done = {entry.get("site_id", "") for entry in reconciled_manifest}
    print(f"Active manifest baseline: {len(reconciled_manifest)} chips, {len(already_done)} unique site_id keys.")

    all_manifest = list(reconciled_manifest)
    failures = []

    total_new = 0
    for split_name, (geojson_path, max_sites) in splits_plan.items():
        gdf = gpd.read_file(geojson_path)
        gdf_proj = gdf.to_crs(gdf.estimate_utm_crs())
        gdf["_area_m2"] = gdf_proj.geometry.area
        gdf = gdf.sort_values(by="_area_m2", ascending=False).head(max_sites).reset_index(drop=True)

        def site_key(row):
            return f"{split_name}_{row['unique_id']}"

        to_download = [row for _, row in gdf.iterrows() if site_key(row) not in already_done]
        already_count = len(gdf) - len(to_download)

        print(f"\n--- Split: {split_name} ---")
        print(f"  Planned: {len(gdf)} sites | Already done: {already_count} | To download: {len(to_download)}")

        split_new_count = 0
        manifest_lock = threading.Lock()
        pending_backup = []

        def _download_one(row):
            chips = process_site(
                row,
                split_name=split_name,
                output_chip_dir=chips_base_dir,
                temp_raster_dir=temp_raster_dir,
                bands=bands,
                all_pv_gdf=all_pv_gdf,
                start_date=args.start_date,
                end_date=args.end_date,
                box_deg=args.box_deg,
                negative_fraction=args.negative_fraction,
                strict_20m_variance=args.strict_20m_variance,
            )
            for c in chips:
                c["split"] = split_name
                c["img_path"] = str(c["img_path"]).replace("\\", "/")
                c["mask_path"] = str(c["mask_path"]).replace("\\", "/")
            return chips

        n_workers = max(1, int(args.workers))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            future_to_row = {pool.submit(_download_one, row): row for row in to_download}
            for fut in tqdm(concurrent.futures.as_completed(future_to_row), total=len(to_download), desc=split_name, unit="site"):
                row = future_to_row[fut]
                try:
                    new_chips_this_site = fut.result()
                except Exception as e:
                    err_msg = str(e)
                    print(f"  ERROR site {row.get('unique_id')}: {err_msg}")
                    with manifest_lock:
                        failures.append({
                            "site_id": str(row.get("unique_id", "unknown")),
                            "split": split_name,
                            "error": err_msg,
                        })
                    continue

                if new_chips_this_site:
                    with manifest_lock:
                        all_manifest.extend(new_chips_this_site)
                        split_new_count += len(new_chips_this_site)
                        total_new += len(new_chips_this_site)
                        all_manifest.sort(key=lambda c: (str(c.get("split", "")), str(c.get("chip_id", ""))))
                        _atomic_write_json(manifest_path, all_manifest)
                        pending_backup.extend(new_chips_this_site)
                        if backup_dir is not None and len(pending_backup) >= 15:
                            _sync_chips_to_backup(pending_backup, manifest_path, backup_dir)
                            pending_backup.clear()

        if backup_dir is not None and pending_backup:
            _sync_chips_to_backup(pending_backup, manifest_path, backup_dir)
            pending_backup.clear()

        print(f"  Generated {split_new_count} new chips for {split_name}.")

    all_manifest.sort(key=lambda c: (str(c.get("split", "")), str(c.get("chip_id", ""))))
    _atomic_write_json(manifest_path, all_manifest)

    failure_log_path = chips_base_dir.parent / "acquisition_failures.json"
    _atomic_write_json(failure_log_path, failures)
    print(f"Saved acquisition audit log to {failure_log_path} ({len(failures)} failures recorded).")

    from collections import Counter
    split_counts = Counter(c.get("split") for c in all_manifest)
    print(f"\n=== Final manifest: {len(all_manifest)} total chips ===")
    for s, n in split_counts.items():
        pos_n = sum(1 for c in all_manifest if c.get("split") == s and c.get("is_positive", True))
        neg_n = n - pos_n
        print(f"  {s}: {n} chips (positive={pos_n}, negative={neg_n})")
    print(f"New chips this run: {total_new}")

    # Recompute normalization stats strictly on TRAIN chips
    train_chip_paths = [c["img_path"] for c in all_manifest if c.get("split") == "train"]
    print(f"\nRecomputing normalization stats on {len(train_chip_paths)} train chips...")
    if train_chip_paths:
        norm_stats = compute_normalization_stats_from_chips(train_chip_paths, band_names=bands)
        stats_path = "data/splits/norm_stats.json"
        save_stats(norm_stats, stats_path)
        proc_stats_path = Path("data/processed/norm_stats.json")
        if proc_stats_path.parent.exists():
            save_stats(norm_stats, str(proc_stats_path))
        print(f"Saved normalization stats to {stats_path}")
        verify_stats(stats_path)
        if backup_dir is not None:
            try:
                dst_ns = backup_dir / stats_path
                dst_ns.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stats_path, dst_ns)
            except Exception as exc:
                print(f"  [WARN] Backup sync for norm_stats failed: {exc}")
    else:
        print("WARNING: No train chips found.")


if __name__ == "__main__":
    main()


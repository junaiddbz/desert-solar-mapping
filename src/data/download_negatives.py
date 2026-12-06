"""
src/data/download_negatives.py
==============================
Stratified Pure-Negative Desert Control Chip Exporter for False-Alarm Auditing.

Samples zero-panel 256x256 Sentinel-2 chips (10 m resolution, 6 bands) across
Egypt (EG) and Algeria (DZ) stratified over 5 non-PV desert confounders:
  1. quartz_sand_dunes     (bright sand sheets & dunes)
  2. rocky_hamada          (dark gravel / limestone / basalt plains)
  3. salt_flats_sabkha     (hyper-reflective evaporite / chott / depression basins)
  4. desert_agriculture    (center-pivot & oasis irrigated fields)
  5. arid_settlements_roads (peri-urban desert corridors, compounds, roadways)

Every sampled chip center is verified to maintain strict geodesic/metric clearance
(> min_clearance_km, default 5.0 km) from ALL known Kruitwagen solar PV polygons
before GEE composite export.

Usage:
  python src/data/download_negatives.py --dry-run --n-total 90
  python src/data/download_negatives.py --n-total 90 --gee-project <YOUR_GEE_PROJECT>
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
import geopandas as gpd
import ee
from shapely.geometry import Point

from src.data.gee_pipeline import initialize_gee, build_s2_composite
from src.data.normalization import compute_band_spatial_stats


# Curated bounding boxes (min_lon, min_lat, max_lon, max_lat) across EG and DZ
# representing distinct desert land-cover confounders away from dense Benban hubs.
DESERT_CONFOUNDER_ZONES: List[Dict] = [
    # 1. Bright quartz sand dunes / sand sheets
    {"region": "EG", "stratum": "quartz_sand_dunes", "name": "great_sand_sea_eg", "bbox": (25.60, 26.20, 27.20, 27.60)},
    {"region": "EG", "stratum": "quartz_sand_dunes", "name": "farafra_dunes_eg", "bbox": (27.60, 26.70, 28.40, 27.30)},
    {"region": "DZ", "stratum": "quartz_sand_dunes", "name": "grand_erg_oriental_dz", "bbox": (6.20, 30.20, 7.80, 31.60)},
    {"region": "DZ", "stratum": "quartz_sand_dunes", "name": "grand_erg_occidental_dz", "bbox": (0.80, 29.80, 2.20, 31.00)},

    # 2. Dark rocky hamada / gravel plains
    {"region": "EG", "stratum": "rocky_hamada", "name": "eastern_desert_hamada_eg", "bbox": (32.90, 25.80, 33.80, 26.80)},
    {"region": "EG", "stratum": "rocky_hamada", "name": "gilf_kebir_plateau_eg", "bbox": (25.50, 23.20, 26.50, 24.20)},
    {"region": "DZ", "stratum": "rocky_hamada", "name": "tademait_plateau_dz", "bbox": (2.00, 28.00, 3.60, 29.00)},
    {"region": "DZ", "stratum": "rocky_hamada", "name": "tassili_rock_dz", "bbox": (7.50, 25.50, 8.80, 26.60)},

    # 3. Salt flats / sabkhas / chotts
    {"region": "EG", "stratum": "salt_flats_sabkha", "name": "qattara_sabkha_eg", "bbox": (27.20, 29.70, 28.40, 30.30)},
    {"region": "EG", "stratum": "salt_flats_sabkha", "name": "siwa_salt_lakes_eg", "bbox": (25.30, 29.10, 25.90, 29.35)},
    {"region": "DZ", "stratum": "salt_flats_sabkha", "name": "chott_melrhir_dz", "bbox": (6.00, 34.00, 6.90, 34.45)},
    {"region": "DZ", "stratum": "salt_flats_sabkha", "name": "chott_ech_chergui_dz", "bbox": (0.10, 34.10, 1.00, 34.50)},

    # 4. Irrigated desert agriculture (center-pivot & oasis fields)
    {"region": "EG", "stratum": "desert_agriculture", "name": "east_oweinat_pivots_eg", "bbox": (28.45, 22.30, 29.10, 22.85)},
    {"region": "EG", "stratum": "desert_agriculture", "name": "toshka_farms_eg", "bbox": (31.30, 22.75, 31.95, 23.20)},
    {"region": "DZ", "stratum": "desert_agriculture", "name": "oued_souf_pivots_dz", "bbox": (6.65, 33.25, 7.15, 33.65)},
    {"region": "DZ", "stratum": "desert_agriculture", "name": "adrar_oases_dz", "bbox": (-0.35, 27.60, 0.05, 28.05)},

    # 5. Arid settlements, roads & industrial corridors
    {"region": "EG", "stratum": "arid_settlements_roads", "name": "tenth_of_ramadan_corridor_eg", "bbox": (31.65, 30.20, 32.10, 30.45)},
    {"region": "EG", "stratum": "arid_settlements_roads", "name": "new_valley_road_eg", "bbox": (30.40, 25.35, 30.75, 25.60)},
    {"region": "DZ", "stratum": "arid_settlements_roads", "name": "ghardaia_corridor_dz", "bbox": (3.55, 32.35, 3.85, 32.60)},
    {"region": "DZ", "stratum": "arid_settlements_roads", "name": "ouargla_hassi_dz", "bbox": (5.20, 31.85, 5.55, 32.10)},
]


def load_all_pv_exclusion_geoms(
    split_geojson: str = "data/splits/all_splits.geojson",
    raw_mena_geojson: str = "data/raw/kruitwagen_mena.geojson",
    extra_geojsons: List[str] | None = None,
    buffer_km: float = 5.0,
):
    """Build unified metric buffer around all known PV polygons for strict zero-panel clearance."""
    frames = []
    for p in (split_geojson, raw_mena_geojson, *(extra_geojsons or [])):
        if not p:
            continue
        path = Path(p)
        if path.exists():
            gdf = gpd.read_file(path)
            if not gdf.empty:
                frames.append(gdf[["geometry"]])

    if not frames:
        raise FileNotFoundError(f"No PV polygon GeoJSON found at {split_geojson} or {raw_mena_geojson}")

    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True),
        geometry="geometry",
        crs=frames[0].crs or "EPSG:4326",
    )
    combined_m = combined.to_crs("EPSG:3857")
    buffered = combined_m.geometry.buffer(buffer_km * 1000.0)
    exclusion_union = buffered.union_all() if hasattr(buffered, "union_all") else buffered.unary_union
    return exclusion_union


def sample_negative_locations(
    n_total: int = 90,
    seed: int = 2026,
    min_clearance_km: float = 5.0,
    min_spacing_km: float = 4.0,
    extra_geojsons: List[str] | None = None,
) -> List[Dict]:
    """Deterministically sample candidate chip centers across all desert strata with PV clearance."""
    exclusion_union = load_all_pv_exclusion_geoms(extra_geojsons=extra_geojsons, buffer_km=min_clearance_km)
    rng = np.random.default_rng(seed)

    # Half-width in degrees for a ~2.7 km box (guarantees >= 256x256 px at 10 m after crop)
    half_deg = 0.015
    n_zones = len(DESERT_CONFOUNDER_ZONES)
    base_per_zone = max(1, n_total // n_zones)
    remainder = n_total - base_per_zone * n_zones

    selected: List[Dict] = []
    accepted_pts_m = []
    min_spacing_m = min_spacing_km * 1000.0

    for idx, zone in enumerate(DESERT_CONFOUNDER_ZONES):
        target_k = base_per_zone + (1 if idx < remainder else 0)
        min_lon, min_lat, max_lon, max_lat = zone["bbox"]
        zone_count = 0
        attempts = 0
        while zone_count < target_k and attempts < target_k * 40:
            attempts += 1
            lon = float(rng.uniform(min_lon + half_deg, max_lon - half_deg))
            lat = float(rng.uniform(min_lat + half_deg, max_lat - half_deg))

            pt_m = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
            if pt_m.within(exclusion_union):
                continue
            if any(pt_m.distance(prev) < min_spacing_m for prev in accepted_pts_m):
                continue

            accepted_pts_m.append(pt_m)
            zone_count += 1
            selected.append({
                "region": zone["region"],
                "stratum": zone["stratum"],
                "zone_name": zone["name"],
                "lon": lon,
                "lat": lat,
                "bbox": [lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg],
            })

    return selected


def export_negative_chips(
    candidates: List[Dict],
    output_dir: Path,
    temp_raster_dir: Path,
    bands: List[str],
    start_date: str = "2022-01-01",
    end_date: str = "2022-12-31",
    chip_size: int = 256,
    max_retries: int = 3,
    existing_ids: set = None,
    on_chip_saved=None,
    workers: int = 4,
    force_refresh: bool = False,
    strict_20m_variance: bool = False,
) -> List[dict]:
    """Download Sentinel-2 composites for pure-negative candidates and write 256x256 chips."""
    import rasterio

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_raster_dir.mkdir(parents=True, exist_ok=True)
    composite_window = f"{start_date}..{end_date}"
    existing_ids = existing_ids or set()
    write_lock = threading.Lock()

    def _process_one(idx_cand):
        idx, cand = idx_cand
        region = cand["region"]
        stratum = cand["stratum"]
        site_id = f"neg_{region}_{stratum}_{idx:03d}"
        chip_id = f"{site_id}_chip0000"
        if (not force_refresh) and chip_id in existing_ids and (output_dir / f"{chip_id}_img.npy").exists():
            return None
        bbox = cand["bbox"]
        ee_geom = ee.Geometry.BBox(*bbox)
        comp = build_s2_composite(ee_geom, start_date, end_date, bands)

        tif_path = temp_raster_dir / f"{site_id}.tif"
        downloaded = False
        for attempt in range(max_retries):
            try:
                url = comp.getDownloadURL({
                    "scale": 10,
                    "crs": "EPSG:4326",
                    "region": ee_geom,
                    "format": "GEO_TIFF",
                })
                req = urllib.request.Request(url, headers={"User-Agent": "solar-mapping-gee/1.0"})
                tmp_tif = tif_path.with_suffix(".tif.part")
                with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_tif, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f, length=256 * 1024)
                os.replace(tmp_tif, tif_path)
                downloaded = True
                break
            except Exception as e:
                if "HTTP Error 400" in str(e):
                    print(f"[WARN] HTTP 400 on negative chip {site_id}: {e}")
                    break
                if attempt < max_retries - 1:
                    time.sleep(6 * (attempt + 1))
                else:
                    print(f"[WARN] Failed downloading negative chip {site_id}: {e}")

        if not downloaded or not tif_path.exists():
            return None

        try:
            with rasterio.open(tif_path) as src:
                img = src.read().astype(np.float32)
            if img.shape[0] != len(bands) or img.shape[1] < chip_size or img.shape[2] < chip_size:
                print(f"[WARN] Skipping {site_id}: raster shape {img.shape} smaller than {chip_size}x{chip_size}")
                return None

            r0 = (img.shape[1] - chip_size) // 2
            c0 = (img.shape[2] - chip_size) // 2
            chip_img = img[:, r0:r0 + chip_size, c0:c0 + chip_size]
            chip_img = np.nan_to_num(chip_img, nan=0.0, posinf=1.0, neginf=0.0)
            chip_img = np.clip(chip_img, 0.0, 1.0).astype(np.float32)

            valid_ratio = float((chip_img > 1e-4).any(axis=0).mean())
            if valid_ratio < 0.80:
                print(f"[WARN] Skipping {site_id}: valid pixel ratio {valid_ratio:.2f} < 0.80")
                return None

            b_stats = compute_band_spatial_stats(chip_img, bands, min_std=1e-4)
            if strict_20m_variance and not b_stats["all_bands_spatially_valid"]:
                raise RuntimeError(
                    f"Flat band spatial variance on {site_id}: {b_stats['flat_bands']} "
                    f"(stds={{k: round(v['std'], 6) for k, v in b_stats['bands'].items()}})"
                )

            chip_mask = np.zeros((chip_size, chip_size), dtype=np.uint8)
            img_out = output_dir / f"{chip_id}_img.npy"
            mask_out = output_dir / f"{chip_id}_mask.npy"
            np.save(img_out, chip_img)
            np.save(mask_out, chip_mask)

            entry = {
                "chip_id": chip_id,
                "site_id": site_id,
                "is_positive": False,
                "stratum": stratum,
                "region": region,
                "zone_name": cand["zone_name"],
                "composite_window": composite_window,
                "panel_pixel_fraction": 0.0,
                "img_path": str(img_out).replace("\\", "/"),
                "mask_path": str(mask_out).replace("\\", "/"),
                "split": "test",
            }
            if on_chip_saved is not None:
                with write_lock:
                    on_chip_saved(entry)
            return entry
        finally:
            if tif_path.exists():
                try:
                    tif_path.unlink()
                except Exception:
                    pass

    saved_entries: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for res in pool.map(_process_one, enumerate(candidates)):
            if res is not None:
                saved_entries.append(res)

    return saved_entries


def main():
    parser = argparse.ArgumentParser(description="Export stratified pure-negative desert control chips")
    parser.add_argument("--n-total", type=int, default=90, help="Target number of pure-negative test chips (default: 90)")
    parser.add_argument("--min-clearance-km", type=float, default=5.0, help="Min distance from any PV polygon (default: 5.0 km)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--start-date", type=str, default="2022-01-01")
    parser.add_argument("--end-date", type=str, default="2022-12-31")
    parser.add_argument(
        "--gee-project",
        type=str,
        default=os.environ.get("GEE_PROJECT", ""),
        help="Google Earth Engine project ID (defaults to GEE_PROJECT env var)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent GEE download workers")
    parser.add_argument("--drive-backup-dir", type=str, default="", help="Optional incremental backup directory")
    parser.add_argument("--clean", action="store_true", help="Replace any existing neg_* entries in manifest.json")
    parser.add_argument("--force-refresh", action="store_true", help="Re-download negative chips even if already saved")
    parser.add_argument("--strict-20m-variance", action="store_true", help="Abort if any band has spatial std < 1e-4")
    parser.add_argument("--test-geojson", type=str, default="data/splits/test.geojson",
                        help="Optional curated test GeoJSON included in >=5km exclusion zone")
    parser.add_argument("--dry-run", action="store_true", help="Sample & verify clearance without invoking GEE")
    args = parser.parse_args()

    candidates = sample_negative_locations(
        n_total=args.n_total,
        seed=args.seed,
        min_clearance_km=args.min_clearance_km,
        extra_geojsons=[args.test_geojson],
    )

    from collections import Counter
    by_stratum = Counter((c["region"], c["stratum"]) for c in candidates)
    print(f"Sampled {len(candidates)} pure-negative desert candidates (clearance > {args.min_clearance_km} km):")
    for (reg, strat), cnt in sorted(by_stratum.items()):
        print(f"  [{reg}] {strat:<24s}: {cnt}")

    if args.dry_run:
        print("Dry-run complete. No GEE requests issued.")
        return

    initialize_gee(args.gee_project)
    bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    output_dir = Path("data/processed/chips/test")
    temp_dir = Path("scratch/temp_negatives")

    manifest_path = Path("data/processed/chips/manifest.json")
    existing = []
    if manifest_path.exists():
        with open(manifest_path, "r") as f:
            existing = json.load(f)

    if args.clean:
        existing = [e for e in existing if not str(e.get("site_id", "")).startswith("neg_")]
        if output_dir.exists():
            for npy_p in output_dir.glob("neg_*.npy"):
                try:
                    npy_p.unlink()
                except OSError:
                    pass
    existing_ids = {e.get("chip_id") for e in existing}
    current_manifest = list(existing)

    backup_dir = Path(args.drive_backup_dir) if args.drive_backup_dir else None

    def _save_manifest_entry(entry: dict):
        nonlocal current_manifest
        cid = entry["chip_id"]
        current_manifest = [e for e in current_manifest if e.get("chip_id") != cid] + [entry]
        tmp_p = manifest_path.with_name(f".{manifest_path.name}.tmp")
        with open(tmp_p, "w") as f:
            json.dump(current_manifest, f, indent=2)
        os.replace(tmp_p, manifest_path)
        if backup_dir is not None:
            try:
                for key in ("img_path", "mask_path"):
                    sp = Path(entry[key])
                    dp = backup_dir / sp
                    dp.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sp, dp)
                dm = backup_dir / manifest_path
                dm.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(manifest_path, dm)
            except Exception as exc:
                print(f"[WARN] Negative backup sync failed: {exc}")

    new_entries = export_negative_chips(
        candidates=candidates,
        output_dir=output_dir,
        temp_raster_dir=temp_dir,
        bands=bands,
        start_date=args.start_date,
        end_date=args.end_date,
        existing_ids=existing_ids,
        on_chip_saved=_save_manifest_entry,
        workers=args.workers,
        force_refresh=args.force_refresh,
        strict_20m_variance=args.strict_20m_variance,
    )
    print(f"Exported {len(new_entries)} verified zero-panel test chips.")
    print(f"Updated {manifest_path}: {len(current_manifest)} total entries.")


if __name__ == "__main__":
    main()

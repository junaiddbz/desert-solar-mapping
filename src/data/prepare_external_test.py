"""
src/data/prepare_external_test.py
=================================
Workstream 2 Option A: prepare, verify, export, and cryptographically lock a
geographically disjoint external desert test partition (positives + stratified
>= 10 km disjoint desert controls) separate from the locked 1,629-chip benchmark.

Outputs (by default under ``data/external_test/``):
  - ``manifest.json``      (external_test positive + negative chip metadata)
  - ``external_lock.json`` (SHA-256 lock of manifest, sites GeoJSON, & .npy chips)
  - ``disjointness_audit.json`` (WGS84 geodesic clearance report)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
from pyproj import Geod
from shapely.geometry import Point

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

WGS84_GEOD = Geod(ellps="WGS84")
EXT_BANDS = ["B2", "B3", "B4", "B8A", "B11", "B12"]

# Confounder sampling boxes strictly inside untouched / >= 80 km disjoint desert domains
# matching our 4 pure-negative strata: sand_dunes, gravel_sabkha, bare_rock, urban_anthro.
EXTERNAL_DESERT_CONFOUNDER_ZONES = [
    ("ext_namib_erg", "NAM", "sand_dunes", 15.05, -24.75, 15.75, -23.75, 5),
    ("ext_nouakchott_dunes_mrt", "MRT", "sand_dunes", -15.65, 17.85, -14.80, 18.60, 4),
    ("ext_grand_erg_tun", "TUN", "sand_dunes", 8.80, 31.65, 9.75, 32.45, 4),
    ("ext_negev_paran_gravel", "ISR", "gravel_sabkha", 34.72, 30.15, 35.08, 30.52, 5),
    ("ext_atacama_moq_sabkha", "PER", "gravel_sabkha", -71.30, -17.30, -70.60, -16.70, 5),
    ("ext_chott_jerid_tun", "TUN", "gravel_sabkha", 8.15, 33.72, 8.68, 33.98, 3),
    ("ext_namib_naukluft_rock", "NAM", "bare_rock", 16.05, -25.75, 17.15, -24.80, 4),
    ("ext_zouerate_reg_mrt", "MRT", "bare_rock", -12.80, 22.45, -12.15, 23.00, 3),
    ("ext_negev_ramon_rock", "ISR", "bare_rock", 34.55, 30.48, 34.98, 30.72, 3),
    ("ext_dhofar_limestone_omn", "OMN", "bare_rock", 55.20, 18.60, 56.15, 19.35, 3),
    ("ext_beersheba_ind_isr", "ISR", "urban_anthro", 34.72, 31.02, 35.15, 31.28, 4),
    ("ext_tacna_ilo_anthro_per", "PER", "urban_anthro", -71.36, -17.75, -70.20, -17.55, 4),
    ("ext_sohar_ibri_ind_omn", "OMN", "urban_anthro", 56.30, 23.28, 56.82, 24.42, 4),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _geodesic_km_between_points(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    _, _, dist_m = WGS84_GEOD.inv(lon1, lat1, lon2, lat2)
    return float(dist_m / 1000.0)


def _geom_exterior_points(geom) -> List[Tuple[float, float]]:
    """Extract centroid + exterior vertices from Polygon/MultiPolygon/Point for ellipsoidal distance."""
    pts: List[Tuple[float, float]] = []
    if geom is None or geom.is_empty:
        return pts
    c = geom.centroid
    pts.append((float(c.x), float(c.y)))
    if geom.geom_type == "Point":
        return pts
    if geom.geom_type == "Polygon":
        coords = list(geom.exterior.coords)
        step = max(1, len(coords) // 16)
        pts.extend((float(x), float(y)) for x, y in coords[::step])
    elif hasattr(geom, "geoms"):
        for sub in geom.geoms:
            pts.extend(_geom_exterior_points(sub))
    return pts


def _min_geodesic_km_to_geoms(lon: float, lat: float, geom_pts_list: Sequence[Tuple[float, float]]) -> float:
    if not geom_pts_list:
        return float("inf")
    lons2 = np.asarray([p[0] for p in geom_pts_list], dtype=np.float64)
    lats2 = np.asarray([p[1] for p in geom_pts_list], dtype=np.float64)
    lons1 = np.full_like(lons2, float(lon))
    lats1 = np.full_like(lats2, float(lat))
    _, _, dists_m = WGS84_GEOD.inv(lons1, lats1, lons2, lats2)
    return float(np.min(dists_m) / 1000.0)


def load_benchmark_pv_polygons(repo_root: Path) -> gpd.GeoDataFrame:
    """Load union of all benchmark PV polygons (all_splits + kruitwagen_mena + kruitwagen_source)."""
    frames = []
    for rel in (
        "data/splits/all_splits.geojson",
        "data/raw/kruitwagen_mena.geojson",
        "data/raw/kruitwagen_source.geojson",
        "data/splits/test.geojson",
    ):
        p = repo_root / rel
        if not p.is_file():
            continue
        g = gpd.read_file(p)
        if g.empty:
            continue
        if g.crs is None:
            g = g.set_crs("EPSG:4326")
        elif str(g.crs).upper() != "EPSG:4326":
            g = g.to_crs("EPSG:4326")
        cols = [c for c in ("unique_id", "country", "iso-3166-1", "split", "geometry") if c in g.columns]
        frames.append(g[cols].copy())
    if not frames:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
    import pandas as pd

    out = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    return out


def audit_external_disjointness(
    sites_geojson: Path,
    repo_root: Path,
    min_disjoint_km: float = 10.0,
) -> dict:
    """Verify every external site has >= min_disjoint_km WGS84 clearance from all benchmark sites."""
    if not sites_geojson.is_file():
        raise FileNotFoundError(f"External sites GeoJSON not found: {sites_geojson}")

    ext_gdf = gpd.read_file(sites_geojson)
    if ext_gdf.crs is None:
        ext_gdf = ext_gdf.set_crs("EPSG:4326")
    elif str(ext_gdf.crs).upper() != "EPSG:4326":
        ext_gdf = ext_gdf.to_crs("EPSG:4326")

    bm_gdf = load_benchmark_pv_polygons(repo_root)
    bm_pts: List[Tuple[float, float]] = []
    for g in bm_gdf.geometry:
        bm_pts.extend(_geom_exterior_points(g))

    bm_countries = set()
    for col in ("country", "iso-3166-1"):
        if col in bm_gdf.columns:
            bm_countries.update(str(v) for v in bm_gdf[col].dropna().unique())

    records = []
    violations = []
    for _, row in ext_gdf.iterrows():
        uid = str(row.get("unique_id", row.get("cluster_id", "unknown")))
        reg = str(row.get("region", row.get("country", "unknown")))
        c = row.geometry.centroid
        # Conservative check: test centroid & vertices of external site against benchmark vertices/centroids
        ext_pts = _geom_exterior_points(row.geometry)
        min_km = min(_min_geodesic_km_to_geoms(px, py, bm_pts) for px, py in ext_pts) if ext_pts else float("inf")
        rec = {
            "unique_id": uid,
            "region": reg,
            "country_name": str(row.get("country_name", reg)),
            "capacity_mw": float(row["capacity_mw"]) if "capacity_mw" in row and row["capacity_mw"] is not None else None,
            "constructed_before": str(row.get("constructed_before", "")),
            "centroid_lat": float(c.y),
            "centroid_lon": float(c.x),
            "min_wgs84_km_to_benchmark": round(float(min_km), 3),
            "passes_disjointness": bool(min_km >= float(min_disjoint_km)),
        }
        records.append(rec)
        if min_km < float(min_disjoint_km):
            violations.append(rec)

    ext_countries = sorted({r["region"] for r in records})
    return {
        "status": "PASS" if not violations else "FAIL",
        "min_disjoint_km_threshold": float(min_disjoint_km),
        "n_external_sites": len(records),
        "external_countries": ext_countries,
        "min_clearance_km_observed": min((r["min_wgs84_km_to_benchmark"] for r in records), default=None),
        "n_violations": len(violations),
        "violations": violations,
        "sites": records,
    }


def sample_external_negative_locations(
    sites_geojson: Path,
    repo_root: Path,
    tzsam_points_json: Optional[Path] = None,
    min_clearance_km: float = 10.0,
    min_spacing_km: float = 5.0,
    max_neg_total: int = 36,
    seed: int = 2025,
) -> List[dict]:
    """Deterministically sample >= 10 km PV-clear desert negatives across external countries."""
    rng = np.random.default_rng(int(seed))
    excl_pts: List[Tuple[float, float]] = []

    bm_gdf = load_benchmark_pv_polygons(repo_root)
    for g in bm_gdf.geometry:
        excl_pts.extend(_geom_exterior_points(g))

    if sites_geojson.is_file():
        ext_gdf = gpd.read_file(sites_geojson)
        for g in ext_gdf.geometry:
            excl_pts.extend(_geom_exterior_points(g))

    if tzsam_points_json is not None and tzsam_points_json.is_file():
        pts_raw = json.loads(tzsam_points_json.read_text(encoding="utf-8"))
        for r in pts_raw:
            excl_pts.append((float(r["lon"]), float(r["lat"])))

    candidates: List[dict] = []
    chosen_pts: List[Tuple[float, float]] = []
    total_raw_quota = sum(z[7] for z in EXTERNAL_DESERT_CONFOUNDER_ZONES)
    scale = min(1.0, float(max_neg_total) / max(1, total_raw_quota))

    neg_idx = 0
    for zone_name, region, stratum, lon_min, lat_min, lon_max, lat_max, raw_quota in EXTERNAL_DESERT_CONFOUNDER_ZONES:
        target_n = max(1, int(round(raw_quota * scale)))
        found_zone = 0
        for _ in range(target_n * 60):
            if found_zone >= target_n or len(candidates) >= max_neg_total:
                break
            lon = float(rng.uniform(lon_min, lon_max))
            lat = float(rng.uniform(lat_min, lat_max))
            if _min_geodesic_km_to_geoms(lon, lat, excl_pts) < float(min_clearance_km):
                continue
            if chosen_pts and _min_geodesic_km_to_geoms(lon, lat, chosen_pts) < float(min_spacing_km):
                continue
            chosen_pts.append((lon, lat))
            candidates.append({
                "neg_id": f"ext_neg_{neg_idx:04d}_{zone_name}",
                "zone": zone_name,
                "region": region,
                "stratum": stratum,
                "lon": lon,
                "lat": lat,
            })
            neg_idx += 1
            found_zone += 1

    return candidates


def _export_single_negative_chip(
    cand: dict,
    output_dir: Path,
    temp_dir: Path,
    start_date: str,
    end_date: str,
    strict_20m_variance: bool = True,
    chip_size: int = 256,
) -> Optional[dict]:
    """Download a 2022 S2 256x256 pure-negative desert chip for Option A."""
    import ee
    import rasterio
    from src.data.download_chips_full import _download_with_timeout
    from src.data.gee_pipeline import build_s2_composite
    from src.data.normalization import compute_band_spatial_stats

    lon, lat = cand["lon"], cand["lat"]
    # Conservative degree half-width (~2.9 km at equator, slightly taller away from equator)
    half_lon = 0.016 / max(0.35, float(np.cos(np.radians(lat))))
    half_lat = 0.016
    bbox = [lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat]
    ee_geom = ee.Geometry.BBox(*bbox)

    tif_path = temp_dir / f"{cand['neg_id']}.tif"
    for attempt in range(3):
        try:
            comp = build_s2_composite(ee_geom, start_date, end_date, EXT_BANDS, max_cloud_pct=30.0 if attempt == 0 else 80.0, max_scenes=25)
            url = comp.getDownloadURL({"scale": 10, "crs": "EPSG:4326", "region": ee_geom, "format": "GEO_TIFF"})
            _download_with_timeout(url, tif_path, timeout_s=120)
            break
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"GEE export failed for {cand['neg_id']}: {e}") from e
            time.sleep(5 * (attempt + 1))

    with rasterio.open(tif_path) as src:
        arr = src.read().astype(np.float32)  # (6, H, W)
    try:
        tif_path.unlink(missing_ok=True)
    except Exception:
        pass

    if arr.shape[0] != len(EXT_BANDS) or arr.shape[1] < chip_size or arr.shape[2] < chip_size:
        raise RuntimeError(f"Unexpected shape {arr.shape} for {cand['neg_id']}")

    b_stats = compute_band_spatial_stats(arr, EXT_BANDS, min_std=1e-4)
    if strict_20m_variance and not b_stats["all_bands_spatially_valid"]:
        raise RuntimeError(f"Flat band spatial variance in {cand['neg_id']}: {b_stats['flat_bands']}")

    cy, cx = arr.shape[1] // 2, arr.shape[2] // 2
    y0, x0 = cy - chip_size // 2, cx - chip_size // 2
    chip_img = arr[:, y0 : y0 + chip_size, x0 : x0 + chip_size].astype(np.float32)
    if not np.all(np.isfinite(chip_img)):
        raise RuntimeError(f"Non-finite pixel values in {cand['neg_id']}")
    chip_mask = np.zeros((chip_size, chip_size), dtype=np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    img_out = output_dir / f"{cand['neg_id']}_img.npy"
    mask_out = output_dir / f"{cand['neg_id']}_mask.npy"
    np.save(img_out, chip_img)
    np.save(mask_out, chip_mask)

    return {
        "chip_id": cand["neg_id"],
        "site_id": cand["neg_id"],
        "is_positive": False,
        "stratum": cand["stratum"],
        "panel_pixel_fraction": 0.0,
        "img_path": str(img_out).replace("\\", "/"),
        "mask_path": str(mask_out).replace("\\", "/"),
        "region": cand["region"],
        "composite_window": f"{start_date}..{end_date}",
        "split": "external_test",
    }


def write_external_lock(
    manifest_path: Path,
    lock_path: Path,
    sites_geojson: Path,
    repo_root: Path,
    min_disjoint_km: float = 10.0,
) -> dict:
    """Create SHA-256 cryptographic lock for the finalized external test partition."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot lock missing external manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chip_hashes: Dict[str, dict] = {}
    for entry in manifest:
        img_p = repo_root / entry["img_path"]
        msk_p = repo_root / entry["mask_path"]
        if not img_p.is_file() or not msk_p.is_file():
            raise FileNotFoundError(f"Missing external chip asset for {entry['chip_id']}: {img_p} / {msk_p}")
        chip_hashes[entry["chip_id"]] = {
            "img_path": entry["img_path"],
            "img_sha256": _sha256_file(img_p),
            "mask_path": entry["mask_path"],
            "mask_sha256": _sha256_file(msk_p),
        }

    lock_payload = {
        "protocol": "workstream2_option_a_external_desert_lock_v1",
        "min_disjoint_km": float(min_disjoint_km),
        "sites_geojson_path": str(sites_geojson.relative_to(repo_root)).replace("\\", "/")
        if sites_geojson.is_relative_to(repo_root)
        else str(sites_geojson),
        "sites_geojson_sha256": _sha256_file(sites_geojson) if sites_geojson.is_file() else None,
        "manifest_path": str(manifest_path.relative_to(repo_root)).replace("\\", "/")
        if manifest_path.is_relative_to(repo_root)
        else str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "total_chips": len(manifest),
        "positive_chips": sum(1 for c in manifest if c.get("is_positive", True)),
        "negative_chips": sum(1 for c in manifest if not c.get("is_positive", True)),
        "chip_hashes": chip_hashes,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = lock_path.with_name(f".{lock_path.name}.tmp")
    tmp_p.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, lock_path)
    print(f"Wrote SHA-256 external lock -> {lock_path} ({len(manifest)} chips locked)")
    return lock_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and lock the 6-country external desert evaluation partition")
    parser.add_argument("--repo-root", type=str, default=".", help="Repository root directory")
    parser.add_argument("--sites-geojson", type=str, default="data/external_test/external_desert_sites.geojson", help="Verified external PV GeoJSON")
    parser.add_argument("--neighbors-geojson", type=str, default="data/external_test/tzsam_region_neighbors.geojson", help="Optional neighbor TZ-SAM PV polygons inside scene boxes")
    parser.add_argument("--tzsam-points", type=str, default="data/external_test/tzsam_exclusion_points.json", help="Known TZ-SAM solar centroids to avoid in negatives")
    parser.add_argument("--output-dir", type=str, default="data/external_test/chips", help="External chips output base directory")
    parser.add_argument("--manifest", type=str, default="data/external_test/manifest.json", help="External manifest JSON path")
    parser.add_argument("--lock", type=str, default="data/external_test/external_lock.json", help="External SHA-256 lock JSON path")
    parser.add_argument("--audit-out", type=str, default="data/external_test/disjointness_audit.json", help="Disjointness report path")
    parser.add_argument("--min-disjoint-km", type=float, default=10.0, help="Minimum WGS84 geodesic separation (km)")
    parser.add_argument("--max-neg", type=int, default=36, help="Maximum stratified pure-negative external chips")
    parser.add_argument("--seed", type=int, default=2025, help="Deterministic negative sampling seed")
    parser.add_argument("--start-date", type=str, default="2022-01-01", help="Composite start date")
    parser.add_argument("--end-date", type=str, default="2022-12-31", help="Composite end date")
    parser.add_argument("--gee-project", type=str, default=os.environ.get("GEE_PROJECT", ""), help="Google Earth Engine project ID")
    parser.add_argument("--workers", type=int, default=4, help="Parallel GEE download workers")
    parser.add_argument("--strict-20m-variance", action="store_true", help="Fail fast if any resampled 20 m band is flat")
    parser.add_argument("--verify-only", action="store_true", help="Verify GeoJSON disjointness and negative clearance offline without GEE")
    parser.add_argument("--lock-only", action="store_true", help="Only write/refresh external_lock.json from existing chips")
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    os.chdir(root)
    sites_p = root / args.sites_geojson if not Path(args.sites_geojson).is_absolute() else Path(args.sites_geojson)
    neigh_p = root / args.neighbors_geojson if not Path(args.neighbors_geojson).is_absolute() else Path(args.neighbors_geojson)
    tz_p = root / args.tzsam_points if not Path(args.tzsam_points).is_absolute() else Path(args.tzsam_points)
    out_base = root / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    man_p = root / args.manifest if not Path(args.manifest).is_absolute() else Path(args.manifest)
    lck_p = root / args.lock if not Path(args.lock).is_absolute() else Path(args.lock)
    audit_p = root / args.audit_out if not Path(args.audit_out).is_absolute() else Path(args.audit_out)

    audit = audit_external_disjointness(sites_p, root, min_disjoint_km=args.min_disjoint_km)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[Disjointness Audit] status={audit['status']} | sites={audit['n_external_sites']} | "
        f"countries={audit['external_countries']} | min_km={audit['min_clearance_km_observed']}"
    )
    if audit["status"] != "PASS":
        raise RuntimeError(f"External sites failed >= {args.min_disjoint_km} km disjointness check: {audit['violations']}")

    neg_cands = sample_external_negative_locations(
        sites_p,
        root,
        tzsam_points_json=tz_p,
        min_clearance_km=args.min_disjoint_km,
        max_neg_total=args.max_neg,
        seed=args.seed,
    )
    print(f"[External Negatives] Sampled {len(neg_cands)} >= {args.min_disjoint_km:.1f} km PV-clear desert control locations.")

    if args.verify_only:
        return
    if args.lock_only:
        write_external_lock(man_p, lck_p, sites_p, root, min_disjoint_km=args.min_disjoint_km)
        return

    from src.data.download_chips_full import _atomic_write_json, process_site
    from src.data.gee_pipeline import initialize_gee

    initialize_gee(args.gee_project)

    ext_gdf = gpd.read_file(sites_p)
    if ext_gdf.crs is None:
        ext_gdf = ext_gdf.set_crs("EPSG:4326")
    elif str(ext_gdf.crs).upper() != "EPSG:4326":
        ext_gdf = ext_gdf.to_crs("EPSG:4326")

    bm_gdf = load_benchmark_pv_polygons(root)
    import pandas as pd

    pv_layers = [bm_gdf[["geometry"]], ext_gdf[["geometry"]]]
    if neigh_p.is_file():
        ng = gpd.read_file(neigh_p)
        if not ng.empty:
            if ng.crs is None:
                ng = ng.set_crs("EPSG:4326")
            elif str(ng.crs).upper() != "EPSG:4326":
                ng = ng.to_crs("EPSG:4326")
            pv_layers.append(ng[["geometry"]])
    all_pv = gpd.GeoDataFrame(
        pd.concat(pv_layers, ignore_index=True),
        geometry="geometry",
        crs="EPSG:4326",
    )

    existing_manifest = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else []
    done_site_ids = {str(c.get("site_id")) for c in existing_manifest if (root / c["img_path"]).is_file()}
    manifest_records: List[dict] = [
        c for c in existing_manifest if (root / c["img_path"]).is_file() and (root / c["mask_path"]).is_file()
    ]
    tmp_dir = root / "scratch/ext_temp_rasters"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chip_split_dir = out_base / "external_test"
    chip_split_dir.mkdir(parents=True, exist_ok=True)

    rows_todo = [row for _, row in ext_gdf.iterrows() if f"external_test_{row['unique_id']}" not in done_site_ids]
    print(f"Exporting positive external sites: {len(rows_todo)} todo ({len(ext_gdf) - len(rows_todo)} cached)")

    def _run_pos(row):
        chips = process_site(
            row,
            split_name="external_test",
            output_chip_dir=out_base,
            temp_raster_dir=tmp_dir,
            bands=EXT_BANDS,
            all_pv_gdf=all_pv,
            start_date=args.start_date,
            end_date=args.end_date,
            box_deg=0.075,
            negative_fraction=0.0,
            strict_20m_variance=args.strict_20m_variance,
        )
        out_c = []
        reg_val = str(row.get("region") or row.get("country") or row.get("country_name") or "unknown")
        for c in chips:
            if not c.get("is_positive", True):
                for pkey in ("img_path", "mask_path"):
                    try:
                        Path(c[pkey]).unlink(missing_ok=True)
                    except OSError:
                        pass
                continue
            c["split"] = "external_test"
            c["region"] = reg_val
            img_rel = Path(c["img_path"]).resolve().relative_to(root)
            msk_rel = Path(c["mask_path"]).resolve().relative_to(root)
            c["img_path"] = str(img_rel).replace("\\", "/")
            c["mask_path"] = str(msk_rel).replace("\\", "/")
            out_c.append(c)
        return out_c

    if rows_todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = [pool.submit(_run_pos, row) for row in rows_todo]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    manifest_records.extend(fut.result())
                    _atomic_write_json(man_p, manifest_records)
                except Exception as exc:
                    print(f"  WARN positive external site skipped: {exc}")

    negs_todo = [cand for cand in neg_cands if cand["neg_id"] not in done_site_ids]
    print(f"Exporting external negative controls: {len(negs_todo)} todo ({len(neg_cands) - len(negs_todo)} cached)")

    def _run_neg(cand):
        rec = _export_single_negative_chip(
            cand,
            output_dir=chip_split_dir,
            temp_dir=tmp_dir,
            start_date=args.start_date,
            end_date=args.end_date,
            strict_20m_variance=args.strict_20m_variance,
        )
        if rec is not None:
            rec["img_path"] = str(Path(rec["img_path"]).resolve().relative_to(root)).replace("\\", "/")
            rec["mask_path"] = str(Path(rec["mask_path"]).resolve().relative_to(root)).replace("\\", "/")
        return rec

    if negs_todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = [pool.submit(_run_neg, cand) for cand in negs_todo]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    rec = fut.result()
                    if rec is not None:
                        manifest_records.append(rec)
                        _atomic_write_json(man_p, manifest_records)
                except Exception as exc:
                    print(f"  WARN negative external chip skipped: {exc}")

    manifest_records.sort(key=lambda c: (0 if c.get("is_positive", True) else 1, str(c.get("chip_id"))))
    n_pos_exported = sum(1 for c in manifest_records if c.get("is_positive", True))
    if not manifest_records or n_pos_exported == 0:
        raise RuntimeError("Aborting external lock: zero positive chips were exported.")
    _atomic_write_json(man_p, manifest_records)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    write_external_lock(man_p, lck_p, sites_p, root, min_disjoint_km=args.min_disjoint_km)


if __name__ == "__main__":
    main()

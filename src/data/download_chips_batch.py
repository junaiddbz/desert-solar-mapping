"""
src/data/download_chips_batch.py
================================
Batch downloads Sentinel-2 cloud-masked composite GeoTIFFs for sites across
splits (test, val, train, source) using GEE, rasterizes polygons to masks,
tiles them into 256x256 positive and hard-negative chips (.npy), and creates
a unified manifest.
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pathlib import Path
import json
import urllib.request
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import ee
from tqdm import tqdm

from src.data.gee_pipeline import initialize_gee, build_s2_composite
from src.data.chips import tile_site_geotiff, compute_normalization_stats_from_chips
from src.data.normalization import save_stats, verify_stats


def process_site(
    site_row,
    split_name: str,
    output_chip_dir: Path,
    temp_raster_dir: Path,
    bands: list,
    start_date: str = "2022-01-01",
    end_date: str = "2022-12-31",
) -> list:
    site_id = str(site_row["unique_id"])
    geom = site_row["geometry"]

    # Bounding box around geometry: ensure at least ~4000m x 4000m to capture background
    minx, miny, maxx, maxy = geom.bounds
    center_x, center_y = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    dx = max((maxx - minx) * 1.5, 0.04) / 2.0
    dy = max((maxy - miny) * 1.5, 0.04) / 2.0
    bbox = [center_x - dx, center_y - dy, center_x + dx, center_y + dy]

    ee_geom = ee.Geometry.BBox(*bbox)
    comp = build_s2_composite(ee_geom, start_date, end_date, bands)

    img_path = temp_raster_dir / f"site_{site_id}_img.tif"
    mask_path = temp_raster_dir / f"site_{site_id}_mask.tif"

    url = comp.getDownloadURL({
        "scale": 10,
        "crs": "EPSG:4326",
        "region": ee_geom,
        "format": "GEO_TIFF",
    })
    urllib.request.urlretrieve(url, img_path)

    with rasterio.open(img_path) as src:
        meta = src.meta.copy()
        transform = src.transform
        out_shape = (src.height, src.width)
        mask = rasterize(
            [(geom, 1)],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype=np.uint8,
        )
        meta.update({"count": 1, "dtype": "uint8", "nodata": 0})
        with rasterio.open(mask_path, "w", **meta) as dst:
            dst.write(mask, 1)

    # Tile site GeoTIFF into 256x256 chips
    # Use min_panel_pixel_fraction=0.001 (approx 65 pixels) so utility sections are kept
    chips = tile_site_geotiff(
        img_path,
        mask_path,
        output_dir=output_chip_dir / split_name,
        min_panel_pixel_fraction=0.001,
        hard_negative_radius_km=10.0,
        site_id=f"{split_name}_{site_id}",
    )

    # Clean up temp rasters to save disk space
    try:
        os.remove(img_path)
        os.remove(mask_path)
    except Exception:
        pass

    return chips


def main():
    parser = argparse.ArgumentParser(description="Batch download Sentinel-2 chips via GEE")
    parser.add_argument(
        "--gee-project",
        type=str,
        default=os.environ.get("GEE_PROJECT", ""),
        help="Google Earth Engine project ID (defaults to GEE_PROJECT env var)",
    )
    args = parser.parse_args()
    initialize_gee(args.gee_project)
    bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]

    chips_base_dir = Path("data/processed/chips")
    temp_raster_dir = Path("scratch/temp_rasters")
    chips_base_dir.mkdir(parents=True, exist_ok=True)
    temp_raster_dir.mkdir(parents=True, exist_ok=True)

    # Select representative sites per split
    splits_plan = {
        "test": ("data/splits/test.geojson", 10),
        "val": ("data/splits/val.geojson", 10),
        "train": ("data/splits/train.geojson", 20),
        "source": ("data/splits/source.geojson", 10),
    }

    all_manifest = []
    train_chip_paths = []
    failures = []

    for split_name, (geojson_path, max_sites) in splits_plan.items():
        gdf = gpd.read_file(geojson_path)
        # Sort by area descending so we prioritize the largest, most significant utility farms
        gdf = gdf.sort_values(by="area", ascending=False).head(max_sites)
        print(f"\nProcessing {len(gdf)} sites for split: {split_name}...")

        split_chips = []
        for _, row in tqdm(gdf.iterrows(), total=len(gdf), desc=split_name):
            try:
                chips = process_site(
                    row,
                    split_name=split_name,
                    output_chip_dir=chips_base_dir,
                    temp_raster_dir=temp_raster_dir,
                    bands=bands,
                )
                for c in chips:
                    c["split"] = split_name
                    split_chips.append(c)
                    if split_name == "train":
                        train_chip_paths.append(c["img_path"])
            except Exception as e:
                err_msg = str(e)
                print(f"Error processing site {row.get('unique_id')}: {err_msg}")
                failures.append({
                    "site_id": str(row.get("unique_id", row.get("site_id", "unknown"))),
                    "split": split_name,
                    "country": str(row.get("country", "unknown")),
                    "error": err_msg,
                })

        print(f"Generated {len(split_chips)} chips for {split_name} split.")
        all_manifest.extend(split_chips)

    # Save manifest and failure audit log
    manifest_path = chips_base_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(all_manifest, f, indent=2)
    print(f"\nSaved full chip manifest to {manifest_path} ({len(all_manifest)} chips total)")

    failure_log_path = chips_base_dir.parent / "acquisition_failures.json"
    with open(failure_log_path, "w") as f:
        json.dump(failures, f, indent=2)
    print(f"Saved acquisition audit log to {failure_log_path} ({len(failures)} failures recorded)")

    # Compute normalization statistics strictly on TRAIN split chips
    print(f"\nComputing Welford normalization statistics on {len(train_chip_paths)} TRAIN chips...")
    if len(train_chip_paths) > 0:
        norm_stats = compute_normalization_stats_from_chips(train_chip_paths, band_names=bands)
        stats_path = "data/splits/norm_stats.json"
        save_stats(norm_stats, stats_path)
        print(f"Saved normalization stats to {stats_path}")
        print("\nVerifying normalization statistics:")
        verify_stats(stats_path)
    else:
        print("Warning: No train chips generated!")


if __name__ == "__main__":
    main()

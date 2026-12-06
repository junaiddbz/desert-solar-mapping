"""
src/data/splits.py
==================
Spatial train/val/test splitting for the desert solar farm mapping project.

Supports two split modes:
  - ``method="country"``: assigns each site to a split based on its country.
  - ``method="buffer"``:  assigns by MENA/non-MENA region, dropping tiles
    whose centroids fall within ``buffer_km`` of the split boundary.

Additional utilities:
  - ``check_leakage``: spatial leakage check between train and test tiles.
  - ``build_nested_subsets``: reproducible nested site-id subsets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from typing import List, Dict, Optional

# ---------------------------------------------------------------------------
# Country → split mapping
# ---------------------------------------------------------------------------
_COUNTRY_SPLIT: Dict[str, str] = {
    # test (Egypt + Algeria multi-region desert evaluation)
    "Egypt": "test",
    "EG": "test",
    "Algeria": "test",
    "DZ": "test",
    # val
    "Morocco": "val",
    "MA": "val",
    # train (MENA)
    "UAE": "train",
    "United Arab Emirates": "train",
    "AE": "train",
    "Saudi Arabia": "train",
    "SA": "train",
    "Jordan": "train",
    "JO": "train",
    "Oman": "train",
    "OM": "train",
    "Tunisia": "train",
    "TN": "train",
    "Kuwait": "train",
    "KW": "train",
    "Qatar": "train",
    "QA": "train",
    "Bahrain": "train",
    "BH": "train",
}

# Countries considered MENA (used for buffer mode)
_MENA_COUNTRIES = {
    "Egypt", "Morocco", "UAE", "United Arab Emirates",
    "Saudi Arabia", "Jordan", "Oman", "Tunisia",
    "Libya", "Algeria", "Kuwait", "Qatar", "Bahrain",
    "Iraq", "Syria", "Lebanon", "Palestine", "Yemen",
    "Sudan", "Mauritania",
    "EG", "MA", "AE", "SA", "JO", "OM", "TN", "LY", "DZ",
    "KW", "QA", "BH", "IQ", "SY", "LB", "PS", "YE", "SD", "MR",
}


def split_by_country(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Assign each row a ``split`` label based on its ``country`` column.

    Parameters
    ----------
    gdf:
        GeoDataFrame with at minimum ``country`` and ``site_id`` columns.

    Returns
    -------
    gpd.GeoDataFrame
        Input GeoDataFrame with a new ``split`` column:
        ``"test"`` / ``"val"`` / ``"train"`` / ``"source"``.
    """
    gdf = gdf.copy()
    gdf["split"] = gdf["country"].map(_COUNTRY_SPLIT).fillna("source")
    return gdf


def split_by_buffer(
    gdf: gpd.GeoDataFrame,
    buffer_km: float = 5.0,
    country_boundaries: Optional[gpd.GeoDataFrame] = None,
    boundary_crs: str = "EPSG:4326",
    metric_crs: str = "EPSG:3857",
) -> gpd.GeoDataFrame:
    """Assign split labels by MENA/non-MENA region; drop boundary tiles.

    Within MENA the country→split mapping from :func:`split_by_country` is
    applied. Non-MENA rows get ``split="source"``. Any tile whose centroid
    is within ``buffer_km`` kilometres of the domain boundary is *dropped*
    (``split`` set to ``"dropped"``) to prevent geographic cross-domain leakage.

    If ``country_boundaries`` (sovereign country polygons) is provided, the MENA
    polygon boundary is dissolved and buffered by ``buffer_km``. If not provided,
    inter-domain boundary proximity is computed directly by testing whether any
    MENA site falls within ``buffer_km`` of a non-MENA site (or vice versa).

    Parameters
    ----------
    gdf:
        GeoDataFrame in ``boundary_crs`` with ``country``, ``site_id``, and a
        geometry column.
    buffer_km:
        Exclusion zone around the MENA boundary in kilometres.
    country_boundaries:
        Optional GeoDataFrame of national boundaries with 'country', 'name',
        or 'ISO_A2' columns.
    boundary_crs:
        CRS of the input GeoDataFrame.
    metric_crs:
        A metric CRS used for distance calculations.

    Returns
    -------
    gpd.GeoDataFrame
        Input GeoDataFrame with ``split`` column; dropped tiles have
        ``split="dropped"``.
    """
    gdf = gdf.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs(boundary_crs)

    # Compute centroids in metric CRS for distance operations
    gdf_m = gdf.to_crs(metric_crs)
    centroids = gdf_m.geometry.centroid

    is_mena = gdf["country"].isin(_MENA_COUNTRIES)

    # Buffer zone in meters
    buffer_m = buffer_km * 1_000.0

    # Assign split label first based on country mapping
    gdf["split"] = gdf["country"].map(_COUNTRY_SPLIT).fillna("source")

    if buffer_m > 0:
        if country_boundaries is not None and not country_boundaries.empty:
            # Use actual country boundaries polygon if available
            cb = country_boundaries.to_crs(metric_crs)
            name_col = next((c for c in ["country", "ISO_A2", "iso_a2", "NAME", "name"] if c in cb.columns), None)
            if name_col:
                mena_polys = cb[cb[name_col].isin(_MENA_COUNTRIES)]
                if not mena_polys.empty:
                    mena_region = mena_polys.unary_union
                    mena_boundary_buf = mena_region.boundary.buffer(buffer_m)
                    centroid_gs = gpd.GeoSeries(centroids, crs=metric_crs)
                    in_buffer = centroid_gs.within(mena_boundary_buf)
                    gdf.loc[in_buffer, "split"] = "dropped"
                    return gdf

        # Fallback when external country boundaries are not provided:
        # Check inter-domain boundary proximity between MENA and non-MENA site clusters
        mena_centroids = gpd.GeoSeries(centroids[is_mena], crs=metric_crs)
        non_mena_centroids = gpd.GeoSeries(centroids[~is_mena], crs=metric_crs)

        if len(mena_centroids) > 0 and len(non_mena_centroids) > 0:
            mena_buf = mena_centroids.buffer(buffer_m).unary_union
            non_mena_buf = non_mena_centroids.buffer(buffer_m).unary_union

            centroid_gs = gpd.GeoSeries(centroids, crs=metric_crs)
            # A site is within the exclusion zone if it is a MENA site close to non-MENA,
            # or a non-MENA site close to MENA
            near_opposite_domain = (is_mena & centroid_gs.within(non_mena_buf)) | (
                (~is_mena) & centroid_gs.within(mena_buf)
            )
            gdf.loc[near_opposite_domain, "split"] = "dropped"

    return gdf


def assign_splits(
    gdf: gpd.GeoDataFrame,
    method: str = "country",
    buffer_km: float = 5.0,
    country_boundaries: Optional[gpd.GeoDataFrame] = None,
) -> gpd.GeoDataFrame:
    """Assign train/val/test/source splits to a GeoDataFrame of sites.

    Parameters
    ----------
    gdf:
        GeoDataFrame with ``country`` and ``site_id`` columns.
    method:
        ``"country"`` — split purely by country name (default).
        ``"buffer"``  — split by MENA region, excluding boundary tiles.
    buffer_km:
        Exclusion buffer in km; only used when ``method="buffer"``.
    country_boundaries:
        Optional GeoDataFrame of national boundaries; used when ``method="buffer"``.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame with a ``split`` column.

    Raises
    ------
    ValueError
        If ``method`` is not one of ``"country"`` or ``"buffer"``.
    """
    if method == "country":
        return split_by_country(gdf)
    elif method == "buffer":
        return split_by_buffer(gdf, buffer_km=buffer_km, country_boundaries=country_boundaries)
    else:
        raise ValueError(f"Unknown split method: {method!r}. Choose 'country' or 'buffer'.")


# ---------------------------------------------------------------------------
# Leakage check
# ---------------------------------------------------------------------------

def check_leakage(
    train_tiles_gdf: gpd.GeoDataFrame,
    test_tiles_gdf: gpd.GeoDataFrame,
    buffer_km: float = 0.0,
    use_polygons: bool = True,
) -> bool:
    """Return ``True`` if spatial leakage is detected between train and test.

    Leakage is defined as: any test tile geometry (or centroid) intersects the
    buffered training geometries (within ``buffer_km`` kilometres).

    Uses actual polygon footprints when available; falls back to point centroids.

    Parameters
    ----------
    train_tiles_gdf:
        GeoDataFrame of training tiles (any CRS with geometry).
    test_tiles_gdf:
        GeoDataFrame of test tiles.
    buffer_km:
        Distance threshold in kilometres. When 0, checks for direct intersection.
    use_polygons:
        If True and geometries are polygons, tests true polygon intersection.

    Returns
    -------
    bool
        ``True`` if at least one leaking test tile is found.
    """
    if train_tiles_gdf.empty or test_tiles_gdf.empty:
        return False

    metric_crs = "EPSG:3857"

    train_m = train_tiles_gdf.copy().to_crs(metric_crs)
    test_m = test_tiles_gdf.copy().to_crs(metric_crs)

    buffer_m = buffer_km * 1_000.0

    # Determine whether to use full polygon geometries or centroids
    is_poly = any(train_m.geometry.geom_type.isin(["Polygon", "MultiPolygon"]))
    if use_polygons and is_poly:
        train_geoms = train_m.geometry
        test_geoms = test_m.geometry
    else:
        train_geoms = train_m.geometry.centroid
        test_geoms = test_m.geometry.centroid

    if buffer_m > 0:
        train_union = train_geoms.buffer(buffer_m).unary_union
        leaking = test_geoms.intersects(train_union)
    else:
        train_union = train_geoms.unary_union
        leaking = test_geoms.intersects(train_union)

    return bool(leaking.any())


def audit_splits_leakage(
    splits_dict: Dict[str, gpd.GeoDataFrame],
    buffer_km: float = 5.0,
) -> Dict[str, bool]:
    """Audit pairwise spatial leakage across all splits.

    Returns a dict mapping 'splitA_vs_splitB' -> bool (True if leaking).
    """
    splits = list(splits_dict.keys())
    report: Dict[str, bool] = {}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            key = f"{s1}_vs_{s2}"
            is_leaking = check_leakage(splits_dict[s1], splits_dict[s2], buffer_km=buffer_km)
            report[key] = is_leaking
    return report


# ---------------------------------------------------------------------------
# Nested subsets
# ---------------------------------------------------------------------------

def build_nested_subsets(
    all_site_ids: List[str],
    counts: List[int],
    seed: int,
) -> Dict[int, List[str]]:
    """Build reproducible nested subsets of site IDs.

    For every ``count`` in ``counts`` the returned subset is a *strict
    superset* of all subsets for smaller counts — i.e. the sets are nested.

    Implementation: shuffle ``all_site_ids`` with ``seed``, then slice the
    first ``count`` elements for each count.  Sorting the result makes the
    subsets deterministic regardless of input list order.

    Parameters
    ----------
    all_site_ids:
        Full list of site IDs to draw from.
    counts:
        Desired subset sizes, e.g. ``[5, 10, 20, 50]``.  Every count must be
        ≤ ``len(all_site_ids)``.
    seed:
        Integer seed for ``numpy.random.default_rng``.

    Returns
    -------
    dict
        ``{count: sorted_list_of_site_ids}`` with one entry per value in
        ``counts``.

    Raises
    ------
    ValueError
        If any requested count exceeds the number of available site IDs.
    """
    canonical_ids = sorted(all_site_ids)
    n = len(canonical_ids)
    for c in counts:
        if c < 0 or c > n:
            raise ValueError(
                f"Requested count {c} is out of range for {n} available site IDs."
            )

    rng = np.random.default_rng(seed)
    ids_array = np.array(canonical_ids)
    shuffled = ids_array[rng.permutation(n)]

    result: Dict[int, List[str]] = {}
    for c in sorted(counts):
        result[c] = sorted(shuffled[:c].tolist())

    return result


def regenerate_split_geojsons(
    input_geojson: str = "data/splits/all_splits.geojson",
    output_dir: str = "data/splits",
    method: str = "country",
    buffer_km: float = 5.0,
) -> Dict[str, int]:
    """Re-assign splits on a master site GeoJSON and write per-split GeoJSON files."""
    from pathlib import Path

    gdf = gpd.read_file(input_geojson)
    if "country" not in gdf.columns and "iso-3166-1" in gdf.columns:
        gdf["country"] = gdf["iso-3166-1"]
    if "site_id" not in gdf.columns and "unique_id" in gdf.columns:
        gdf["site_id"] = gdf["unique_id"].astype(str)

    assigned = assign_splits(gdf, method=method, buffer_km=buffer_km)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    assigned.to_file(out / "all_splits.geojson", driver="GeoJSON")

    counts: Dict[str, int] = {}
    split_frames = {}
    for split_name in ("source", "train", "val", "test"):
        sub = assigned[assigned["split"] == split_name].copy()
        sub.to_file(out / f"{split_name}.geojson", driver="GeoJSON")
        counts[split_name] = int(len(sub))
        split_frames[split_name] = sub

    leakage = audit_splits_leakage(split_frames, buffer_km=buffer_km)
    leaks = [k for k, v in leakage.items() if v]
    if leaks:
        print(f"[WARN] Spatial buffer proximity warnings (within {buffer_km} km): {leaks}")
    else:
        print(f"[OK] Zero spatial leakage across all split pairs (buffer={buffer_km} km).")
    return counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate split GeoJSONs and audit spatial leakage.")
    parser.add_argument("--input", type=str, default="data/splits/all_splits.geojson")
    parser.add_argument("--output-dir", type=str, default="data/splits")
    parser.add_argument("--method", type=str, default="country", choices=["country", "buffer"])
    parser.add_argument("--buffer-km", type=float, default=5.0)
    args = parser.parse_args()

    res = regenerate_split_geojsons(
        input_geojson=args.input,
        output_dir=args.output_dir,
        method=args.method,
        buffer_km=args.buffer_km,
    )
    print("Updated split site counts:", res)

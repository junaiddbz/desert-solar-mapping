"""
Google Earth Engine pipeline for Sentinel-2 cloud-free composites.

Uses COPERNICUS/S2_SR_HARMONIZED (not S2_SR) to avoid post-Jan-2022 radiometric
offset discontinuities introduced by ESA processing baseline changes. See:
https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
"""

import os
import ee


# ---------------------------------------------------------------------------
# Authentication & Initialization
# ---------------------------------------------------------------------------

def initialize_gee(project: str = None) -> None:
    """Authenticate and initialise the Earth Engine Python API.

    Parameters
    ----------
    project : str, optional
        GEE cloud project ID.  If None, the value of the ``GEE_PROJECT``
        environment variable is used.  Pass an explicit empty string to
        initialise without a project (personal/legacy accounts).
    """
    if project is None:
        project = os.environ.get("GEE_PROJECT", "")

    init_kwargs = {"project": project} if project else {}
    try:
        ee.Initialize(**init_kwargs)
    except Exception:
        ee.Authenticate()
        ee.Initialize(**init_kwargs)


# ---------------------------------------------------------------------------
# Cloud masking
# ---------------------------------------------------------------------------

def mask_s2_clouds_desert(image) -> ee.Image:
    """Apply Scene Classification Layer (SCL) based cloud masking tuned for
    arid / desert environments.

    SCL class definitions
    ---------------------
    0  : No data
    1  : Saturated / defective pixels
    2  : Dark area pixels           → KEEP  (shadowed terrain, not cloud)
    3  : Cloud shadows              → MASK
    4  : Vegetation                 → KEEP
    5  : Bare soil / desert         → KEEP  *** CRITICAL — see note below ***
    6  : Water                      → KEEP
    7  : Unclassified               → MASK
    8  : Cloud medium probability   → MASK
    9  : Cloud high probability     → MASK
    10 : Thin cirrus                → MASK
    11 : Snow / ice                 → KEEP  (rare in MENA; keeping avoids
                                             accidentally masking extremely
                                             bright but cloud-free surfaces)

    Why SCL class 5 (bare soil) MUST be kept
    -----------------------------------------
    Desert environments in MENA — sand dunes, gravel plains, salt flats, and
    exposed calcrete — have surface reflectance values of 0.30–0.55 across the
    visible spectrum and even higher in the SWIR.  These bright surfaces can
    superficially resemble medium-probability cloud returns in the ESA SCL
    classifier, but Sentinel-2 atmospheric correction (Sen2Cor) is specifically
    designed to discriminate them using the SCL algorithm.  Class 5 is the
    output of that discrimination: pixels that the algorithm has *already
    decided* are bare soil, not cloud.  Masking class 5 would remove the
    majority of valid ground pixels in the Sahara, Arabian Peninsula, and
    similar environments, producing near-empty composites.  For solar-farm
    mapping we additionally need the soil background around panels; losing it
    would destroy the negative-class signal entirely.
    """
    scl = image.select("SCL")

    # Build a boolean mask: 1 = keep, 0 = cloud/artefact to mask out.
    keep_mask = (
        scl.eq(2)   # dark area
        .Or(scl.eq(4))   # vegetation
        .Or(scl.eq(5))   # bare soil / desert — CRITICAL: keep (see above)
        .Or(scl.eq(6))   # water
        .Or(scl.eq(11))  # snow / ice
    )

    return image.updateMask(keep_mask)


# ---------------------------------------------------------------------------
# Composite building
# ---------------------------------------------------------------------------

def build_s2_composite(
    geometry,
    start_date: str,
    end_date: str,
    bands: list,
    max_cloud_pct: float = 30.0,
    resample_20m: bool = True,
    max_scenes: int = 25,
) -> ee.Image:
    """Build a cloud-free Sentinel-2 SR median composite for a given geometry.

    Parameters
    ----------
    geometry : ee.Geometry
        Area of interest.
    start_date : str
        ISO-8601 start date, e.g. ``"2022-01-01"``.
    end_date : str
        ISO-8601 end date (exclusive), e.g. ``"2022-12-31"``.
    bands : list of str
        Band names to include in the output image.  Supported: B2, B3, B4,
        B8A, B11, B12 (and any other Sentinel-2 SR band).
    max_cloud_pct : float
        Maximum ``CLOUDY_PIXEL_PERCENTAGE`` metadata value for scene-level
        pre-filtering.  Scenes with higher cloud cover are excluded before
        pixel-level masking.
    resample_20m : bool
        If ``True``, bilinearly resample 20 m bands (B8A, B11, B12) per-scene
        prior to ``.median()`` while each scene preserves its native 20 m UTM
        projection (avoiding post-median default 1-degree GEE projection collapse).

    Returns
    -------
    ee.Image
        Median composite clipped to *geometry*, surface reflectance in [0, 1].
        20 m bands (B8A, B11, B12) retain genuine 20 m detail upsampled to 10 m.
    """
    high_res_bands = [b for b in bands if b not in ("B8A", "B11", "B12")]
    low_res_bands = [b for b in bands if b in ("B8A", "B11", "B12")]

    def _mask_and_resample_scene(image):
        masked = mask_s2_clouds_desert(image).select(bands)
        if not resample_20m or not low_res_bands:
            return masked
        if high_res_bands:
            hr = masked.select(high_res_bands)
            lr = masked.select(low_res_bands).resample("bilinear")
            out = hr.addBands(lr).select(bands)
        else:
            out = masked.select(low_res_bands).resample("bilinear")
        return out.copyProperties(image, image.propertyNames())

    # NOTE: Use the harmonised collection to ensure radiometric consistency
    # across the Jan-2022 ESA processing baseline (PB) change boundary.
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
    )
    if max_scenes is not None and max_scenes > 0:
        collection = collection.sort("CLOUDY_PIXEL_PERCENTAGE").limit(max_scenes)
    collection = collection.map(_mask_and_resample_scene)

    # Median composite — robust to remaining cloud/shadow artefacts.
    composite = collection.median().select(bands).divide(10000)
    return composite.clip(geometry).toFloat()


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------

def check_composite_quality(
    image,
    geometry,
    min_valid_fraction: float = 0.80,
) -> dict:
    """Estimate the fraction of valid (unmasked) pixels in the composite.

    Parameters
    ----------
    image : ee.Image
        The composite returned by :func:`build_s2_composite`.
    geometry : ee.Geometry
        Area over which to compute coverage.
    min_valid_fraction : float
        Threshold below which the composite is considered unacceptable.

    Returns
    -------
    dict
        ``{"valid_fraction": float, "is_acceptable": bool}``
    """
    # reduceRegion on the mask layer gives mean = fraction of unmasked pixels.
    result = (
        image.select(0)
        .mask()
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geometry,
            scale=10,
            maxPixels=1e9,
        )
    )

    # Pull the first (and only) value from the dict.
    band_name = image.select(0).bandNames().get(0)
    valid_fraction = result.get(band_name).getInfo()

    if valid_fraction is None:
        valid_fraction = 0.0

    return {
        "valid_fraction": float(valid_fraction),
        "is_acceptable": float(valid_fraction) >= min_valid_fraction,
    }


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def export_site_chip(
    site_id,
    geometry,
    output_dir,
    bands,
    start_date: str = "2022-01-01",
    end_date: str = "2022-12-31",
    scale: int = 10,
    crs: str = "EPSG:4326",
):
    """Build a composite for one site and submit a Drive export task.

    Parameters
    ----------
    site_id : str
        Unique identifier used as the Drive file description and name.
    geometry : ee.Geometry
        Site bounding geometry.
    output_dir : str
        Google Drive folder name to export into.
    bands : list of str
        Bands to export.
    start_date, end_date : str
        Temporal window for the composite.
    scale : int
        Output pixel size in metres (default 10 m for Sentinel-2).
    crs : str
        Output coordinate reference system (EPSG code string).

    Returns
    -------
    ee.batch.Task
        The started export task object.
    """
    composite = build_s2_composite(geometry, start_date, end_date, bands)

    task = ee.batch.Export.image.toDrive(
        image=composite,
        description=str(site_id),
        folder=str(output_dir),
        fileNamePrefix=str(site_id),
        region=geometry,
        scale=scale,
        crs=crs,
        maxPixels=1e13,
        fileFormat="GeoTIFF",
    )
    task.start()
    return task


def export_batch_chips(
    sites_gdf,
    output_dir,
    bands,
    start_date: str = "2022-01-01",
    end_date: str = "2022-12-31",
    scale: int = 10,
) -> list:
    """Export composite chips for every site in a GeoDataFrame.

    Parameters
    ----------
    sites_gdf : geopandas.GeoDataFrame
        Must have a ``site_id`` column and a ``geometry`` column with polygon
        or bounding-box geometries in a geographic CRS.
    output_dir : str
        Google Drive folder name for all exports.
    bands : list of str
        Bands to export.
    start_date, end_date : str
        Temporal window shared by all sites.
    scale : int
        Output pixel size in metres.

    Returns
    -------
    list of (site_id, ee.batch.Task)
        One tuple per site.
    """
    tasks = []
    total = len(sites_gdf)

    for i, row in enumerate(sites_gdf.itertuples(), start=1):
        site_id = row.site_id
        geom = row.geometry

        # Convert shapely geometry to GEE geometry.
        bounds = geom.bounds  # (minx, miny, maxx, maxy)
        ee_geom = ee.Geometry.BBox(bounds[0], bounds[1], bounds[2], bounds[3])

        task = export_site_chip(
            site_id=site_id,
            geometry=ee_geom,
            output_dir=output_dir,
            bands=bands,
            start_date=start_date,
            end_date=end_date,
            scale=scale,
        )

        tasks.append((site_id, task))
        print(f"[{i}/{total}] Submitted export for site '{site_id}' — task id: {task.id}")

    return tasks


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    initialize_gee()
    # Test with Benban Solar Park, Egypt
    benban_bbox = ee.Geometry.BBox(32.68, 24.42, 32.80, 24.52)
    composite = build_s2_composite(
        benban_bbox,
        "2022-01-01",
        "2022-12-31",
        ["B2", "B3", "B4", "B8A", "B11", "B12"],
    )
    print("Band names:", composite.bandNames().getInfo())
    quality = check_composite_quality(composite, benban_bbox)
    print("Quality check:", quality)

"""
Local chip tiling and PyTorch dataset utilities for desert solar farm mapping.

This module handles:
- Tiling downloaded GeoTIFF site images into 256×256 chips with
  positive / hard-negative sampling.
- Computing per-band normalisation statistics (Welford's online algorithm).
- A ``ChipDataset`` compatible with ``torch.utils.data.DataLoader``.
"""

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    import rasterio
except ImportError:
    rasterio = None
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # Allow local GEE download & manifest tools without PyTorch
    torch = None
    Dataset = object


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Canonical order of bands as stored in chip .npy files.
# This MUST match the order used in download_chips_*.py / tile_site_geotiff().
CHIP_BAND_ORDER = ["B2", "B3", "B4", "B8A", "B11", "B12"]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in kilometres between two WGS-84 points."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def _pixel_to_lonlat(col: float, row: float, transform) -> tuple:
    """Convert pixel centre coordinates to (lon, lat) using an affine transform."""
    lon = transform.c + (col + 0.5) * transform.a + (row + 0.5) * transform.b
    lat = transform.f + (col + 0.5) * transform.d + (row + 0.5) * transform.e
    return lon, lat


# ---------------------------------------------------------------------------
# Chip tiling
# ---------------------------------------------------------------------------

def _sample_class_counts(
    n_pos: int,
    n_neg: int,
    positive_fraction: float,
    negative_fraction: float,
) -> Tuple[int, int]:
    """Return balanced ``(n_pos_keep, n_neg_keep)`` counts, handling 0 fractions safely."""
    if n_pos == 0 and n_neg == 0:
        return 0, 0
    if negative_fraction <= 0.0:
        return n_pos, 0
    if positive_fraction <= 0.0:
        return 0, n_neg
    if n_pos > 0 and n_neg > 0:
        # positive_fraction / negative_fraction = n_pos_keep / n_neg_keep
        ratio = positive_fraction / negative_fraction  # e.g. 0.7/0.3 ≈ 2.33
        n_pos_keep = min(n_pos, int(round(ratio * n_neg)))
        n_neg_keep = min(n_neg, int(round(n_pos_keep / ratio)))

        if n_pos_keep > n_pos:
            n_pos_keep = n_pos
            n_neg_keep = min(n_neg, int(round(n_pos_keep / ratio)))
        if n_neg_keep > n_neg:
            n_neg_keep = n_neg
            n_pos_keep = min(n_pos, int(round(ratio * n_neg_keep)))
        return n_pos_keep, n_neg_keep
    if n_pos > 0:
        return n_pos, 0
    return 0, n_neg


def tile_site_geotiff(
    geotiff_path,
    label_mask_path,
    output_dir,
    chip_size: int = 256,
    positive_fraction: float = 0.70,
    min_panel_pixel_fraction: float = 0.001,
    negative_fraction: float = 0.30,
    hard_negative_radius_km: float = 10.0,
    site_id: str = None,
    seed: int = 42,
    region: Optional[str] = None,
    composite_window: Optional[str] = None,
) -> list:
    """Tile a site GeoTIFF into chips and save positives + hard-negatives.

    Parameters
    ----------
    geotiff_path : str or Path
        Multi-band Sentinel-2 GeoTIFF for the site (C × H × W, float32,
        surface reflectance in [0, 1]).
    label_mask_path : str or Path
        Single-band binary label mask (0 = background, 1 = solar panel).
        Must have the same CRS, pixel size, and spatial extent as
        *geotiff_path*.
    output_dir : str or Path
        Directory where chip ``.npy`` files will be saved.
    chip_size : int
        Side length of each square chip in pixels (default 256).
    positive_fraction : float
        Target fraction of kept chips that are positive examples.
    min_panel_pixel_fraction : float
        A chip is "positive" if its fraction of panel pixels is at least
        this value (relative to ``chip_size ** 2``).
    negative_fraction : float
        Target fraction of kept chips that are hard-negative examples.
        (``positive_fraction + negative_fraction`` should equal 1.)
    hard_negative_radius_km : float
        A chip with zero panel pixels is a hard-negative candidate only
        when its centroid lies within this many km of the site centroid.
    site_id : str, optional
        Identifier prefix for saved files.  Derived from *geotiff_path* stem
        if not supplied.

    Returns
    -------
    list of dict
        One dict per saved chip with keys:
        ``chip_id``, ``site_id``, ``is_positive``, ``panel_pixel_fraction``,
        ``img_path``, ``mask_path``.
    """
    if rasterio is None:
        raise ImportError("rasterio is required for tile_site_geotiff")

    geotiff_path = Path(geotiff_path)
    label_mask_path = Path(label_mask_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if site_id is None:
        site_id = geotiff_path.stem

    # ------------------------------------------------------------------
    # 1. Open both rasters and validate they are co-registered.
    # ------------------------------------------------------------------
    with rasterio.open(geotiff_path) as src_img, \
         rasterio.open(label_mask_path) as src_mask:

        if src_img.crs != src_mask.crs:
            raise ValueError(
                f"CRS mismatch: image={src_img.crs}, mask={src_mask.crs}"
            )
        if (src_img.width, src_img.height) != (src_mask.width, src_mask.height):
            raise ValueError(
                f"Shape mismatch: image=({src_img.width}×{src_img.height}), "
                f"mask=({src_mask.width}×{src_mask.height})"
            )

        transform = src_img.transform
        height, width = src_img.height, src_img.width

        # Read full arrays into memory (site images are small — typically
        # ~1000×1000 px for a 10 km × 10 km site at 10 m).
        img_data  = src_img.read().astype(np.float32)   # (C, H, W)
        mask_data = src_mask.read(1).astype(np.uint8)   # (H, W)

        # Validate finite values and nodata masking
        if src_img.nodata is not None:
            nodata_mask = (img_data == src_img.nodata)
            img_data[nodata_mask] = 0.0

        if not np.isfinite(img_data).all():
            img_data = np.nan_to_num(img_data, nan=0.0, posinf=1.0, neginf=0.0)

        # Physical reflectance range clamp
        img_data = np.clip(img_data, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 2. Compute site centroid in geographic coordinates (lon, lat).
    # ------------------------------------------------------------------
    site_centre_lon, site_centre_lat = _pixel_to_lonlat(
        width / 2.0, height / 2.0, transform
    )

    # ------------------------------------------------------------------
    # 3. Slide chip window; classify each chip.
    # ------------------------------------------------------------------
    min_panel_pixels = min_panel_pixel_fraction * chip_size * chip_size

    positives: List[dict] = []
    hard_negatives: List[dict] = []

    chip_counter = 0  # global index across all chips (for naming)

    for row_start in range(0, height - chip_size + 1, chip_size):
        for col_start in range(0, width - chip_size + 1, chip_size):
            row_end = row_start + chip_size
            col_end = col_start + chip_size

            chip_img  = img_data[:, row_start:row_end, col_start:col_end]   # (C, 256, 256)
            chip_mask = mask_data[row_start:row_end, col_start:col_end]     # (256, 256)

            panel_pixels = int(chip_mask.sum())
            panel_fraction = panel_pixels / (chip_size * chip_size)

            # Quality check: skip candidate chips with > 20% nodata / unobserved boundary pixels
            valid_ratio = float((chip_img > 1e-4).any(axis=0).mean())
            if valid_ratio < 0.80:
                continue

            # Chip centroid in geographic coordinates.
            chip_lon, chip_lat = _pixel_to_lonlat(
                col_start + chip_size / 2.0,
                row_start + chip_size / 2.0,
                transform,
            )

            if panel_pixels >= min_panel_pixels:
                # Positive chip.
                positives.append({
                    "_img":             chip_img,
                    "_mask":            chip_mask,
                    "is_positive":      True,
                    "panel_pixel_fraction": panel_fraction,
                })
            elif panel_pixels == 0:
                dist_km = _haversine_km(
                    site_centre_lat, site_centre_lon,
                    chip_lat, chip_lon,
                )
                if dist_km <= hard_negative_radius_km:
                    hard_negatives.append({
                        "_img":             chip_img,
                        "_mask":            chip_mask,
                        "is_positive":      False,
                        "panel_pixel_fraction": 0.0,
                    })
            # else: partial positive below threshold → discard

    # ------------------------------------------------------------------
    # 4. Sample to meet the target positive / negative ratio.
    # ------------------------------------------------------------------
    n_pos = len(positives)
    n_neg = len(hard_negatives)
    if n_pos == 0 and n_neg == 0:
        return []
    n_pos_keep, n_neg_keep = _sample_class_counts(
        n_pos, n_neg, positive_fraction, negative_fraction
    )

    # Deterministic sampling anchored by explicit seed or SHA-256 of site_id
    # (avoids Python's process-randomized hash() across PYTHONHASHSEED resets).
    if seed is not None:
        effective_seed = seed
    else:
        digest = hashlib.sha256((site_id or "default").encode("utf-8")).hexdigest()
        effective_seed = int(digest[:8], 16) % (2**31)
    rng = random.Random(effective_seed)
    sampled_positives = rng.sample(positives, n_pos_keep)
    sampled_negatives = rng.sample(hard_negatives, n_neg_keep)
    all_chips = sampled_positives + sampled_negatives
    rng.shuffle(all_chips)

    # ------------------------------------------------------------------
    # 5–6. Save each chip as paired .npy files.
    # ------------------------------------------------------------------
    manifest = []

    for i, chip in enumerate(all_chips):
        chip_id   = f"{site_id}_chip{i:04d}"
        img_path  = output_dir / f"{chip_id}_img.npy"
        mask_path = output_dir / f"{chip_id}_mask.npy"

        np.save(img_path,  chip["_img"].astype(np.float32))
        np.save(mask_path, chip["_mask"].astype(np.uint8))

        entry = {
            "chip_id":              chip_id,
            "site_id":              site_id,
            "is_positive":          chip["is_positive"],
            "stratum":              "positive_site" if chip["is_positive"] else "hard_negative_adjacent",
            "panel_pixel_fraction": chip["panel_pixel_fraction"],
            "img_path":             str(img_path),
            "mask_path":            str(mask_path),
        }
        if region is not None:
            entry["region"] = region
        if composite_window is not None:
            entry["composite_window"] = composite_window
        manifest.append(entry)

    # ------------------------------------------------------------------
    # 7. Return manifest.
    # ------------------------------------------------------------------
    return manifest


# ---------------------------------------------------------------------------
# Normalisation statistics (Welford's online algorithm)
# ---------------------------------------------------------------------------

def compute_normalization_stats_from_chips(
    chip_paths: list,
    band_names: list,
) -> dict:
    """Compute per-band mean and standard deviation using Welford's algorithm.

    Processes one chip at a time so memory usage is O(C) regardless of
    dataset size.

    Parameters
    ----------
    chip_paths : list of str or Path
        Paths to ``*_img.npy`` chip files (shape C × H × W, float32).
    band_names : list of str
        Names corresponding to the C image channels (e.g. ``["B2","B3",…]``).

    Returns
    -------
    dict
        ``{band_name: {"mean": float, "std": float}, …}``
    """
    n_bands = len(band_names)

    # Welford accumulators: one entry per band.
    counts  = np.zeros(n_bands, dtype=np.float64)  # number of pixels seen
    means   = np.zeros(n_bands, dtype=np.float64)
    M2s     = np.zeros(n_bands, dtype=np.float64)  # sum of squared deviations

    for path in chip_paths:
        chip = np.load(path).astype(np.float64)  # (C, H, W)

        if chip.shape[0] != n_bands:
            raise ValueError(
                f"Chip at {path} has {chip.shape[0]} bands; "
                f"expected {n_bands} ({band_names})."
            )

        _, H, W = chip.shape
        n_new = H * W  # pixels per band in this chip

        for b in range(n_bands):
            pixels = chip[b].ravel()  # (H*W,)

            # Filter non-finite and nodata zero pixels so background borders don't contaminate stats
            valid_mask = np.isfinite(pixels) & (pixels > 1e-6)
            valid_pixels = pixels[valid_mask]
            n_valid = len(valid_pixels)
            if n_valid == 0:
                continue

            # Welford's update for a batch of new valid values.
            count_prev = counts[b]
            counts[b] += n_valid

            # Batch mean of this chip.
            batch_mean = valid_pixels.mean()

            # Update combined mean.
            delta = batch_mean - means[b]
            means[b] += delta * n_valid / counts[b]

            # Update combined M2 using the parallel / batch form of Welford.
            delta2 = batch_mean - means[b]
            M2s[b] += (
                valid_pixels.var() * n_valid          # within-chip variance × count
                + delta * delta2 * count_prev * n_valid / counts[b]  # between-chip term
            )

    stats = {}
    for b, name in enumerate(band_names):
        variance = M2s[b] / counts[b] if counts[b] > 1 else 0.0
        stats[name] = {
            "mean": float(means[b]),
            "std":  float(math.sqrt(variance)),
        }

    return stats


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class ChipDataset(Dataset):
    """PyTorch Dataset for solar-panel segmentation chips.

    Parameters
    ----------
    chip_manifest : list of dict
        Each dict must have ``"img_path"``, ``"mask_path"``, and ``"site_id"``
        keys (as returned by :func:`tile_site_geotiff`).
    norm_stats : dict
        Per-band statistics ``{band_name: {"mean": float, "std": float}}``.
    band_names : list of str
        Ordered list of band names whose indices should be loaded from each
        chip.  The order determines the channel order in returned tensors.
    augment : bool
        If ``True``, apply random flips and 90° rotations at load time.
    site_ids : list of str, optional
        Restrict the dataset to chips whose ``"site_id"`` is in this list.
        ``None`` (default) means all chips.
    """

    def __init__(
        self,
        chip_manifest: list,
        norm_stats: dict,
        band_names: Optional[list] = None,
        augment : bool = False,
        site_ids: Optional[List[str]] = None,
        bands: Optional[list] = None,
        bright_aug: bool = False,
    ) -> None:
        super().__init__()
        if band_names is None:
            band_names = bands if bands is not None else ["B2", "B3", "B4", "B8A", "B11", "B12"]

        if site_ids is not None:
            site_set = set(site_ids)
            self.manifest = [
                entry for entry in chip_manifest
                if entry["site_id"] in site_set
            ]
        else:
            self.manifest = list(chip_manifest)

        self.norm_stats = norm_stats
        self.band_names = band_names
        self.augment    = augment
        self.bright_aug = bool(bright_aug)

        # Pre-compute band index → norm vectors for fast __getitem__ access.
        self._means = np.array(
            [norm_stats[b]["mean"] for b in band_names], dtype=np.float32
        )  # (C,)
        self._stds = np.array(
            [norm_stats[b]["std"]  for b in band_names], dtype=np.float32
        )  # (C,)
        # Guard against zero std (constant band — extremely rare but defensive).
        self._stds = np.where(self._stds == 0.0, 1.0, self._stds)

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.manifest)

    # ------------------------------------------------------------------

    def __getitem__(self, idx: int):
        """Load, normalise, optionally augment, and return one chip.

        Returns
        -------
        (image, mask) : (torch.FloatTensor, torch.FloatTensor)
            image — shape (C, 256, 256), normalised surface reflectance.
            mask  — shape (1, 256, 256), binary label (float32 for BCE loss).
        """
        entry = self.manifest[idx]

        # -- Load from disk --------------------------------------------------
        img_p = str(entry["img_path"]).replace("\\", "/")
        mask_p = str(entry["mask_path"]).replace("\\", "/")
        img  = np.load(img_p).astype(np.float32)   # (C_full, H, W)
        mask = np.load(mask_p).astype(np.uint8)    # (H, W)

        # -- Select the requested bands --------------------------------------
        # Map each requested band name to its physical index in the chip
        # using the canonical storage order (CHIP_BAND_ORDER).  This ensures
        # that e.g. band_names=['B4','B3','B2'] correctly selects chip
        # channels [2, 1, 0] (Red, Green, Blue) rather than [0, 1, 2].
        band_indices = []
        for bn in self.band_names:
            if bn in CHIP_BAND_ORDER and img.shape[0] == len(CHIP_BAND_ORDER):
                band_indices.append(CHIP_BAND_ORDER.index(bn))
            else:
                # Fallback for chips that don't match canonical order:
                # use positional index.
                band_indices.append(len(band_indices))

        img = img[band_indices]  # (C, H, W)

        # -- Normalise per band ----------------------------------------------
        # Reshape stats to (C, 1, 1) for broadcasting.
        means = self._means[:, np.newaxis, np.newaxis]
        stds  = self._stds[:, np.newaxis, np.newaxis]
        img   = (img - means) / stds

        # -- Augmentation (numpy only, no torchvision dependency) ------------
        if self.augment:
            # Random horizontal flip (flip width axis = axis 2).
            if random.random() < 0.5:
                img  = np.flip(img,  axis=2).copy()
                mask = np.flip(mask, axis=1).copy()

            # Random vertical flip (flip height axis = axis 1).
            if random.random() < 0.5:
                img  = np.flip(img,  axis=1).copy()
                mask = np.flip(mask, axis=0).copy()

            # Random 90° rotation (k ∈ {0, 1, 2, 3}).
            k = random.randint(0, 3)
            if k > 0:
                img  = np.rot90(img,  k=k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()

            # Optional brightness/contrast & channel-gain jitter for domain randomization.
            if self.bright_aug:
                c_dim = img.shape[0]
                global_gain = random.uniform(0.85, 1.15)
                global_bias = random.uniform(-0.25, 0.25)
                ch_gain = np.array([random.uniform(0.85, 1.15) for _ in range(c_dim)], dtype=np.float32)[:, None, None]
                ch_bias = np.array([random.gauss(0.0, 0.15) for _ in range(c_dim)], dtype=np.float32)[:, None, None]
                img = img * (global_gain * ch_gain) + (global_bias + ch_bias)

        # -- Convert to tensors ----------------------------------------------
        img_tensor  = torch.from_numpy(img.copy())                            # (C, H, W)
        mask_tensor = torch.from_numpy(mask.copy()).unsqueeze(0).float()      # (1, H, W)

        return img_tensor, mask_tensor

"""
src/data/normalization.py
=========================
Per-band normalization utilities for Sentinel-2 chip arrays.

Welford's online algorithm is used for numerically stable, single-pass
mean/variance estimation without loading all chips into memory at once.

Public API
----------
compute_stats(chip_paths, band_names) -> dict
save_stats(stats, path)
load_stats(path) -> dict
normalize(chip_array, stats, band_names) -> np.ndarray
verify_stats(stats_path)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

CANONICAL_S2_BANDS = ("B2", "B3", "B4", "B8A", "B11", "B12")


# ---------------------------------------------------------------------------
# Welford's online algorithm helpers
# ---------------------------------------------------------------------------

def _welford_update(
    count: int,
    mean: float,
    M2: float,
    new_value: float,
) -> tuple[int, float, float]:
    """Single-sample Welford update.

    Parameters
    ----------
    count:
        Number of samples seen so far (before this update).
    mean:
        Current running mean.
    M2:
        Current sum of squared deviations from the mean.
    new_value:
        The new sample value.

    Returns
    -------
    (count + 1, new_mean, new_M2)
    """
    count += 1
    delta = new_value - mean
    mean += delta / count
    delta2 = new_value - mean
    M2 += delta * delta2
    return count, mean, M2


def _welford_finalize(count: int, M2: float) -> float:
    """Return population std from Welford accumulators."""
    if count < 2:
        return 0.0
    return math.sqrt(M2 / count)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def compute_stats(chip_paths: List[str], band_names: List[str]) -> Dict[str, Dict[str, float]]:
    """Compute per-band mean and standard deviation across all chips.

    Uses Welford's online algorithm so only one chip is in memory at a time.

    Parameters
    ----------
    chip_paths:
        List of file paths to GeoTIFF chips.  Each chip must have the same
        number of bands as ``len(band_names)``, in the same order.
    band_names:
        Human-readable band names, e.g. ``["B2", "B3", "B4", "B8A", "B11",
        "B12"]``.

    Returns
    -------
    dict
        ``{"B2": {"mean": float, "std": float}, ...}`` for every band.

    Raises
    ------
    ValueError
        If any chip has a band count that does not match ``band_names``.
    """
    n_bands = len(band_names)

    # Accumulators: one entry per band
    counts = [0] * n_bands
    means = [0.0] * n_bands
    M2s = [0.0] * n_bands

    for path in chip_paths:
        import rasterio
        with rasterio.open(path) as src:
            if src.count != n_bands:
                raise ValueError(
                    f"Chip {path} has {src.count} bands; expected {n_bands}."
                )
            data = src.read().astype(np.float64)  # shape: (C, H, W)

        for b in range(n_bands):
            band_data = data[b].ravel()
            # Update Welford accumulators pixel by pixel
            # Vectorised version of the scalar loop (equivalent, much faster)
            for pixel_val in band_data:
                counts[b], means[b], M2s[b] = _welford_update(
                    counts[b], means[b], M2s[b], float(pixel_val)
                )

    stats: Dict[str, Dict[str, float]] = {}
    for b, name in enumerate(band_names):
        std = _welford_finalize(counts[b], M2s[b])
        stats[name] = {"mean": float(means[b]), "std": float(std)}

    return stats


def save_stats(stats: Dict[str, Dict[str, float]], path: str) -> None:
    """Serialise ``stats`` to a JSON file.

    Parameters
    ----------
    stats:
        Dictionary returned by :func:`compute_stats`.
    path:
        Destination file path (created or overwritten).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)


def load_stats(path: str) -> Dict[str, Dict[str, float]]:
    """Load per-band statistics from a JSON file.

    Parameters
    ----------
    path:
        Path to the JSON file written by :func:`save_stats`.

    Returns
    -------
    dict
        ``{"B2": {"mean": float, "std": float}, ...}``
    """
    with open(path, "r") as f:
        return json.load(f)


def normalize(
    chip_array: np.ndarray,
    stats: Dict[str, Dict[str, float]],
    band_names: List[str],
) -> np.ndarray:
    """Apply per-band z-score normalisation to a chip array.

    Applies ``(x - mean) / std`` independently for each band.

    Parameters
    ----------
    chip_array:
        NumPy array of shape ``(C, H, W)`` where ``C == len(band_names)``.
    stats:
        Per-band statistics as returned by :func:`compute_stats` or
        :func:`load_stats`.
    band_names:
        Band names in the same order as the channel dimension of
        ``chip_array``.

    Returns
    -------
    np.ndarray
        Normalised array of the same shape and dtype ``float32``.

    Raises
    ------
    ValueError
        If the number of channels does not match ``len(band_names)``.
    """
    if chip_array.shape[0] != len(band_names):
        raise ValueError(
            f"chip_array has {chip_array.shape[0]} channels but "
            f"{len(band_names)} band names were provided."
        )

    out = chip_array.astype(np.float32)
    for i, name in enumerate(band_names):
        mean = float(stats[name]["mean"])
        std = float(stats[name]["std"])
        if std < 1e-12:
            std = 1.0  # avoid division by zero; band is constant
        out[i] = (out[i] - mean) / std

    return out


def verify_stats(stats_path: str) -> None:
    """Print per-band statistics and flag bands with near-zero std.

    Parameters
    ----------
    stats_path:
        Path to a JSON file produced by :func:`save_stats`.
    """
    stats = load_stats(stats_path)
    print(f"{'Band':<10}{'Mean':>15}{'Std':>15}")
    print("-" * 40)
    for band, values in stats.items():
        mean = values["mean"]
        std = values["std"]
        flag = "  ** WARNING: std < 1e-6 — band may be constant **" if std < 1e-6 else ""
        print(f"{band:<10}{mean:>15.6f}{std:>15.6f}{flag}")


# Official IBM-NASA Prithvi-EO-1.0-100M HLS pretraining statistics (config.yaml)
# converted from HLS L2 scale [0, 10000] to surface reflectance [0, 1].
# Band correspondence: B02->B2, B03->B3, B04->B4, B05->B8A, B06->B11, B07->B12.
PRITHVI_HLS_NORM_STATS: Dict[str, Dict[str, float]] = {
    "B2": {"mean": 775.2290211032589 / 10000.0, "std": 1281.526139861424 / 10000.0},
    "B3": {"mean": 1080.992780391705 / 10000.0, "std": 1270.0297974547493 / 10000.0},
    "B4": {"mean": 1228.5855250417867 / 10000.0, "std": 1399.4802505642526 / 10000.0},
    "B8A": {"mean": 2497.2022620507532 / 10000.0, "std": 1368.3446143747644 / 10000.0},
    "B11": {"mean": 2204.2139147975554 / 10000.0, "std": 1291.6764008585435 / 10000.0},
    "B12": {"mean": 1610.8324823273745 / 10000.0, "std": 1154.505683480695 / 10000.0},
}


def get_prithvi_hls_stats() -> Dict[str, Dict[str, float]]:
    """Return a copy of official Prithvi-100M HLS pretraining stats in [0, 1] reflectance scale."""
    return {band: dict(vals) for band, vals in PRITHVI_HLS_NORM_STATS.items()}


def compute_exact_source_train_stats(
    manifest: list,
    unet_source_log: dict,
    band_names: List[str] | None = None,
    base_dir: Path | None = None,
) -> Dict[str, Dict[str, float]] | None:
    """Recompute exact Welford stats across selected_train_site_ids from unet_source_results.json."""
    selected = set(unet_source_log.get("selected_train_site_ids", []))
    if not selected:
        return None
    root = Path(base_dir) if base_dir is not None else None
    src_paths = []
    for entry in manifest:
        if entry.get("split") == "source" and entry.get("site_id") in selected:
            raw_p = str(entry["img_path"]).replace("\\", "/")
            p_obj = Path(raw_p)
            if root is not None and not p_obj.is_absolute():
                p_obj = root / raw_p
            src_paths.append(p_obj)
    if not src_paths or not all(p.exists() for p in src_paths):
        return None

    bands = list(band_names or CANONICAL_S2_BANDS)
    n_bands = len(bands)
    counts = np.zeros(n_bands, dtype=np.float64)
    means = np.zeros(n_bands, dtype=np.float64)
    M2s = np.zeros(n_bands, dtype=np.float64)
    for p in src_paths:
        chip = np.load(p).astype(np.float64)
        for b in range(n_bands):
            px = chip[b].ravel()
            vp = px[np.isfinite(px) & (px > 1e-6)]
            nv = len(vp)
            if nv == 0:
                continue
            cp = counts[b]
            counts[b] += nv
            bm = vp.mean()
            d = bm - means[b]
            means[b] += d * nv / counts[b]
            d2 = bm - means[b]
            M2s[b] += vp.var() * nv + d * d2 * cp * nv / counts[b]

    return {
        b: {
            "mean": float(means[i]),
            "std": float(np.sqrt(M2s[i] / counts[i])) if counts[i] > 1 else 0.0,
        }
        for i, b in enumerate(bands)
    }


def _resolve_trained_source_norm_stats(
    manifest_path: Path,
    src_log_path: Path,
    ckpt_norm_path: Path,
    base_dir: Path | None = None,
) -> tuple[Dict[str, Dict[str, float]], str] | None:
    """Resolve strict 80%-source-train Welford stats matching a certified Source U-Net log."""
    if not (manifest_path.exists() and src_log_path.exists()):
        return None
    try:
        src_log = json.loads(src_log_path.read_text(encoding="utf-8"))
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    except Exception:
        return None
    if src_log.get("dataset_manifest_hash") != manifest_hash:
        return None
    if ckpt_norm_path.exists():
        return load_stats(str(ckpt_norm_path)), hashlib.sha256(ckpt_norm_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    exact = compute_exact_source_train_stats(manifest, src_log, base_dir=base_dir)
    if exact is None:
        return None
    digest = hashlib.sha256(json.dumps(exact, indent=2).encode("utf-8")).hexdigest()
    return exact, digest


def sync_source_train_norm_stats(
    manifest_path: Path | str | None = None,
    src_log_path: Path | str | None = None,
    base_dir: Path | None = None,
) -> Dict[str, Dict[str, float]] | None:
    """Reconcile on-disk norm_stats_source.json copies with the exact Source U-Net training subset."""
    root = Path(base_dir) if base_dir is not None else Path(".")
    m_path = Path(manifest_path) if manifest_path is not None else (root / "data/processed/chips/manifest.json")
    s_path = Path(src_log_path) if src_log_path is not None else (root / "experiments/logs/unet_source_results.json")
    ckpt_norm_path = root / "experiments/checkpoints/unet_source/norm_stats_source.json"

    resolved = _resolve_trained_source_norm_stats(m_path, s_path, ckpt_norm_path, base_dir=base_dir)
    if resolved is None:
        return None
    stats, _ = resolved
    payload = json.dumps(stats, indent=2)
    targets = [root / "data/splits/norm_stats_source.json"]
    proc_path = root / "data/processed/norm_stats_source.json"
    if proc_path.parent.exists():
        targets.append(proc_path)
    if ckpt_norm_path.parent.exists():
        targets.append(ckpt_norm_path)
    for dst in targets:
        if dst.exists() and dst.read_text(encoding="utf-8") == payload:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.tmp")
        tmp_dst.write_text(payload, encoding="utf-8")
        os.replace(tmp_dst, dst)
    return stats


def resolve_norm_stats(
    mode: str = "target_welford",
    base_dir: Path | None = None,
) -> tuple[Dict[str, Dict[str, float]], str]:
    """Resolve per-band normalization statistics dict and its SHA-256 digest by mode."""
    if mode == "pretrain_hls":
        stats = get_prithvi_hls_stats()
        digest = hashlib.sha256(json.dumps(stats, sort_keys=True).encode()).hexdigest()
        return stats, digest

    root = Path(base_dir) if base_dir is not None else Path(".")
    if mode == "source_welford":
        trained = _resolve_trained_source_norm_stats(
            root / "data/processed/chips/manifest.json",
            root / "experiments/logs/unet_source_results.json",
            root / "experiments/checkpoints/unet_source/norm_stats_source.json",
            base_dir=base_dir,
        )
        if trained is not None:
            return trained
        candidates = (root / "data/splits/norm_stats_source.json", root / "data/processed/norm_stats_source.json")
    elif mode == "target_welford":
        candidates = (root / "data/splits/norm_stats.json", root / "data/processed/norm_stats.json")
    else:
        raise ValueError(f"Unsupported norm_mode '{mode}'. Choose from 'target_welford', 'source_welford', 'pretrain_hls'.")

    for cand in candidates:
        if cand.exists():
            return load_stats(str(cand)), hashlib.sha256(cand.read_bytes()).hexdigest()
    raise FileNotFoundError(f"No normalization stats file found for norm_mode='{mode}' among {[str(c) for c in candidates]}.")


def compute_band_spatial_stats(
    chip_array: np.ndarray,
    band_names: List[str] | None = None,
    min_std: float = 1e-4,
) -> Dict[str, object]:
    """Inspect per-band within-array spatial variation to detect flattened resampling."""
    arr = np.asarray(chip_array, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] not in (3, 4, 6) and arr.shape[-1] in (3, 4, 6):
        arr = np.transpose(arr, (2, 0, 1))
    names = list(band_names or CANONICAL_S2_BANDS[: arr.shape[0]])
    valid = np.all(np.isfinite(arr), axis=0) & (np.sum(np.abs(arr), axis=0) > 1e-6)
    per_band: Dict[str, Dict[str, object]] = {}
    flat_bands: List[str] = []
    for i, name in enumerate(names):
        px = arr[i][valid] if valid.any() else arr[i].ravel()
        b_std = float(np.std(px)) if px.size > 0 else 0.0
        b_rng = float(np.max(px) - np.min(px)) if px.size > 0 else 0.0
        is_flat = bool(b_std < min_std)
        if is_flat:
            flat_bands.append(name)
        per_band[name] = {"std": b_std, "range": b_rng, "is_flat": is_flat}
    return {
        "bands": per_band,
        "flat_bands": flat_bands,
        "all_bands_spatially_valid": len(flat_bands) == 0,
    }

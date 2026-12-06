"""
src/models/spectral_baseline.py
===============================
Non-neural and physical spectral baselines for desert solar farm mapping:

1. SpectralThresholdDetector:
   Rule-based physical index detector:
   (albedo > t1) & (NDVI < t2) & (SWIR1 < t3)
   Thresholds are tuned strictly on the validation set.

2. RandomForestPixelBaseline:
   Per-pixel Random Forest classifier operating on 6 spectral bands +
   spectral indices (NDVI, NDWI, albedo). Directly measures the value
   of spatial context provided by neural decoders.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, List, Optional, Tuple, Union
import numpy as np


def normalize_chips_for_baseline(
    images: np.ndarray,
    mode: str = "raw",
    norm_stats: Optional[dict] = None,
) -> np.ndarray:
    """Apply raw, per_chip_zscore, or target_welford standardization to (N, 6, H, W) chips."""
    arr = np.asarray(images, dtype=np.float32)
    single = arr.ndim == 3
    if single:
        arr = arr[np.newaxis, ...]
    if mode == "raw":
        out = arr
    elif mode == "per_chip_zscore":
        mean = arr.mean(axis=(2, 3), keepdims=True)
        std = np.where(arr.std(axis=(2, 3), keepdims=True) < 1e-6, 1.0, arr.std(axis=(2, 3), keepdims=True))
        out = (arr - mean) / std
    elif mode == "target_welford":
        if not norm_stats:
            raise ValueError("norm_stats required when mode='target_welford'")
        bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
        means = np.array([norm_stats[b]["mean"] for b in bands], dtype=np.float32)[None, :, None, None]
        stds = np.array([max(float(norm_stats[b]["std"]), 1e-6) for b in bands], dtype=np.float32)[None, :, None, None]
        out = (arr - means) / stds
    else:
        raise ValueError(f"Unsupported baseline normalization mode: {mode!r}")
    return out[0] if single else out


class SpectralThresholdDetector:
    """
    Physical spectral index threshold detector for photovoltaic solar panels in arid regions.

    Panels in deserts are characterized by:
    - Moderate-to-high visible albedo (reflective glass and silicon)
    - Low NDVI (near-zero or negative, distinguishing from vegetation)
    - Low SWIR reflectance (silicon strongly absorbs in SWIR, unlike desert sand/quartz which is bright in SWIR).
    """

    def __init__(self, t_albedo: float = 0.20, t_ndvi: float = 0.15, t_swir: float = 0.25, norm_mode: str = "raw", norm_stats: Optional[dict] = None):
        self.t_albedo = t_albedo
        self.t_ndvi = t_ndvi
        self.t_swir = t_swir
        self.norm_mode = norm_mode
        self.norm_stats = norm_stats

    @staticmethod
    def compute_indices(images: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract indices from (N, 6, H, W) or (6, H, W) Sentinel-2 array.
        Bands order: [B2(Blue), B3(Green), B4(Red), B8A(NIR), B11(SWIR1), B12(SWIR2)].
        """
        if images.ndim == 3:
            images = images[np.newaxis, ...]

        b2 = images[:, 0]
        b3 = images[:, 1]
        b4 = images[:, 2]
        b8a = images[:, 3]
        b11 = images[:, 4]

        # Albedo approximation: mean of visible + NIR
        albedo = (b2 + b3 + b4 + b8a) / 4.0

        # NDVI: (NIR - Red) / (NIR + Red + eps)
        eps = 1e-6
        ndvi = (b8a - b4) / (b8a + b4 + eps)

        swir = b11
        return albedo, ndvi, swir

    def _extract_threshold_indices(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract normalized albedo/SWIR alongside scale-invariant physical NDVI."""
        _, ndvi_raw, _ = self.compute_indices(images)
        if self.norm_mode == "raw":
            albedo, _, swir = self.compute_indices(images)
            return albedo, ndvi_raw, swir
        proc = normalize_chips_for_baseline(images, mode=self.norm_mode, norm_stats=self.norm_stats)
        albedo, _, swir = self.compute_indices(proc)
        return albedo, ndvi_raw, swir

    def predict(self, images: np.ndarray) -> np.ndarray:
        """
        Returns binary mask (N, H, W) of uint8 {0, 1}.
        """
        albedo, ndvi, swir = self._extract_threshold_indices(images)
        pred = (albedo > self.t_albedo) & (ndvi < self.t_ndvi) & (swir < self.t_swir)
        return pred.astype(np.uint8)

    def fit_on_val(
        self,
        val_images: np.ndarray,
        val_masks: np.ndarray,
        albedo_grid: Optional[List[float]] = None,
        ndvi_grid: Optional[List[float]] = None,
        swir_grid: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """
        Grid search on validation set to find optimal thresholds maximizing IoU.
        """
        if ndvi_grid is None:
            ndvi_grid = [0.05, 0.10, 0.15, 0.20]
        if self.norm_mode != "raw":
            if albedo_grid is None:
                albedo_grid = [-1.5, -1.0, -0.5, 0.0, 0.5]
            if swir_grid is None:
                swir_grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
        else:
            if albedo_grid is None:
                albedo_grid = [0.10, 0.15, 0.20, 0.25, 0.30]
            if swir_grid is None:
                swir_grid = [0.15, 0.20, 0.25, 0.30, 0.35]

        albedo, ndvi, swir = self._extract_threshold_indices(val_images)
        albedo = albedo.ravel()
        ndvi = ndvi.ravel()
        swir = swir.ravel()
        y_true = (val_masks > 0).ravel()
        pos_true = int(y_true.sum())

        best_iou = -1.0
        best_params = {}

        swir_masks = {t3: (swir < t3) for t3 in swir_grid}
        for t1 in albedo_grid:
            m1 = albedo > t1
            for t2 in ndvi_grid:
                m12 = m1 & (ndvi < t2)
                for t3 in swir_grid:
                    y_pred = m12 & swir_masks[t3]
                    n_pred = int(y_pred.sum())
                    inter = int(y_pred[y_true].sum()) if n_pred > 0 and pos_true > 0 else 0
                    union = pos_true + n_pred - inter
                    iou = float(inter / union) if union > 0 else 0.0
                    if iou > best_iou:
                        best_iou = iou
                        best_params = {"t_albedo": t1, "t_ndvi": t2, "t_swir": t3, "val_iou": float(best_iou)}

        self.t_albedo = best_params["t_albedo"]
        self.t_ndvi = best_params["t_ndvi"]
        self.t_swir = best_params["t_swir"]
        return best_params


class RandomForestPixelBaseline:
    """
    Per-pixel spectral feature Random Forest classifier.
    Features per pixel: [B2, B3, B4, B8A, B11, B12, albedo, NDVI, NDWI].
    """

    def __init__(self, n_estimators: int = 50, max_depth: int = 12, random_state: int = 42, norm_mode: str = "raw", norm_stats: Optional[dict] = None):
        from sklearn.ensemble import RandomForestClassifier

        self.random_state = random_state
        self.norm_mode = norm_mode
        self.norm_stats = norm_stats
        self.rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )

    @staticmethod
    def extract_features(images: np.ndarray) -> np.ndarray:
        """
        Args:
            images: (N, 6, H, W) array of surface reflectance.
        Returns:
            (N * H * W, 9) feature matrix.
        """
        if images.ndim == 3:
            images = images[np.newaxis, ...]

        N, C, H, W = images.shape
        b2 = images[:, 0]
        b3 = images[:, 1]
        b4 = images[:, 2]
        b8a = images[:, 3]
        b11 = images[:, 4]
        b12 = images[:, 5]

        eps = 1e-6
        albedo = (b2 + b3 + b4 + b8a) / 4.0
        ndvi = (b8a - b4) / (b8a + b4 + eps)
        ndwi = (b3 - b8a) / (b3 + b8a + eps)  # McFeeters water index

        # Stack into (N, 9, H, W)
        feats = np.stack([b2, b3, b4, b8a, b11, b12, albedo, ndvi, ndwi], axis=1)
        # Reshape to (N * H * W, 9)
        feats = feats.transpose(0, 2, 3, 1).reshape(-1, 9)
        return feats

    def fit(self, train_images: np.ndarray, train_masks: np.ndarray, max_pixels: int = 100_000) -> None:
        """Fit Random Forest on subsampled pixel pool to maintain balanced representation."""
        proc = normalize_chips_for_baseline(train_images, mode=self.norm_mode, norm_stats=self.norm_stats)
        X = self.extract_features(proc)
        y = (train_masks > 0).ravel().astype(np.uint8)

        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]

        n_pos = len(pos_idx)
        n_neg = len(neg_idx)

        # Sample balanced pixels up to max_pixels
        n_keep_each = min(max_pixels // 2, n_pos) if n_pos > 0 else max_pixels // 2
        rng = np.random.default_rng(self.random_state)

        if n_pos > 0:
            sample_pos = rng.choice(pos_idx, size=min(n_pos, n_keep_each), replace=False)
        else:
            sample_pos = np.array([], dtype=int)

        sample_neg = rng.choice(neg_idx, size=min(n_neg, n_keep_each), replace=False)
        keep_idx = np.concatenate([sample_pos, sample_neg])
        rng.shuffle(keep_idx)

        self.rf.fit(X[keep_idx], y[keep_idx])

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Predict positive pixel probabilities of shape (N, H, W)."""
        orig_ndim = images.ndim
        proc = normalize_chips_for_baseline(images, mode=self.norm_mode, norm_stats=self.norm_stats)
        if proc.ndim == 3:
            proc = proc[np.newaxis, ...]
        N, C, H, W = proc.shape
        X = self.extract_features(proc)
        probs = self.rf.predict_proba(X)[:, 1].reshape(N, H, W)
        return probs[0] if orig_ndim == 3 else probs

    def predict(self, images: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary masks of shape (N, H, W).
        """
        probs = self.predict_proba(images)
        return (probs >= threshold).astype(np.uint8)


def run_baseline_evaluation(manifest: list, norm_stats: Optional[dict] = None) -> dict:
    """Run both Spectral Threshold and Pixel Random Forest baselines on manifest chips."""
    def load_split_chips(split_name: str):
        imgs, masks, entries = [], [], []
        for entry in manifest:
            if entry.get("split") == split_name:
                p_img = str(entry["img_path"]).replace("\\", "/")
                p_mask = str(entry["mask_path"]).replace("\\", "/")
                imgs.append(np.load(p_img).astype(np.float32))
                masks.append(np.load(p_mask).astype(np.uint8))
                entries.append(entry)
        if len(imgs) == 0:
            return np.empty((0, 6, 256, 256), dtype=np.float32), np.empty((0, 256, 256), dtype=np.uint8), []
        return np.stack(imgs, axis=0), np.stack(masks, axis=0), entries

    train_imgs, train_masks, train_entries = load_split_chips("train")
    val_imgs, val_masks, val_entries = load_split_chips("val")
    test_imgs, test_masks, test_entries = load_split_chips("test")

    print(f"Loaded: Train {train_imgs.shape[0]} | Val {val_imgs.shape[0]} | Test {test_imgs.shape[0]}")

    from src.training.evaluate import evaluate_test_suite

    def _build_records(preds, probs=None):
        recs = []
        for i, entry in enumerate(test_entries):
            recs.append({
                "chip_id": entry.get("chip_id", f"chip_{i}"),
                "site_id": entry.get("site_id", "unknown"),
                "region": entry.get("region", "unknown"),
                "stratum": entry.get("stratum", "positive_site" if entry.get("is_positive", True) else "negative"),
                "is_positive": bool(entry.get("is_positive", True)),
                "y_true": (test_masks[i] > 0),
                "y_pred": (preds[i] > 0),
                "y_prob": probs[i] if probs is not None else None,
            })
        return recs

    # 1. Spectral Threshold Detector
    detector = SpectralThresholdDetector()
    if len(val_imgs) > 0:
        print("Fitting Spectral Threshold Detector on validation set...")
        detector.fit_on_val(val_imgs, val_masks)

    thresh_preds = detector.predict(test_imgs)
    st_eval = evaluate_test_suite(_build_records(thresh_preds), n_boot=1000, ci=95.0, seed=42)
    point_iou, lo, hi = st_eval["test_point_iou"], st_eval["test_ci_lower"], st_eval["test_ci_upper"]
    print(f"Spectral Threshold Detector Test Point IoU: {point_iou:.4f} [Boot: {st_eval['test_boot_mean_iou']:.4f}, CI: {lo:.4f}, {hi:.4f}]")

    # 2. Random Forest Baseline (if sklearn installed / threshold_only=False)
    rf_eval = {}
    rf_point_iou = rf_lo = rf_hi = 0.0
    norm_controls: Dict[str, dict] = {}
    if norm_stats is None:
        from src.data.normalization import resolve_norm_stats
        norm_stats, _ = resolve_norm_stats("target_welford")

    # Normalized Spectral Threshold controls (target_welford and per_chip_zscore)
    for t_mode in ("target_welford", "per_chip_zscore"):
        tdet = SpectralThresholdDetector(norm_mode=t_mode, norm_stats=norm_stats if t_mode == "target_welford" else None)
        if len(val_imgs) > 0:
            tdet.fit_on_val(val_imgs, val_masks)
        t_preds = tdet.predict(test_imgs)
        t_eval = evaluate_test_suite(_build_records(t_preds), n_boot=1000, ci=95.0, seed=42)
        norm_controls[f"spectral_threshold_{t_mode}"] = {
            "norm_mode": t_mode,
            **t_eval,
            "selected_thresholds": {"t_albedo": float(tdet.t_albedo), "t_ndvi": float(tdet.t_ndvi), "t_swir": float(tdet.t_swir)},
            "formatted_result": f"{t_eval['test_point_iou']:.4f} [95% BCa CI: {t_eval['test_ci_lower']:.4f}, {t_eval['test_ci_upper']:.4f}]",
        }
        print(f"Spectral Threshold ({t_mode}) Test Point IoU: {t_eval['test_point_iou']:.4f} | FPR={t_eval['neg_chip_fp_rate']*100:.2f}%")

    try:
        rf = RandomForestPixelBaseline(n_estimators=30, max_depth=10)
        if len(train_imgs) > 0:
            print("Fitting Random Forest Baseline on train pixels...")
            rf.fit(train_imgs, train_masks, max_pixels=50_000)

        rf_probs = rf.predict_proba(test_imgs)
        rf_preds = (rf_probs >= 0.5).astype(np.uint8)
        rf_eval = evaluate_test_suite(_build_records(rf_preds, rf_probs), n_boot=1000, ci=95.0, seed=42)
        rf_point_iou, rf_lo, rf_hi = rf_eval["test_point_iou"], rf_eval["test_ci_lower"], rf_eval["test_ci_upper"]
        print(f"Random Forest Pixel Baseline Test Point IoU: {rf_point_iou:.4f} [Boot: {rf_eval['test_boot_mean_iou']:.4f}, CI: {rf_lo:.4f}, {rf_hi:.4f}]")

        for rf_mode in ("target_welford", "per_chip_zscore"):
            rf_n = RandomForestPixelBaseline(
                n_estimators=30, max_depth=10, norm_mode=rf_mode,
                norm_stats=norm_stats if rf_mode == "target_welford" else None,
            )
            if len(train_imgs) > 0:
                rf_n.fit(train_imgs, train_masks, max_pixels=50_000)
            rf_n_probs = rf_n.predict_proba(test_imgs)
            rf_n_preds = (rf_n_probs >= 0.5).astype(np.uint8)
            rf_n_eval = evaluate_test_suite(_build_records(rf_n_preds, rf_n_probs), n_boot=1000, ci=95.0, seed=42)
            norm_controls[f"random_forest_{rf_mode}"] = {
                "norm_mode": rf_mode,
                **rf_n_eval,
                "formatted_result": f"{rf_n_eval['test_point_iou']:.4f} [95% BCa CI: {rf_n_eval['test_ci_lower']:.4f}, {rf_n_eval['test_ci_upper']:.4f}]",
            }
            print(f"Random Forest ({rf_mode}) Test Point IoU: {rf_n_eval['test_point_iou']:.4f} | FPR={rf_n_eval['neg_chip_fp_rate']*100:.2f}%")
    except ImportError:
        print("[WARN] scikit-learn not installed; skipped RandomForestPixelBaseline (Spectral Threshold controls completed).")

    import hashlib
    import sys
    try:
        import sklearn
        sklearn_ver = getattr(sklearn, "__version__", "unknown")
    except ImportError:
        sklearn_ver = "unknown"

    manifest_p = Path("data/processed/chips/manifest.json")
    manifest_hash = hashlib.sha256(manifest_p.read_bytes()).hexdigest() if manifest_p.exists() else "unknown"

    val_sites_list = sorted(list(set(c["site_id"] for c in manifest if c.get("split") == "val")))
    test_sites_list = sorted(list(set(c["site_id"] for c in manifest if c.get("split") == "test")))
    test_pos_sites_list = sorted(list(set(c["site_id"] for c in manifest if c.get("split") == "test" and c.get("is_positive", True))))
    train_sites_list = sorted(list(set(c["site_id"] for c in manifest if c.get("split") == "train")))

    baseline_cfg = {
        "spectral_threshold": {
            "albedo_grid": [0.10, 0.15, 0.20, 0.25, 0.30],
            "ndvi_grid": [0.05, 0.10, 0.15, 0.20],
            "swir_grid": [0.15, 0.20, 0.25, 0.30, 0.35],
            "tuning_set": "morocco_val",
            "tuning_metric": "pooled_pixel_iou",
        },
        "random_forest": {
            "n_estimators": 30,
            "max_depth": 10,
            "max_pixels": 50000,
            "features": ["B2", "B3", "B4", "B8A", "B11", "B12", "NDVI", "NDWI", "Albedo"],
            "random_state": 42,
            "training_set": f"{len(train_entries)}_mena_chips",
        },
    }
    baseline_config_hash = hashlib.sha256(json.dumps(baseline_cfg, sort_keys=True).encode("utf-8")).hexdigest()

    software_metadata = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "numpy_version": getattr(np, "__version__", "unknown"),
        "sklearn_version": sklearn_ver,
    }

    results = {
        "metadata": {
            "dataset_manifest_hash": manifest_hash,
            "baseline_config_hash": baseline_config_hash,
            "software_metadata": software_metadata,
            "train_sites_count": len(train_sites_list),
            "val_sites_count": len(val_sites_list),
            "test_sites_count": len(test_sites_list),
            "test_positive_sites_count": len(test_pos_sites_list),
            "test_negative_chips_count": st_eval["n_test_negative_chips"],
            "selected_train_site_ids": train_sites_list,
            "selected_val_site_ids": val_sites_list,
            "selected_test_site_ids": test_sites_list,
            "ci_method": "site_bootstrap_bca",
            "n_boot": 1000,
            "ci_level": 95.0,
        },
        "spectral_threshold": {
            "model": "spectral_threshold_detector",
            "dataset_manifest_hash": manifest_hash,
            "baseline_config_hash": baseline_config_hash,
            **st_eval,
            "ci_lower": float(lo),
            "ci_upper": float(hi),
            "ci_method": "site_bootstrap_bca",
            "n_boot": 1000,
            "ci_level": 95.0,
            "threshold_grid": {
                "albedo_grid": [0.10, 0.15, 0.20, 0.25, 0.30],
                "ndvi_grid": [0.05, 0.10, 0.15, 0.20],
                "swir_grid": [0.15, 0.20, 0.25, 0.30, 0.35],
            },
            "selected_thresholds": {
                "t_albedo": float(detector.t_albedo),
                "t_ndvi": float(detector.t_ndvi),
                "t_swir": float(detector.t_swir),
            },
            "tuning_set": "morocco_val",
            "tuning_metric": "pooled_pixel_iou",
            "formatted_result": f"{point_iou:.4f} [95% BCa CI: {lo:.4f}, {hi:.4f}]",
        },
        "random_forest": {
            "model": "random_forest_pixel_baseline",
            "dataset_manifest_hash": manifest_hash,
            "baseline_config_hash": baseline_config_hash,
            **rf_eval,
            "ci_lower": float(rf_lo),
            "ci_upper": float(rf_hi),
            "ci_method": "site_bootstrap_bca",
            "n_boot": 1000,
            "ci_level": 95.0,
            "hyperparameters": {
                "n_estimators": 30,
                "max_depth": 10,
                "max_pixels": 50000,
                "features": ["B2", "B3", "B4", "B8A", "B11", "B12", "NDVI", "NDWI", "Albedo"],
                "random_state": 42,
                "training_set": f"{len(train_entries)}_mena_chips",
            },
            "formatted_result": f"{rf_point_iou:.4f} [95% BCa CI: {rf_lo:.4f}, {rf_hi:.4f}]",
        },
        "normalized_controls": norm_controls,
    }
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate spectral baselines")
    parser.add_argument("--device", type=str, default="cpu", help="Device (unused, CPU only)")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic self-test only")
    parser.add_argument("--threshold-only", action="store_true", help="Run pure-NumPy spectral threshold raw vs normalized sweep without overwriting RF log if sklearn absent")
    args = parser.parse_args()

    manifest_path = Path("data/processed/chips/manifest.json")
    if args.self_test or not manifest_path.exists():
        print("Testing SpectralThresholdDetector and RandomForestPixelBaseline...")
        rng = np.random.default_rng(42)
        fake_imgs = rng.uniform(0.1, 0.4, size=(4, 6, 64, 64)).astype(np.float32)
        fake_masks = np.zeros((4, 64, 64), dtype=np.uint8)
        fake_masks[:, 20:40, 20:40] = 1

        detector = SpectralThresholdDetector()
        preds_thresh = detector.predict(fake_imgs)
        print(f"SpectralThresholdDetector output shape: {preds_thresh.shape}")
        assert preds_thresh.shape == (4, 64, 64)

        try:
            rf = RandomForestPixelBaseline(n_estimators=10, max_depth=5)
            rf.fit(fake_imgs[:2], fake_masks[:2], max_pixels=5000)
            preds_rf = rf.predict(fake_imgs[2:])
            print(f"RandomForestPixelBaseline output shape: {preds_rf.shape}")
            assert preds_rf.shape == (2, 64, 64)
        except ImportError:
            print("RandomForestPixelBaseline skipped (scikit-learn not installed).")

        print("Spectral baselines self-test: PASS!")
    else:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        results = run_baseline_evaluation(manifest)
        if not args.threshold_only:
            os.makedirs("experiments/logs", exist_ok=True)
            with open("experiments/logs/spectral_baselines_results.json", "w") as f:
                json.dump(results, f, indent=2)
            print("Results saved to experiments/logs/spectral_baselines_results.json")

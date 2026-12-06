"""Unit tests for Welford normalization, domain-shift ablation preprocessing, and chip audits."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.inspect_chips import robust_scale, run_boundary_audit
from src.data.normalization import (
    PRITHVI_HLS_NORM_STATS,
    _welford_finalize,
    _welford_update,
    compute_band_spatial_stats,
    compute_stats,
    get_prithvi_hls_stats,
    load_stats,
    normalize,
    resolve_norm_stats,
    save_stats,
    sync_source_train_norm_stats,
)
from src.training.ablate_source_unet import (
    ABLATION_CONDITIONS,
    _normalize_chip,
    compute_exact_source_train_stats,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_RASTERIO = importlib.util.find_spec("rasterio") is not None


class TestNormalization(unittest.TestCase):
    """Validate online Welford statistics, HLS presets, and synced disk artifacts."""

    def test_scalar_welford_matches_numpy(self) -> None:
        values = [1.5, 2.0, 3.5, 4.0, 9.0, 12.0]
        count, mean, m2 = 0, 0.0, 0.0
        for v in values:
            count, mean, m2 = _welford_update(count, mean, m2, v)
        std = _welford_finalize(count, m2)
        self.assertEqual(count, len(values))
        self.assertAlmostEqual(mean, float(np.mean(values)), places=12)
        self.assertAlmostEqual(std, float(np.std(values, ddof=0)), places=12)

    def test_save_load_and_normalize_npy_roundtrip(self) -> None:
        bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chip1 = rng.uniform(0.05, 0.6, size=(6, 16, 16)).astype(np.float32)
            stats = {}
            for idx, b in enumerate(bands):
                c, m, m2 = 0, 0.0, 0.0
                for val in chip1[idx].ravel():
                    c, m, m2 = _welford_update(c, m, m2, float(val))
                stats[b] = {"mean": float(m), "std": float(_welford_finalize(c, m2))}

            stats_file = tmp / "stats.json"
            save_stats(stats, str(stats_file))
            loaded = load_stats(str(stats_file))
            self.assertEqual(stats, loaded)

            normed = normalize(chip1, loaded, bands)
            expected_b3 = (chip1[1] - loaded["B3"]["mean"]) / loaded["B3"]["std"]
            np.testing.assert_allclose(normed[1], expected_b3.astype(np.float32), rtol=1e-6, atol=1e-6)

    @unittest.skipUnless(HAS_RASTERIO, "rasterio required for GeoTIFF compute_stats")
    def test_compute_stats_geotiffs_matches_valid_pixels(self) -> None:
        import rasterio
        from rasterio.transform import from_origin

        bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chip1 = rng.uniform(0.05, 0.6, size=(6, 16, 16)).astype(np.float32)
            tif_p = tmp / "c1.tif"
            with rasterio.open(
                tif_p, "w", driver="GTiff", height=16, width=16, count=6, dtype="float32", transform=from_origin(0, 0, 10, 10)
            ) as dst:
                dst.write(chip1)
            stats = compute_stats([str(tif_p)], bands)
            for idx, b in enumerate(bands):
                px = chip1[idx].ravel().astype(np.float64)
                self.assertAlmostEqual(stats[b]["mean"], float(px.mean()), places=6)
                self.assertAlmostEqual(stats[b]["std"], float(px.std(ddof=0)), places=6)

    def test_normalize_guards_against_zero_std(self) -> None:
        bands = ["B2", "B3"]
        stats = {"B2": {"mean": 0.2, "std": 0.0}, "B3": {"mean": 0.4, "std": 0.1}}
        chip = np.full((2, 8, 8), 0.5, dtype=np.float32)
        out = normalize(chip, stats, bands)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[0], 0.3, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out[1], 1.0, rtol=1e-6, atol=1e-6)

    def test_prithvi_hls_stats_and_disk_norm_stats_sync(self) -> None:
        hls = get_prithvi_hls_stats()
        self.assertEqual(list(hls.keys()), ["B2", "B3", "B4", "B8A", "B11", "B12"])
        self.assertEqual(hls, PRITHVI_HLS_NORM_STATS)
        for band, vals in hls.items():
            self.assertGreater(vals["std"], 0.0, f"Invalid std for {band}")

        stats_hls, hash_hls = resolve_norm_stats("pretrain_hls")
        self.assertEqual(stats_hls, PRITHVI_HLS_NORM_STATS)
        self.assertTrue(hash_hls.startswith("ac81b93c8863"))

        stats_target, hash_target = resolve_norm_stats("target_welford")
        self.assertEqual(len(hash_target), 64)
        p_target = REPO_ROOT / "data/splits/norm_stats.json"
        if p_target.exists():
            self.assertEqual(hash_target, hashlib.sha256(p_target.read_bytes()).hexdigest())
        self.assertEqual(sorted(stats_target.keys()), sorted(PRITHVI_HLS_NORM_STATS.keys()))

        for fname in ("norm_stats.json", "norm_stats_source.json"):
            p_splits = REPO_ROOT / "data/splits" / fname
            p_proc = REPO_ROOT / "data/processed" / fname
            if p_splits.exists() and p_proc.exists():
                self.assertEqual(
                    hashlib.sha256(p_splits.read_bytes()).hexdigest(),
                    hashlib.sha256(p_proc.read_bytes()).hexdigest(),
                    f"Splits and processed copies of {fname} diverged!",
                )


class TestAblationAndInspection(unittest.TestCase):
    """Validate zero-train Source U-Net normalization and chip boundary audit utilities."""

    def test_ablation_normalize_chip_conditions(self) -> None:
        raw = np.ones((6, 16, 16), dtype=np.float32) * 0.5
        raw[:, :8, :] = 0.25
        means = np.full(6, 0.2, dtype=np.float32)
        stds = np.full(6, 0.1, dtype=np.float32)

        self.assertEqual(len(ABLATION_CONDITIONS), 4)
        out_std = _normalize_chip(raw, means, stds, per_chip=False, zero_blue=False)
        np.testing.assert_allclose(out_std[:, 8:, :], 3.0, atol=1e-5)
        np.testing.assert_allclose(out_std[:, :8, :], 0.5, atol=1e-5)

        out_no_blue = _normalize_chip(raw, means, stds, per_chip=False, zero_blue=True)
        np.testing.assert_array_equal(out_no_blue[0], np.zeros((16, 16), dtype=np.float32))
        np.testing.assert_allclose(out_no_blue[1:], out_std[1:], atol=1e-6)

        out_chip = _normalize_chip(raw, None, None, per_chip=True, zero_blue=False)
        for ch in range(6):
            self.assertAlmostEqual(float(out_chip[ch].mean()), 0.0, places=5)
            self.assertAlmostEqual(float(out_chip[ch].std()), 1.0, places=5)

    def test_exact_source_train_stats_recomputation(self) -> None:
        manifest_path = REPO_ROOT / "data/processed/chips/manifest.json"
        src_log_path = REPO_ROOT / "experiments/logs/unet_source_results.json"
        if not (manifest_path.exists() and src_log_path.exists()):
            self.skipTest("Manifest or unet_source_results.json not present.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        src_log = json.loads(src_log_path.read_text(encoding="utf-8"))
        selected = set(src_log.get("selected_train_site_ids", []))
        src_paths = [REPO_ROOT / c["img_path"].replace("\\", "/") for c in manifest if c.get("split") == "source" and c.get("site_id") in selected]
        if not src_paths or not all(p.exists() for p in src_paths):
            self.skipTest("Raw source .npy chips not present on disk (run prepare_dataset.py).")
        exact = compute_exact_source_train_stats(manifest, src_log)
        self.assertIsNotNone(exact)
        self.assertEqual(list(exact.keys()), ["B2", "B3", "B4", "B8A", "B11", "B12"])
        for b in exact:
            self.assertGreater(exact[b]["mean"], 0.0)
            self.assertLess(exact[b]["mean"], 1.0)
            self.assertGreater(exact[b]["std"], 1e-3)

    def test_source_welford_recovery_from_unet_source_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chips_dir = tmp / "data/processed/chips"
            proc_dir = tmp / "data/processed"
            logs_dir = tmp / "experiments/logs"
            ckpt_dir = tmp / "experiments/checkpoints/unet_source"
            chips_dir.mkdir(parents=True)
            logs_dir.mkdir(parents=True)
            ckpt_dir.mkdir(parents=True)

            tr_img = np.full((6, 8, 8), 0.2, dtype=np.float32)
            tr_img[0, 0, 0] = 0.25  # non-zero within-chip variance
            va_img = np.full((6, 8, 8), 0.8, dtype=np.float32)
            tr_p = chips_dir / "tr.npy"
            va_p = chips_dir / "va.npy"
            np.save(tr_p, tr_img)
            np.save(va_p, va_img)

            manifest = [
                {"chip_id": "c_tr", "site_id": "site_tr", "split": "source", "img_path": "data/processed/chips/tr.npy"},
                {"chip_id": "c_va", "site_id": "site_va", "split": "source", "img_path": "data/processed/chips/va.npy"},
            ]
            manifest_p = chips_dir / "manifest.json"
            manifest_p.write_text(json.dumps(manifest), encoding="utf-8")
            m_hash = hashlib.sha256(manifest_p.read_bytes()).hexdigest()

            # Simulate resumed Colab state: only 100%-source data/processed/norm_stats_source.json exists on disk.
            stale_full = {b: {"mean": 0.5, "std": 0.3} for b in ["B2", "B3", "B4", "B8A", "B11", "B12"]}
            save_stats(stale_full, str(proc_dir / "norm_stats_source.json"))

            src_log_p = logs_dir / "unet_source_results.json"
            src_log_p.write_text(
                json.dumps({"dataset_manifest_hash": m_hash, "selected_train_site_ids": ["site_tr"]}),
                encoding="utf-8",
            )

            # Read-only resolve must recover ~0.2 stats immediately without trusting stale 0.5 file.
            resolved, _ = resolve_norm_stats("source_welford", base_dir=tmp)
            self.assertAlmostEqual(resolved["B4"]["mean"], 0.2, places=6)

            # Sync must reconcile splits, processed, and checkpoint copies identically.
            synced = sync_source_train_norm_stats(base_dir=tmp)
            self.assertIsNotNone(synced)
            p_splits = tmp / "data/splits/norm_stats_source.json"
            p_proc = proc_dir / "norm_stats_source.json"
            p_ckpt = ckpt_dir / "norm_stats_source.json"
            self.assertTrue(p_splits.exists() and p_ckpt.exists())
            h_splits = hashlib.sha256(p_splits.read_bytes()).hexdigest()
            self.assertEqual(h_splits, hashlib.sha256(p_proc.read_bytes()).hexdigest())
            self.assertEqual(h_splits, hashlib.sha256(p_ckpt.read_bytes()).hexdigest())
            self.assertAlmostEqual(load_stats(str(p_splits))["B4"]["mean"], 0.2, places=6)

            # Mismatched manifest hash must safely no-op without mutating disk stats.
            p_ckpt.unlink()
            src_log_p.write_text(
                json.dumps({"dataset_manifest_hash": "0" * 64, "selected_train_site_ids": ["site_tr"]}),
                encoding="utf-8",
            )
            self.assertIsNone(sync_source_train_norm_stats(base_dir=tmp))
            self.assertFalse(p_ckpt.exists())

    def test_robust_scale_and_boundary_audit(self) -> None:
        const = np.full((8, 8, 3), 0.3, dtype=np.float32)
        const[0, 0, 0] = np.nan
        scaled = robust_scale(const)
        self.assertTrue(np.isfinite(scaled).all())
        self.assertGreaterEqual(float(scaled.min()), 0.0)
        self.assertLessEqual(float(scaled.max()), 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = np.full((6, 32, 32), 0.25, dtype=np.float32)
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:24, 8:24] = 1
            p_img = tmp / "s1_img.npy"
            p_mask = tmp / "s1_mask.npy"
            np.save(p_img, img)
            np.save(p_mask, mask)

            entries = [{"chip_id": "c1", "site_id": "s1", "split": "test", "img_path": str(p_img), "mask_path": str(p_mask)}]
            out_json = tmp / "boundary.json"
            summary = run_boundary_audit(entries, out_json)

            self.assertTrue(out_json.exists())
            self.assertTrue(summary["all_finite"])
            self.assertAlmostEqual(summary["min_valid_ratio"], 1.0, places=6)
            self.assertGreater(summary["mean_chip_iou_1px_erosion"], 0.5)
            self.assertGreater(summary["mean_chip_iou_1px_dilation"], 0.5)

    @unittest.skipUnless(HAS_TORCH and HAS_RASTERIO, "torch/rasterio required for ChipDataset")
    def test_chip_dataset_band_reordering_and_determinism(self) -> None:
        from src.data.chips import ChipDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = np.zeros((6, 16, 16), dtype=np.float32)
            for idx in range(6):
                img[idx] = float(idx + 1) * 0.1
            mask = np.zeros((16, 16), dtype=np.uint8)
            mask[2:6, 2:6] = 1
            p_img, p_mask = tmp / "x_img.npy", tmp / "x_mask.npy"
            np.save(p_img, img)
            np.save(p_mask, mask)

            stats = {b: {"mean": 0.0, "std": 1.0} for b in ["B2", "B3", "B4", "B8A", "B11", "B12"]}
            ds = ChipDataset([{"site_id": "s1", "img_path": str(p_img), "mask_path": str(p_mask)}], norm_stats=stats, band_names=["B4", "B3", "B2"], augment=False)
            x, y = ds[0]
            self.assertEqual(tuple(x.shape), (3, 16, 16))
            self.assertEqual(tuple(y.shape), (1, 16, 16))
            # B4 is channel 2 (0.3), B3 is channel 1 (0.2), B2 is channel 0 (0.1)
            np.testing.assert_allclose(x[:, 0, 0].numpy(), [0.3, 0.2, 0.1], atol=1e-6)

    @unittest.skipUnless(HAS_TORCH and HAS_RASTERIO, "torch/rasterio required for chips.compute_normalization_stats_from_chips")
    def test_chips_compute_norm_stats_filters_nodata(self) -> None:
        from src.data.chips import compute_normalization_stats_from_chips

        bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chip1 = rng.uniform(0.05, 0.6, size=(6, 16, 16)).astype(np.float32)
            chip1[0, 0, :] = 0.0  # nodata zero filter check
            p_img = tmp / "c1_img.npy"
            np.save(p_img, chip1)
            stats = compute_normalization_stats_from_chips([str(p_img)], bands)
            for idx, b in enumerate(bands):
                px = chip1[idx].ravel().astype(np.float64)
                valid = px[np.isfinite(px) & (px > 1e-6)]
                self.assertAlmostEqual(stats[b]["mean"], float(valid.mean()), places=6)
                self.assertAlmostEqual(stats[b]["std"], float(valid.std(ddof=0)), places=6)

    def test_compute_band_spatial_stats_detects_flat_bands(self) -> None:
        rng = np.random.default_rng(2026)
        valid_chip = rng.uniform(0.05, 0.45, size=(6, 32, 32)).astype(np.float32)
        st_ok = compute_band_spatial_stats(valid_chip, min_std=1e-4)
        self.assertTrue(st_ok["all_bands_spatially_valid"])
        self.assertEqual(st_ok["flat_bands"], [])

        flat_chip = valid_chip.copy()
        flat_chip[3:, :, :] = 0.22  # Flatten B8A, B11, B12
        st_bad = compute_band_spatial_stats(flat_chip, min_std=1e-4)
        self.assertFalse(st_bad["all_bands_spatially_valid"])
        self.assertEqual(st_bad["flat_bands"], ["B8A", "B11", "B12"])

    def test_gee_pipeline_resamples_20m_before_median(self) -> None:
        gee_src = (REPO_ROOT / "src/data/gee_pipeline.py").read_text(encoding="utf-8")
        tree = ast.parse(gee_src)
        fn = next(
            (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_s2_composite"),
            None,
        )
        self.assertIsNotNone(fn)
        arg_names = [a.arg for a in fn.args.args]
        self.assertIn("resample_20m", arg_names)
        fn_segment = "\n".join(gee_src.splitlines()[fn.lineno - 1 : fn.end_lineno])
        resamp_pos = fn_segment.find('.resample("bilinear")')
        median_pos = fn_segment.find("collection.median()")
        self.assertGreater(resamp_pos, -1)
        self.assertGreater(median_pos, -1)
        self.assertLess(resamp_pos, median_pos)
        self.assertNotIn("median().resample", fn_segment.replace(" ", ""))

    def test_curate_test_labels_reconcile_annotations(self) -> None:
        from src.data.curate_test_labels import reconcile_annotations

        def _poly(uid: str, x0: float, y0: float, x1: float, y1: float) -> dict:
            return {
                "type": "Feature",
                "properties": {"unique_id": uid},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
                },
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pa = tmp / "ann_a.geojson"
            pb = tmp / "ann_b.geojson"
            out_g = tmp / "curated.geojson"
            out_a = tmp / "audit.json"
            pa.write_text(json.dumps({
                "type": "FeatureCollection",
                "features": [_poly("match_1", 0.0, 0.0, 1.0, 1.0), _poly("low_1", 0.0, 0.0, 1.0, 1.0)],
            }), encoding="utf-8")
            pb.write_text(json.dumps({
                "type": "FeatureCollection",
                "features": [_poly("match_1", 0.0, 0.0, 1.0, 1.0), _poly("low_1", 2.0, 2.0, 3.0, 3.0)],
            }), encoding="utf-8")
            audit = reconcile_annotations(pa, pb, output_geojson=out_g, audit_json=out_a, iou_threshold=0.75)
            self.assertEqual(audit["n_unique_sites"], 2)
            self.assertAlmostEqual(audit["mean_inter_annotator_iou"], 0.5, places=4)
            self.assertEqual(audit["low_agreement_site_ids"], ["low_1"])
            self.assertTrue(out_g.exists() and out_a.exists())


if __name__ == "__main__":
    unittest.main()

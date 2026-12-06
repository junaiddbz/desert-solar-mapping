"""Reproducibility unit tests for seeding, subsetting, logging, and hash determinism."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.models.spectral_baseline import (
    SpectralThresholdDetector,
    normalize_chips_for_baseline,
)
from src.utils.logging_utils import (
    ExperimentLogger,
    extract_hf_snapshot_commit,
    log_to_csv,
    sha256_file,
)
from src.utils.seed_utils import (
    build_nested_subsets,
    filter_manifest_by_sites,
    get_label_sweep_subsets,
    select_balanced_negative_chips,
    set_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class TestSeedAndSubsets(unittest.TestCase):
    """Verify deterministic seeding and strict nested site-budget construction."""

    def test_set_seed_resets_python_and_numpy_rngs(self) -> None:
        set_seed(1234)
        self.assertEqual(os.environ.get("PYTHONHASHSEED"), "1234")
        self.assertEqual(os.environ.get("CUBLAS_WORKSPACE_CONFIG"), ":4096:8")
        py_seq_a = [random.random() for _ in range(5)]
        np_seq_a = np.random.random(5).tolist()

        # Mutate RNG state, then re-seed
        _ = [random.random() for _ in range(25)]
        _ = np.random.random(25)
        set_seed(1234)
        py_seq_b = [random.random() for _ in range(5)]
        np_seq_b = np.random.random(5).tolist()

        self.assertEqual(py_seq_a, py_seq_b)
        self.assertEqual(np_seq_a, np_seq_b)

    def test_build_nested_subsets_strict_nesting_and_order_invariance(self) -> None:
        sites_sorted = [f"site_{i:03d}" for i in range(40)]
        rng = np.random.default_rng(99)
        sites_shuffled = rng.permutation(sites_sorted).tolist()

        counts = [5, 15, 25, 40]
        res_sorted = build_nested_subsets(sites_sorted, counts, seed=42)
        res_shuffled = build_nested_subsets(sites_shuffled, counts, seed=42)

        self.assertEqual(res_sorted, res_shuffled)
        for c in counts:
            self.assertEqual(len(res_sorted[c]), c)
            self.assertEqual(res_sorted[c], sorted(res_sorted[c]))

        self.assertTrue(set(res_sorted[5]).issubset(set(res_sorted[15])))
        self.assertTrue(set(res_sorted[15]).issubset(set(res_sorted[25])))
        self.assertTrue(set(res_sorted[25]).issubset(set(res_sorted[40])))

    def test_build_nested_subsets_rejects_invalid_counts(self) -> None:
        sites = ["a", "b", "c"]
        with self.assertRaises(ValueError):
            build_nested_subsets(sites, [4], seed=0)
        with self.assertRaises(ValueError):
            build_nested_subsets(sites, [-1], seed=0)

    def test_get_label_sweep_subsets_matches_individual_calls(self) -> None:
        sites = [f"s_{i:02d}" for i in range(30)]
        sweep = get_label_sweep_subsets(sites, [5, 20, "all"], [42, 7])
        self.assertEqual(set(sweep.keys()), {42, 7})
        for s in (42, 7):
            direct = build_nested_subsets(sites, [5, 20], seed=s)
            self.assertEqual(sweep[s][5], direct[5])
            self.assertEqual(sweep[s][20], direct[20])
            self.assertEqual(sweep[s]["all"], sorted(sites))
            self.assertTrue(set(sweep[s][5]).issubset(set(sweep[s][20])))

    def test_filter_manifest_by_sites_matches_raw_and_prefixed_ids(self) -> None:
        manifest = [
            {"chip_id": "c1", "site_id": "train_100"},
            {"chip_id": "c2", "site_id": "101"},
            {"chip_id": "c3", "site_id": "train_102"},
        ]
        filtered = filter_manifest_by_sites(manifest, {"100", "101"})
        self.assertEqual([c["chip_id"] for c in filtered], ["c1", "c2"])

    def test_select_balanced_negative_chips_deterministic_and_bounded(self) -> None:
        train_manifest = [
            {"chip_id": f"pos_{i}", "site_id": f"train_{i}", "is_positive": True}
            for i in range(5)
        ] + [
            {"chip_id": f"neg_{i:02d}", "site_id": f"train_neg_{i:02d}", "is_positive": False}
            for i in range(20)
        ]
        # Base 5-site subset includes 5 positives and 0 negatives
        unbal = select_balanced_negative_chips(train_manifest, {"0", "1", "2"}, n_neg_target=0, seed=42)
        self.assertEqual(len(unbal), 3)

        bal_a = select_balanced_negative_chips(train_manifest, {"0", "1", "2"}, n_neg_target=6, seed=42)
        bal_b = select_balanced_negative_chips(train_manifest, {"0", "1", "2"}, n_neg_target=6, seed=42)
        self.assertEqual(bal_a, bal_b)
        self.assertEqual(sum(1 for c in bal_a if c["is_positive"]), 3)
        self.assertEqual(sum(1 for c in bal_a if not c["is_positive"]), 6)

        # Already satisfies negative quota -> no extras appended
        already = select_balanced_negative_chips(train_manifest, {"0", "neg_00", "neg_01"}, n_neg_target=2, seed=42)
        self.assertEqual(sum(1 for c in already if not c["is_positive"]), 2)

    def test_logged_selected_site_ids_reproduce_from_manifest(self) -> None:
        manifest_path = REPO_ROOT / "data/processed/chips/manifest.json"
        adapt_path = REPO_ROOT / "experiments/logs/adaptation_results.json"
        sweep_path = REPO_ROOT / "experiments/logs/unet_target_sweep_results.json"
        if not (manifest_path.exists() and adapt_path.exists() and sweep_path.exists()):
            self.skipTest("Benchmark manifest or experiment logs not present.")

        import hashlib
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        all_train_sites = sorted({
            c["site_id"].split("_")[-1] if "_" in c["site_id"] else c["site_id"]
            for c in manifest
            if c.get("split") == "train" and c.get("is_positive", True)
        })

        adapt_runs = json.loads(adapt_path.read_text(encoding="utf-8"))
        if adapt_runs and adapt_runs[0].get("dataset_manifest_hash") != manifest_hash:
            self.skipTest("Experiment logs belong to a prior dataset manifest; retrain to certify current manifest.")
        for row in adapt_runs:
            sc = row["site_count"]
            if isinstance(sc, int):
                expected = build_nested_subsets(all_train_sites, [sc], seed=int(row["seed"]))[sc]
                self.assertEqual(sorted(row["selected_site_ids"]), expected)

        unet_runs = json.loads(sweep_path.read_text(encoding="utf-8"))
        for row in unet_runs:
            sc = row["site_count"]
            if isinstance(sc, int):
                expected = {f"train_{sid}" for sid in build_nested_subsets(all_train_sites, [sc], seed=int(row["seed"]))[sc]}
                self.assertEqual(set(row["selected_train_site_ids"]), expected)


class TestLoggingAndStaticReproducibility(unittest.TestCase):
    """Verify SHA-256 hashing, CSV logging, and absence of unseeded hash() calls."""

    def test_sha256_and_csv_logger_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sample = tmp / "blob.bin"
            sample.write_bytes(b"reproducible-benchmark-payload")
            digest1 = sha256_file(sample)
            digest2 = sha256_file(sample, chunk_size=4)
            self.assertEqual(digest1, digest2)
            self.assertEqual(len(digest1), 64)

            logger_csv = tmp / "logger_metrics.csv"
            logger = ExperimentLogger("proj", "run1", {"seed": 42}, use_wandb=False, csv_path=str(logger_csv))
            logger.log({"epoch": 1, "iou": 0.41}, step=1)
            logger.log({"epoch": 2, "iou": 0.45}, step=2)
            logger.finish()

            with logger_csv.open("r", newline="", encoding="utf-8") as fh:
                logger_rows = list(csv.DictReader(fh))
            self.assertEqual(len(logger_rows), 2)
            self.assertEqual(logger_rows[0]["run_name"], "run1")
            self.assertEqual(logger_rows[0]["step"], "1")
            self.assertEqual(logger_rows[0]["epoch"], "1")
            self.assertEqual(logger_rows[1]["epoch"], "2")

            direct_csv = tmp / "direct_metrics.csv"
            log_to_csv(str(direct_csv), {"epoch": 1, "iou": 0.41})
            log_to_csv(str(direct_csv), {"epoch": 2, "iou": 0.45})
            with direct_csv.open("r", newline="", encoding="utf-8") as fh:
                direct_rows = list(csv.DictReader(fh))
            self.assertEqual([r["epoch"] for r in direct_rows], ["1", "2"])

    def test_extract_hf_snapshot_commit(self) -> None:
        fake_path = Path("/root/.cache/huggingface/hub/models--facebook--dinov2-base/snapshots/deadbeef1234567890/model.safetensors")
        self.assertEqual(extract_hf_snapshot_commit(fake_path), "deadbeef1234567890")
        self.assertIsNone(extract_hf_snapshot_commit(Path("/root/.cache/other/model.pt")))

    def test_no_builtin_hash_or_unseeded_rng_in_source(self) -> None:
        py_files = sorted(list(REPO_ROOT.glob("*.py")) + list((REPO_ROOT / "src").glob("**/*.py")))
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotEqual(
                        node.func.id,
                        "hash",
                        f"Process-randomized builtin hash() found in {path}:{node.lineno}",
                    )

    def test_spectral_threshold_normalized_runs_without_sklearn(self) -> None:
        rng = np.random.default_rng(17)
        imgs = rng.uniform(0.25, 0.45, size=(4, 6, 32, 32)).astype(np.float32)
        masks = np.zeros((4, 32, 32), dtype=np.uint8)
        masks[:, 8:20, 8:20] = 1
        # Make panels visibly brighter and lower in SWIR after per-chip normalization
        imgs[:, :4, 8:20, 8:20] = 0.70
        imgs[:, 4:, 8:20, 8:20] = 0.08

        normed = normalize_chips_for_baseline(imgs, mode="per_chip_zscore")
        self.assertEqual(normed.shape, imgs.shape)
        self.assertAlmostEqual(float(normed[0, 0].mean()), 0.0, places=5)

        det = SpectralThresholdDetector(norm_mode="per_chip_zscore")
        params = det.fit_on_val(imgs[:2], masks[:2])
        preds = det.predict(imgs[2:])
        self.assertEqual(preds.shape, (2, 32, 32))
        self.assertGreater(params["val_iou"], 0.9)

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed in local environment")
    def test_random_forest_baseline_respects_custom_random_state(self) -> None:
        from src.models.spectral_baseline import RandomForestPixelBaseline

        rng = np.random.default_rng(7)
        imgs = rng.uniform(0.05, 0.5, size=(4, 6, 32, 32)).astype(np.float32)
        masks = np.zeros((4, 32, 32), dtype=np.uint8)
        masks[:, 8:20, 8:20] = 1

        rf_a = RandomForestPixelBaseline(n_estimators=10, max_depth=5, random_state=11)
        rf_b = RandomForestPixelBaseline(n_estimators=10, max_depth=5, random_state=11)
        rf_a.fit(imgs, masks, max_pixels=2000)
        rf_b.fit(imgs, masks, max_pixels=2000)
        np.testing.assert_allclose(rf_a.predict_proba(imgs[:1]), rf_b.predict_proba(imgs[:1]))


if __name__ == "__main__":
    unittest.main()

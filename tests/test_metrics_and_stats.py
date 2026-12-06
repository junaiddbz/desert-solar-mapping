"""Unit tests for segmentation metrics, BCa bootstrap, Holm correction, and archived predictions."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.training.evaluate import (
    _bca_interval,
    _bca_p_value,
    _holm_bonferroni,
    _pooled_boundary_tolerant_iou,
    _wilson_ci,
    boundary_quantization_sensitivity,
    compute_boundary_tolerant_iou,
    compute_f1,
    compute_iou,
    compute_metrics,
    compute_paired_comparisons_report,
    evaluate_test_suite,
    paired_site_bootstrap_diff,
    save_site_predictions_npz,
    site_bootstrap_iou,
    summarize_site_predictions_npz,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestSegmentationMetrics(unittest.TestCase):
    """Validate IoU, F1, precision/recall, boundary-tolerant IoU, and edge cases."""

    def test_exact_iou_f1_precision_recall(self) -> None:
        y_true = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.uint8)
        y_pred = np.array([[1, 0, 1], [1, 0, 0]], dtype=np.uint8)
        # TP=2, FP=1, FN=1 => IoU=2/4=0.5, F1=4/6=2/3, Prec=2/3, Rec=2/3
        m = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["iou"], 0.5, places=12)
        self.assertAlmostEqual(m["f1"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(m["precision"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(m["recall"], 2.0 / 3.0, places=12)

        zeros = np.zeros((4, 4), dtype=np.uint8)
        self.assertEqual(compute_iou(zeros, zeros), 0.0)
        self.assertEqual(compute_f1(zeros, zeros), 0.0)

    def test_boundary_tolerant_iou_recovers_1px_shifted_mask(self) -> None:
        y_true = np.zeros((16, 16), dtype=bool)
        y_pred = np.zeros((16, 16), dtype=bool)
        y_true[4:12, 4:6] = True
        y_pred[4:12, 6:8] = True  # adjacent 2px strip: 1px shift touches only half, wait shift by 1px overlaps; let's test 1px thin bar
        y_t = np.zeros((16, 16), dtype=bool)
        y_p = np.zeros((16, 16), dtype=bool)
        y_t[4:12, 5] = True
        y_p[4:12, 6] = True

        self.assertEqual(compute_iou(y_t, y_p), 0.0)
        # Every pred px lies within 1px of true and vice versa => tp_rel = 0.5*(8+8)=8, union=16 => 0.5
        self.assertAlmostEqual(compute_boundary_tolerant_iou(y_t, y_p, tolerance_px=1), 0.5, places=12)
        pooled = _pooled_boundary_tolerant_iou([{"y_true": y_t, "y_pred": y_p}], tolerance_px=1)
        self.assertAlmostEqual(pooled, 0.5, places=12)

        sens = boundary_quantization_sensitivity(y_true, radius_px=1)
        self.assertEqual(sens["n_positive_pixels"], 16)
        self.assertEqual(sens["iou_vs_eroded"], 0.0)
        self.assertLess(sens["iou_vs_dilated"], 1.0)


class TestBootstrapAndSuiteEvaluation(unittest.TestCase):
    """Validate deterministic BCa intervals, Holm correction, negative controls, and NPZ round-trips."""

    @staticmethod
    def _synthetic_site_masks(n_sites: int = 12):
        rng = np.random.default_rng(101)
        y_true, pred_a, pred_b = {}, {}, {}
        for i in range(n_sites):
            t = np.zeros((16, 16), dtype=bool)
            t[3:11, 3:11] = True
            pa = t.copy()
            pb = np.zeros((16, 16), dtype=bool)
            pb[5:13, 5:13] = True
            if rng.random() < 0.3:
                pa[3, :] = False
            y_true[f"site_{i:02d}"] = t.ravel()
            pred_a[f"site_{i:02d}"] = pa.ravel()
            pred_b[f"site_{i:02d}"] = pb.ravel()
        return y_true, pred_a, pred_b

    def test_site_bootstrap_iou_determinism_and_ci_bounds(self) -> None:
        y_true, pred_a, _ = self._synthetic_site_masks()
        r1 = site_bootstrap_iou(y_true, pred_a, n_boot=300, ci=95.0, seed=42)
        r2 = site_bootstrap_iou(y_true, pred_a, n_boot=300, ci=95.0, seed=42)
        self.assertEqual(tuple(r1), tuple(r2))
        self.assertAlmostEqual(r1.point_iou, r2.point_iou, places=12)
        self.assertLessEqual(r1.ci_lower, r1.point_iou)
        self.assertLessEqual(r1.point_iou, r1.ci_upper)
        self.assertEqual(len(r1), 3)
        self.assertAlmostEqual(r1[0], r1.boot_mean_iou, places=12)

    def test_bca_fallback_on_constant_replicates_and_holm_monotonicity(self) -> None:
        const_boot = np.full(50, 0.5)
        jack = np.full(10, 0.5)
        lo, hi, method = _bca_interval(const_boot, 0.5, jack, ci=95.0)
        self.assertEqual(method, "percentile")
        self.assertEqual((lo, hi), (0.5, 0.5))

        p_val, _ = _bca_p_value(const_boot, 0.5, jack, null_value=0.0)
        self.assertTrue(0.0 < p_val <= 1.0)

        adjusted = _holm_bonferroni([0.04, 0.001, 0.5])
        # Sorted indices: [1 (0.001*3=0.003), 0 (0.04*2=0.08), 2 (0.5*1=0.5)]
        self.assertAlmostEqual(adjusted[1], 0.003, places=12)
        self.assertAlmostEqual(adjusted[0], 0.08, places=12)
        self.assertAlmostEqual(adjusted[2], 0.5, places=12)

    def test_paired_site_bootstrap_swap_antisymmetry(self) -> None:
        y_true, pred_a, pred_b = self._synthetic_site_masks(n_sites=14)
        ab = paired_site_bootstrap_diff(y_true, pred_a, pred_b, n_boot=400, seed=42)
        ba = paired_site_bootstrap_diff(y_true, pred_b, pred_a, n_boot=400, seed=42)

        self.assertAlmostEqual(ab["point_diff"], -ba["point_diff"], places=12)
        self.assertAlmostEqual(ab["boot_mean_diff"], -ba["boot_mean_diff"], places=12)
        self.assertAlmostEqual(ab["ci_lower_percentile"], -ba["ci_upper_percentile"], places=12)
        self.assertAlmostEqual(ab["ci_upper_percentile"], -ba["ci_lower_percentile"], places=12)
        self.assertAlmostEqual(ab["p_value_percentile"], ba["p_value_percentile"], places=12)
        # BCa strict-inequality z0 can shift slightly on exact bootstrap ties; CI stays tightly aligned
        self.assertAlmostEqual(ab["ci_lower"], -ba["ci_upper"], delta=0.05)
        self.assertAlmostEqual(ab["ci_upper"], -ba["ci_lower"], delta=0.05)

    def test_evaluate_test_suite_and_npz_roundtrip(self) -> None:
        pos_true = np.zeros((16, 16), dtype=bool)
        pos_true[2:10, 2:10] = True
        neg_zero = np.zeros((16, 16), dtype=bool)
        neg_fp = np.zeros((16, 16), dtype=bool)
        neg_fp[0, :6] = True  # >= 5 min_fp_pixels -> flagged positive control

        records = [
            {"chip_id": "p1", "site_id": "s1", "region": "EG", "stratum": "positive_site", "is_positive": True, "y_true": pos_true, "y_pred": pos_true},
            {"chip_id": "p2", "site_id": "s2", "region": "DZ", "stratum": "positive_site", "is_positive": True, "y_true": pos_true, "y_pred": pos_true},
            {"chip_id": "n1", "site_id": "ns1", "region": "DZ", "stratum": "pure_negative", "is_positive": False, "y_true": neg_zero, "y_pred": neg_zero},
            {"chip_id": "n2", "site_id": "ns2", "region": "EG", "stratum": "hard_negative_adjacent", "is_positive": False, "y_true": neg_zero, "y_pred": neg_fp},
        ]
        res = evaluate_test_suite(records, n_boot=100, ci=95.0, seed=42, min_fp_pixels=5)
        self.assertEqual(res["n_test_positive_sites"], 2)
        self.assertEqual(res["n_test_negative_chips"], 2)
        self.assertEqual(res["neg_chip_fp_count"], 1)
        self.assertAlmostEqual(res["neg_chip_fp_rate"], 0.5, places=12)
        self.assertAlmostEqual(res["test_point_iou"], 1.0, places=12)
        self.assertAlmostEqual(res["test_site_mean_iou"], 1.0, places=12)
        self.assertAlmostEqual(res["test_site_median_iou"], 1.0, places=12)
        self.assertIsNotNone(res["neg_chip_fp_wilson_ci"])
        self.assertLessEqual(res["neg_chip_fp_wilson_ci"][0], 0.5)
        self.assertGreaterEqual(res["neg_chip_fp_wilson_ci"][1], 0.5)
        self.assertEqual(res["neg_fp_by_floor"]["5"]["neg_chip_fp_count"], 1)
        self.assertEqual(res["neg_fp_by_floor"]["50"]["neg_chip_fp_count"], 0)
        self.assertEqual(res["neg_fp_by_floor"]["500"]["neg_chip_fp_count"], 0)
        self.assertIsNone(_wilson_ci(0, 0))
        self.assertEqual(len(res["flagged_neg_chips"]), 1)
        self.assertEqual(res["flagged_neg_chips"][0]["chip_id"], "n2")
        self.assertIn("chip_presence_roc_auc", res)
        self.assertIn("DZ", res["test_by_region"])
        self.assertIn("EG", res["test_by_region"])

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_out = Path(tmpdir) / "preds.npz"
            save_site_predictions_npz(records, str(npz_out))
            with np.load(npz_out, allow_pickle=True) as data:
                self.assertEqual(list(data["site_ids"]), ["s1", "s2"])
                np.testing.assert_array_equal(data["true_0"], pos_true.astype(np.uint8).ravel())
                np.testing.assert_array_equal(data["pred_0"], pos_true.astype(np.uint8).ravel())
                self.assertEqual(list(data["neg_chip_ids"]), ["n1", "n2"])
                self.assertEqual(list(data["neg_pred_pixels"]), [0, 6])
            summary = summarize_site_predictions_npz(str(npz_out))
            self.assertEqual(summary["n_sites"], 2)
            self.assertAlmostEqual(summary["site_mean_iou"], 1.0, places=12)

    def test_mcnemar_control_comparison_and_roc_auc_fallback(self) -> None:
        from src.training.evaluate import _compute_roc_pr_auc, compute_control_comparison_report, mcnemar_control_comparison

        a = np.array([False] * 10 + [True] * 2)
        b = np.array([False] * 2 + [True] * 10)
        mc = mcnemar_control_comparison(a, b)
        self.assertEqual(mc["n_a_only_fp"], 0)
        self.assertEqual(mc["n_b_only_fp"], 8)
        self.assertAlmostEqual(mc["p_value_exact"], 2.0 * (0.5 ** 8), places=12)

        identical = mcnemar_control_comparison(a, a)
        self.assertEqual(identical["p_value_exact"], 1.0)

        roc, pr = _compute_roc_pr_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(roc, 1.0, places=12)
        self.assertAlmostEqual(pr, 1.0, places=12)

        with tempfile.TemporaryDirectory() as tmpdir:
            pdir = Path(tmpdir) / "sp"
            pdir.mkdir()
            np.savez_compressed(
                pdir / "dinov2_lora_20_seed42.npz",
                site_ids=np.array(["s1"]),
                true_0=np.array([1], dtype=np.uint8),
                pred_0=np.array([1], dtype=np.uint8),
                neg_chip_ids=np.array(["c0", "c1", "c2", "c3"]),
                neg_pred_pixels=np.array([0, 0, 10, 0], dtype=np.int32),
            )
            np.savez_compressed(
                pdir / "unet_target_resnet50_20_seed42.npz",
                site_ids=np.array(["s1"]),
                true_0=np.array([1], dtype=np.uint8),
                pred_0=np.array([1], dtype=np.uint8),
                neg_chip_ids=np.array(["c0", "c1", "c2", "c3"]),
                neg_pred_pixels=np.array([600, 600, 10, 0], dtype=np.int32),
            )
            out_json = Path(tmpdir) / "mc.json"
            rep = compute_control_comparison_report(str(pdir), str(out_json))
            key = "dinov2_lora_vs_unet_target_20_sites"
            self.assertIn(key, rep["comparisons"])
            self.assertEqual(rep["comparisons"][key]["summary_by_floor"]["500"]["seeds_a_lower_fpr"], "1/1")

    def test_dynamic_fig3_spectral_profiles_match_manifest(self) -> None:
        from src.visualization.plot_curves import compute_spectral_contrast_profiles

        manifest_p = REPO_ROOT / "data/processed/chips/manifest.json"
        if not manifest_p.exists():
            self.skipTest("Dataset manifest not present.")
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        sample_chips = [REPO_ROOT / c["img_path"] for c in manifest if c.get("split") in ("source", "test")]
        if not sample_chips or not all(p.exists() for p in sample_chips):
            self.skipTest("Raw .npy chip rasters not present on disk (run prepare_dataset.py).")
        prof = compute_spectral_contrast_profiles(str(manifest_p))
        exp_source = sum(1 for c in manifest if c.get("split") == "source")
        exp_eg_pos = sum(1 for c in manifest if c.get("split") == "test" and c.get("region") == "EG" and c.get("is_positive", True))
        exp_eg_neg = sum(1 for c in manifest if c.get("split") == "test" and c.get("region") == "EG" and not c.get("is_positive", True))
        self.assertEqual(prof["n_source"], exp_source)
        self.assertEqual(prof["n_eg_pos"], exp_eg_pos)
        self.assertEqual(prof["n_eg_neg"], exp_eg_neg)
        self.assertGreater(prof["n_source"], 0)
        self.assertGreater(prof["n_eg_pos"], 0)
        self.assertGreater(prof["source_panel"][0], prof["source_bg"][0])
        self.assertLess(prof["egypt_panel"][0], prof["egypt_pos_bg"][0])
        self.assertGreater(prof["egypt_neg_bg"][4], 0.45)

    def test_archived_npz_reproduces_logged_point_iou_and_paired_comparisons(self) -> None:
        site_preds_dir = REPO_ROOT / "experiments/logs/site_preds"
        paired_path = REPO_ROOT / "experiments/logs/paired_comparisons.json"
        adapt_path = REPO_ROOT / "experiments/logs/adaptation_results.json"
        manifest_path = REPO_ROOT / "data/processed/chips/manifest.json"
        if not (site_preds_dir.exists() and paired_path.exists() and adapt_path.exists() and manifest_path.exists()):
            self.skipTest("Archived predictions, manifest, or paired comparisons JSON not present.")

        import hashlib
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        adapt_runs = json.loads(adapt_path.read_text(encoding="utf-8"))
        if adapt_runs and adapt_runs[0].get("dataset_manifest_hash") != manifest_hash:
            self.skipTest("Archived adaptation_results.json belongs to a prior dataset manifest; retrain to certify current manifest.")

        # 1. Verify exact reproduction of selected run test_point_iou + BCa CI (using manifest site order)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_pos_order = []
        for c in manifest:
            if c.get("split") == "test" and bool(c.get("is_positive", True)):
                sid = str(c["site_id"])
                if sid not in manifest_pos_order:
                    manifest_pos_order.append(sid)

        adapt_runs = json.loads(adapt_path.read_text(encoding="utf-8"))
        target_row = next(r for r in adapt_runs if r["variant"] == "dinov2_lora" and r["site_count"] == "all" and r["seed"] == 42)
        npz_file = site_preds_dir / "dinov2_lora_all_seed42.npz"
        with np.load(npz_file, allow_pickle=True) as d:
            site_ids = [str(s) for s in d["site_ids"]]
            yt_map = {sid: d[f"true_{i}"].astype(bool) for i, sid in enumerate(site_ids)}
            yp_map = {sid: d[f"pred_{i}"].astype(bool) for i, sid in enumerate(site_ids)}
        y_true = {sid: yt_map[sid] for sid in manifest_pos_order}
        y_pred = {sid: yp_map[sid] for sid in manifest_pos_order}
        recomp = site_bootstrap_iou(y_true, y_pred, n_boot=int(target_row["n_boot"]), ci=float(target_row["ci_level"]), seed=42)
        self.assertAlmostEqual(recomp.point_iou, target_row["test_point_iou"], places=12)
        self.assertAlmostEqual(recomp.ci_lower, target_row["test_ci_lower"], places=12)
        self.assertAlmostEqual(recomp.ci_upper, target_row["test_ci_upper"], places=12)

        # 2. Verify exact reproduction of primary paired comparisons JSON
        disk_pc = json.loads(paired_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "paired.json"
            recomp_pc = compute_paired_comparisons_report(
                site_preds_dir=str(site_preds_dir),
                output_path=str(tmp_out),
                reference_variant=disk_pc["reference_variant"],
                n_boot=int(disk_pc["n_boot"]),
                ci=float(disk_pc["ci_level"]),
                seed=int(disk_pc["seed"]),
            )
            self.assertTrue(tmp_out.exists())

        for key, disk_c in disk_pc["comparisons"].items():
            recomp_c = recomp_pc["comparisons"][key]
            for field in ("point_diff", "ci_lower", "ci_upper", "p_value_two_sided", "p_value_holm"):
                self.assertAlmostEqual(recomp_c[field], disk_c[field], places=12, msg=f"{key}.{field} mismatch")

        for key, disk_ls in disk_pc.get("low_shot_paired_comparisons", {}).items():
            recomp_ls = recomp_pc["low_shot_paired_comparisons"][key]
            self.assertEqual(recomp_ls["sign_consistent_seeds"], disk_ls["sign_consistent_seeds"])
            for s_key, disk_ps in disk_ls["per_seed"].items():
                recomp_ps = recomp_ls["per_seed"][s_key]
                for field in ("point_diff", "ci_lower", "ci_upper", "p_value_two_sided"):
                    self.assertAlmostEqual(recomp_ps[field], disk_ps[field], places=12, msg=f"{key}.{s_key}.{field} mismatch")

    def test_spectral_baseline_normalization_controls_and_threshold(self) -> None:
        from src.models.spectral_baseline import SpectralThresholdDetector, normalize_chips_for_baseline

        chips = np.full((2, 6, 8, 8), 0.25, dtype=np.float32)
        chips[0, 0:3] = 0.22  # B2, B3, B4 -> visible albedo ~0.215 (> 0.15)
        chips[0, 3] = 0.20    # B8A -> NDVI < 0 (< 0.15)
        chips[0, 4:] = 0.10   # B11, B12 -> low SWIR (< 0.20)

        raw = normalize_chips_for_baseline(chips, mode="raw")
        np.testing.assert_array_equal(raw, chips)

        z = normalize_chips_for_baseline(chips, mode="per_chip_zscore")
        self.assertAlmostEqual(float(z[1].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(z[0].mean()), 0.0, places=5)

        fake_stats = {b: {"mean": 0.2, "std": 0.1} for b in ("B2", "B3", "B4", "B8A", "B11", "B12")}
        tw = normalize_chips_for_baseline(chips, mode="target_welford", norm_stats=fake_stats)
        self.assertAlmostEqual(float(tw[1, 0, 0, 0]), 0.5, places=5)

        det = SpectralThresholdDetector(t_albedo=0.15, t_ndvi=0.15, t_swir=0.20)
        pred_panel = det.predict(chips[0])
        pred_sand = det.predict(chips[1])
        self.assertEqual(int(pred_panel.sum()), 64)
        self.assertEqual(int(pred_sand.sum()), 0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for DiceBCELoss gradient test")
    def test_dice_bce_loss_finite_gradients(self) -> None:
        import torch
        from src.training.losses import DiceBCELoss

        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        targets = torch.randint(0, 2, (2, 1, 32, 32)).float()
        loss = DiceBCELoss()(logits, targets)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_roc_pr_auc_tie_invariance_and_area_auc(self) -> None:
        from src.training.evaluate import _compute_roc_pr_auc, evaluate_test_suite

        yt = [1, 1, 1, 0, 0, 0, 0]
        ys = [100.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0]
        roc_a, pr_a = _compute_roc_pr_auc(yt, ys)
        rev_idx = list(reversed(range(len(yt))))
        roc_b, pr_b = _compute_roc_pr_auc([yt[i] for i in rev_idx], [ys[i] for i in rev_idx])
        self.assertIsNotNone(roc_a)
        self.assertIsNotNone(pr_a)
        self.assertAlmostEqual(roc_a, roc_b, places=12)
        self.assertAlmostEqual(pr_a, pr_b, places=12)
        # Exact tie-averaged ROC-AUC: (pos=100 beats 4/4 negs; two pos=0 each beat 0/4 strictly + 3/4 tied = 1.5/4) -> (4+3)/12 = 7/12
        self.assertAlmostEqual(roc_a, 7.0 / 12.0, places=6)

        pos_true = np.ones((8, 8), dtype=bool)
        pos_pred = np.ones((8, 8), dtype=bool)
        neg_zero = np.zeros((8, 8), dtype=bool)
        records = [
            {"chip_id": "p1", "site_id": "s1", "region": "DZ", "stratum": "positive_site", "is_positive": True, "y_true": pos_true, "y_pred": pos_pred},
            {"chip_id": "n1", "site_id": "ns1", "region": "EG", "stratum": "pure_negative", "is_positive": False, "y_true": neg_zero, "y_pred": neg_zero},
        ]
        res = evaluate_test_suite(records, n_boot=50, ci=95.0, seed=42, min_fp_pixels=5)
        self.assertAlmostEqual(res["chip_area_roc_auc"], 1.0, places=12)
        self.assertAlmostEqual(res["chip_area_pr_auc"], 1.0, places=12)

    def test_paired_chip_auc_bootstrap_and_exact_wilcoxon(self) -> None:
        from src.training.evaluate import _exact_wilcoxon_signed_rank_p, paired_chip_auc_bootstrap

        self.assertAlmostEqual(_exact_wilcoxon_signed_rank_p([0.1] * 10), 2.0 * (0.5 ** 10), places=12)
        self.assertAlmostEqual(_exact_wilcoxon_signed_rank_p([0.0, 0.0]), 1.0, places=12)

        pa = np.array([[0.9, 0.8, 0.85, 0.75]])
        pb = np.array([[0.4, 0.5, 0.45, 0.35]])
        na = np.array([[0.1, 0.2, 0.15, 0.05]])
        nb = np.array([[0.3, 0.25, 0.35, 0.2]])
        res1 = paired_chip_auc_bootstrap(pa, pb, na, nb, pos_cluster_ids=["s1", "s1", "s2", "s3"], n_boot=200, seed=7)
        res2 = paired_chip_auc_bootstrap(pa, pb, na, nb, pos_cluster_ids=["s1", "s1", "s2", "s3"], n_boot=200, seed=7)
        self.assertEqual(res1["n_positive_clusters"], 3)
        self.assertGreater(res1["roc_auc_diff"]["point_diff"], 0.0)
        self.assertAlmostEqual(res1["roc_auc_diff"]["ci_lower"], res2["roc_auc_diff"]["ci_lower"], places=12)
        self.assertLessEqual(res1["roc_auc_diff"]["ci_lower"], res1["roc_auc_diff"]["ci_upper"])

    def test_compute_lowshot_auc_and_multiplicity_report_temp_roundtrip(self) -> None:
        import hashlib
        from src.training.evaluate import compute_lowshot_auc_and_multiplicity_report

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ldir = root / "logs"
            pdir = ldir / "control_site_preds"
            ep50_dir = ldir / "dinov2_20_ep50_preds"
            (ep50_dir / "final_epoch").mkdir(parents=True)
            pdir.mkdir(parents=True)

            manifest = [
                {"chip_id": "p1", "site_id": "s1", "split": "test", "is_positive": True},
                {"chip_id": "p2", "site_id": "s2", "split": "test", "is_positive": True},
                {"chip_id": "n1", "site_id": "ns1", "split": "test", "is_positive": False},
                {"chip_id": "test_55537_chip0005", "site_id": "ns2", "split": "test", "is_positive": False},
            ]
            mpath = root / "manifest.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            exp_hash = hashlib.sha256(mpath.read_bytes()).hexdigest()

            def _row(seed: int, iou: float, roc: float, fpr: float):
                return {
                    "site_count": 20,
                    "seed": seed,
                    "test_point_iou": iou,
                    "chip_presence_roc_auc": roc,
                    "chip_presence_pr_auc": roc,
                    "neg_chip_fp_rate": fpr,
                    "final_epoch_metrics": {
                        "test_point_iou": iou + 0.01,
                        "chip_presence_roc_auc": roc,
                        "chip_presence_pr_auc": roc,
                        "neg_chip_fp_rate": fpr,
                    },
                }

            seeds = [7, 42]
            (ldir / "dinov2_controls_ep30.json").write_text(json.dumps([_row(s, 0.41, 0.92, 0.05) for s in seeds]), encoding="utf-8")
            (ldir / "unet_source_ft_ep50.json").write_text(json.dumps([_row(s, 0.39, 0.87, 0.10) for s in seeds]), encoding="utf-8")
            (ldir / "unet_target_controls_ep50.json").write_text(json.dumps([_row(s, 0.34, 0.78, 0.30) for s in seeds]), encoding="utf-8")
            (ldir / "ten_seed_dinov2_20_ep50.json").write_text(json.dumps([_row(s, 0.43, 0.94, 0.04) for s in seeds]), encoding="utf-8")

            (pdir / "final_epoch").mkdir(parents=True, exist_ok=True)
            for s in seeds:
                for pat, neg_px, top5_pos, top5_neg in [
                    (pdir / f"dinov2_lora_20_seed{s}.npz", [0, 10], [0.95, 0.90], [0.10, 0.60]),
                    (pdir / f"unet_source_ft_resnet50_20_seed{s}.npz", [0, 20], [0.85, 0.80], [0.20, 0.70]),
                    (pdir / "final_epoch" / f"unet_source_ft_resnet50_20_seed{s}.npz", [0, 20], [0.84, 0.79], [0.20, 0.70]),
                    (pdir / f"unet_target_resnet50_20_seed{s}.npz", [100, 50], [0.75, 0.70], [0.60, 0.65]),
                    (pdir / "final_epoch" / f"unet_target_resnet50_20_seed{s}.npz", [100, 0], [0.74, 0.71], [0.60, 0.15]),
                    (ep50_dir / f"dinov2_lora_20_seed{s}.npz", [0, 0], [0.96, 0.92], [0.05, 0.15]),
                    (ep50_dir / "final_epoch" / f"dinov2_lora_20_seed{s}.npz", [0, 0], [0.96, 0.92], [0.05, 0.15]),
                ]:
                    np.savez_compressed(
                        pat,
                        pos_chip_ids=np.array(["p1", "p2"]),
                        neg_chip_ids=np.array(["n1", "test_55537_chip0005"]),
                        pos_pred_pixels=np.array([200, 150], dtype=np.int32),
                        neg_pred_pixels=np.array(neg_px, dtype=np.int32),
                        pos_top5_scores=np.array(top5_pos, dtype=np.float32),
                        neg_top5_scores=np.array(top5_neg, dtype=np.float32),
                    )

            out_json = root / "auc_rep.json"
            rep = compute_lowshot_auc_and_multiplicity_report(
                logs_dir=str(ldir),
                site_preds_dir=str(pdir),
                manifest_path=str(mpath),
                output_path=str(out_json),
                n_boot=20,
                seed=42,
            )
            self.assertEqual(rep["dataset_manifest_hash"], exp_hash)
            self.assertEqual(rep["site_preds_dir"], str(pdir))
            self.assertIn("dinov2_lora_20_10s_ep50", rep["ten_seed_20_site_summary"])
            self.assertIn("top5_vs_unet_source_ft_20_10s", rep["chip_bootstrap_auc_diffs"])
            self.assertIn("dinov2_ep50_best_val_vs_unet_target", rep["ep50_control_mcnemar"])
            fin_cmp = rep["ep50_control_mcnemar"]["dinov2_ep50_final_ep_vs_unet_target"]
            self.assertEqual(fin_cmp["comparison_protocol"], "final_epoch_vs_final_epoch")
            self.assertAlmostEqual(fin_cmp["mean_fpr_b"], 0.50, places=6)

    def test_ablate_source_unet_val_summary_and_stats_arrays(self) -> None:
        from src.training.ablate_source_unet import _extract_val_summary, _stats_to_arrays

        stats = {
            b: {"mean": float(i + 1), "std": 0.0 if i == 0 else float(i * 0.5)}
            for i, b in enumerate(["B2", "B3", "B4", "B8A", "B11", "B12"])
        }
        means, stds = _stats_to_arrays(stats)
        self.assertEqual(means.tolist(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertAlmostEqual(float(stds[0]), 1.0, places=6)
        self.assertAlmostEqual(float(stds[1]), 0.5, places=6)

        val_eval = evaluate_test_suite(
            [
                {
                    "chip_id": "v1",
                    "site_id": "s1",
                    "region": "MA",
                    "stratum": "positive_site",
                    "is_positive": True,
                    "y_true": np.array([[1, 1], [0, 0]], dtype=bool),
                    "y_pred": np.array([[1, 0], [0, 0]], dtype=bool),
                    "y_prob": np.array([[0.9, 0.2], [0.1, 0.1]], dtype=np.float32),
                },
                {
                    "chip_id": "vn1",
                    "site_id": "sn1",
                    "region": "MA",
                    "stratum": "empty_desert",
                    "is_positive": False,
                    "y_true": np.zeros((4, 4), dtype=bool),
                    "y_pred": np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=bool),
                    "y_prob": np.full((4, 4), 0.8, dtype=np.float32),
                },
            ],
            n_boot=20,
            seed=42,
        )
        summary = _extract_val_summary(val_eval)
        self.assertEqual(summary["n_val_chips"], 2)
        self.assertEqual(summary["n_val_positive_chips"], 1)
        self.assertEqual(summary["n_val_negative_chips"], 1)
        self.assertAlmostEqual(summary["val_pos_pooled_iou"], 0.5, places=6)
        self.assertAlmostEqual(summary["val_all_pooled_iou"], 1.0 / 8.0, places=6)
        self.assertAlmostEqual(summary["val_neg_fpr_5px"], 1.0, places=6)
        self.assertAlmostEqual(summary["val_neg_fpr_50px"], 0.0, places=6)

    def test_pixel_ap_calibration_tost_and_save_probs(self) -> None:
        from src.training.evaluate import (
            calibrate_best_threshold,
            compute_pixel_ap,
            evaluate_at_threshold,
            save_site_predictions_npz,
            tost_paired_equivalence,
        )

        pos_true = np.zeros((16, 16), dtype=bool)
        pos_true[4:10, 4:10] = True
        pos_prob = np.full((16, 16), 0.10, dtype=np.float32)
        pos_prob[4:10, 4:10] = 0.85

        neg_true = np.zeros((16, 16), dtype=bool)
        neg_prob = np.full((16, 16), 0.05, dtype=np.float32)
        neg_prob[0:3, 0:3] = 0.56  # 9 false-alarm pixels at th=0.5, eliminated above th=0.60

        records = [
            {
                "chip_id": "p1",
                "site_id": "s1",
                "region": "EG",
                "stratum": "positive_site",
                "is_positive": True,
                "y_true": pos_true,
                "y_pred": (pos_prob > 0.5),
                "y_prob": pos_prob,
            },
            {
                "chip_id": "n1",
                "site_id": "sn1",
                "region": "EG",
                "stratum": "empty_desert",
                "is_positive": False,
                "y_true": neg_true,
                "y_pred": (neg_prob > 0.5),
                "y_prob": neg_prob,
            },
        ]
        ap = compute_pixel_ap(records)
        self.assertIsNotNone(ap)
        self.assertGreater(ap, 0.99)

        best_th, best_iou = calibrate_best_threshold(records)
        self.assertGreater(best_th, 0.56)
        self.assertAlmostEqual(best_iou, 1.0, places=6)

        eval_cal = evaluate_at_threshold(records, threshold=best_th, min_fp_pixels=5)
        self.assertAlmostEqual(eval_cal["test_point_iou"], 1.0, places=6)
        self.assertAlmostEqual(eval_cal["neg_chip_fp_rate"], 0.0, places=6)

        rng = np.random.default_rng(42)
        tight_diffs = rng.normal(loc=0.0, scale=0.015, size=10)
        eq_yes = tost_paired_equivalence(tight_diffs, margin=0.05)
        self.assertTrue(eq_yes["equivalent"])
        self.assertLess(eq_yes["p_tost"], 0.05)

        wide_diffs = np.full(10, 0.09, dtype=np.float64) + rng.normal(0.0, 0.005, size=10)
        eq_no = tost_paired_equivalence(wide_diffs, margin=0.05)
        self.assertFalse(eq_no["equivalent"])

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_out = Path(tmpdir) / "probs.npz"
            save_site_predictions_npz(records, str(npz_out), save_probs=True)
            with np.load(npz_out, allow_pickle=True) as data:
                self.assertIn("prob_0", data)
                self.assertEqual(data["prob_0"].dtype, np.float16)
                self.assertEqual(data["prob_0"].shape, (256,))

    def test_cpu_round2_audit_pure_stdlib_stats(self) -> None:
        from src.training.cpu_statistical_audits import (
            cluster_fpr_bootstrap,
            spearman_exact,
            student_t_cdf,
            tost_pure,
        )

        # Student-t CDF symmetry & known two-sided critical point (df=9, 95% two-sided ~ 2.2622)
        self.assertAlmostEqual(student_t_cdf(0.0, 9), 0.5, places=12)
        self.assertAlmostEqual(1.0 - student_t_cdf(2.262157, 9), 0.025, places=4)

        t_res = tost_pure([0.01, -0.005, 0.012, -0.008, 0.004, 0.002, -0.003, 0.006, 0.001, -0.002], margin=0.05)
        self.assertTrue(t_res["equivalent"])
        self.assertLess(t_res["p_tost"], 0.01)

        sp = spearman_exact([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertAlmostEqual(sp["rho"], 1.0, places=12)
        self.assertAlmostEqual(sp["p_exact_two_sided"], 2.0 / 120.0, places=8)

        cf = cluster_fpr_bootstrap([(8, 8), (0, 8), (4, 8), (0, 8)], n_boot=500, seed=42)
        self.assertAlmostEqual(cf["fpr"], 12.0 / 32.0, places=12)
        self.assertGreater(cf["design_effect"], 1.5)
        self.assertLessEqual(cf["cluster_boot_ci_95"][0], cf["fpr"])
        self.assertGreaterEqual(cf["cluster_boot_ci_95"][1], cf["fpr"])

    def test_control_adjudication_lock_and_audit_sync(self) -> None:
        import hashlib
        import json

        root = Path(__file__).resolve().parents[1]
        lock = json.loads((root / "data/splits/control_adjudication_v2.json").read_text(encoding="utf-8"))
        manifest = json.loads((root / "data/processed/chips/manifest.json").read_text(encoding="utf-8"))
        audits = json.loads((root / "experiments/logs/cpu_supplemental_audits.json").read_text(encoding="utf-8"))

        self.assertEqual(
            lock["base_manifest_sha256"],
            "ee8a3c5df4b7f392f2166e231e45969e1fb997659a0913868896c89c405b4935",
        )
        den = lock["denominators"]
        self.assertEqual(den["pos_test_sites"]["count"], 39)
        self.assertEqual(den["unfiltered_210"]["count"], 210)
        self.assertEqual(den["primary_clean_209"]["count"], 209)
        self.assertEqual(den["strict_clean_208"]["count"], 208)
        self.assertEqual(den["confirmed_barren_94"]["count"], 94)
        self.assertEqual(den["confirmed_pure_anthro_56"]["count"], 56)
        self.assertEqual(den["adjacent_hard_negatives_60"]["count"], 60)
        self.assertEqual(den["primary_clean_209"]["excluded"], ["test_30042_chip0001"])
        self.assertEqual(
            den["strict_clean_208"]["excluded"],
            ["test_30042_chip0001", "test_55537_chip0005"],
        )

        def _sha_list(items: list[str]) -> str:
            return hashlib.sha256(json.dumps(sorted(items), ensure_ascii=True).encode("utf-8")).hexdigest()

        neg_man = [c for c in manifest if c.get("split") == "test" and not c.get("is_positive")]
        barren_ids = {c["chip_id"] for c in neg_man if c.get("stratum") in {"quartz_sand_dunes", "rocky_hamada", "salt_flats_sabkha"}}
        anthro_ids = {c["chip_id"] for c in neg_man if c.get("stratum") in {"desert_agriculture", "arid_settlements_roads"}}
        adj_ids = {c["chip_id"] for c in neg_man if c.get("stratum") == "hard_negative_adjacent"}
        self.assertTrue(barren_ids.isdisjoint(anthro_ids))
        self.assertTrue(barren_ids.isdisjoint(adj_ids))
        self.assertTrue(anthro_ids.isdisjoint(adj_ids))
        self.assertIn("test_55537_chip0005", adj_ids)
        self.assertIn("test_8120_chip0003", adj_ids)
        self.assertNotIn("test_55537_chip0005", barren_ids)
        self.assertNotIn("test_8120_chip0003", barren_ids)
        self.assertEqual(den["confirmed_barren_94"]["sha256"], _sha_list(list(barren_ids)))
        self.assertEqual(den["confirmed_pure_anthro_56"]["sha256"], _sha_list(list(anthro_ids)))
        self.assertEqual(den["adjacent_hard_negatives_60"]["sha256"], _sha_list(list(adj_ids)))
        all_neg = {c["chip_id"] for c in neg_man}
        self.assertEqual(den["primary_clean_209"]["sha256"], _sha_list(list(all_neg - {"test_30042_chip0001"})))
        self.assertEqual(den["strict_clean_208"]["sha256"], _sha_list(list(all_neg - {"test_30042_chip0001", "test_55537_chip0005"})))

        ff20 = audits["fixed_final_fpr_ratios"]["20_sites_10s"]
        self.assertAlmostEqual(ff20["dinov2_30_fin_fpr5"], 0.04523809523809524, places=10)
        self.assertAlmostEqual(ff20["ratios_target_over_dinov2"]["ep30_const"], 4.757894736842105, places=10)
        ep80 = audits["control_audit_clean_and_clustered"]["dinov2_20_ep80_10s"]
        self.assertAlmostEqual(ep80["best_val_fpr5_clean_209_excl_55537"], 102.0 / 2090.0, places=10)
        self.assertAlmostEqual(ep80["best_val_fpr5_clean_209_excl_30042"], 98.0 / 2090.0, places=10)
        self.assertAlmostEqual(ep80["best_val_fpr5_pure_150"], 49.0 / 1500.0, places=10)
        self.assertAlmostEqual(ep80["best_val_fpr5_pure_barren_94"], 30.0 / 940.0, places=10)
        self.assertAlmostEqual(ep80["best_val_fpr5_pure_anthro_56"], 19.0 / 560.0, places=10)
        self.assertIn("test_8120_chip0003", audits["anomaly_chips_flagged_details"])

        ff_grid = audits["fixed_final_master_grid"]
        self.assertAlmostEqual(ff_grid["dinov2_lora_all"]["fin_point_iou"], 0.6393, places=3)
        self.assertAlmostEqual(ff_grid["dinov2_lora_all"]["fin_site_mean_iou"], 0.4741, places=3)
        self.assertEqual(ff_grid["dinov2_lora_all"]["fin_fp_tot"], 10)
        self.assertEqual(ff_grid["dinov2_lora_all"]["fin_n_neg_tot"], 630)
        self.assertAlmostEqual(ff_grid["ten_seed_sft_20_ep50_cos"]["fin_pixel_ap"], 0.878166, places=4)
        self.assertAlmostEqual(audits["zero_step_full_metrics"]["norm_target_welford"]["all_pixel_ap"], 0.825222, places=4)
        self.assertAlmostEqual(audits["ten_seed_paired_suite"]["dinov2_80_const_vs_sft_50_cos"]["fin_pixel_ap"]["p_wilcoxon_exact"], 0.001953125, places=9)

    def test_colab_drive_audits_synthetic_roundtrip(self) -> None:
        import json
        from src.training.colab_drive_audits import (
            audit_morocco_val_distribution,
            build_hierarchical_arrays_from_npz_pairs,
            cluster_aware_paired_fpr_test,
            compute_test_spatial_cluster_map,
            evaluate_npz_archive_breakdown,
            hierarchical_site_seed_bootstrap,
            summarize_paired_npz_groups,
        )

        # 1. Hierarchical bootstrap (Clusters x Seeds)
        ia = np.array([[80, 90, 85], [70, 75, 72], [60, 65, 62], [85, 88, 86]], dtype=np.float64)
        ua = np.full_like(ia, 100.0)
        ib = ia - 20.0
        ub = ua
        hb = hierarchical_site_seed_bootstrap(ia, ua, ib, ub, n_boot=300, seed=42)
        self.assertAlmostEqual(hb["point_pooled_diff"], 0.2, places=6)
        self.assertGreater(hb["pooled_pct_ci_95"][0], 0.1)
        self.assertAlmostEqual(hb["pooled_p_two_sided"], 2.0 / 301.0, places=6)
        self.assertGreater(hb["pooled_p_two_sided"], 0.0)
        self.assertAlmostEqual(hb["p_two_sided_floor"], 2.0 / 301.0, places=6)

        # Exact tie -> hierarchical_site_seed_bootstrap p-value must remain 1.0
        hb_tie = hierarchical_site_seed_bootstrap(ia, ua, ia, ua, n_boot=300, seed=42)
        self.assertEqual(hb_tie["pooled_p_two_sided"], 1.0)
        self.assertEqual(hb_tie["site_mean_p_two_sided"], 1.0)

        # 2. Cluster-aware paired FPR permutation test (strong clustered effect -> p < 0.05)
        flags_a = [True] * 24 + [False] * 36
        flags_b = [False] * 60
        clusters = [f"c{i // 2}" for i in range(60)]
        c_fpr = cluster_aware_paired_fpr_test(flags_a, flags_b, clusters, n_perm=500, n_boot=300, seed=42)
        self.assertEqual(c_fpr["n_clusters"], 30)
        self.assertAlmostEqual(c_fpr["delta_fpr"], 0.4, places=10)
        self.assertLess(c_fpr["p_cluster_perm_two_sided"], 0.01)

        # 3. NPZ breakdown & Morocco val distribution on synthetic files
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            npz_a = td / "a.npz"
            npz_b = td / "b.npz"
            manifest = json.loads((root / "data/processed/chips/manifest.json").read_text(encoding="utf-8"))
            neg_ids = sorted(c["chip_id"] for c in manifest if c.get("split") == "test" and not c.get("is_positive"))[:20]
            if "test_30042_chip0001" not in neg_ids:
                neg_ids[0] = "test_30042_chip0001"
            neg_px = np.zeros(len(neg_ids), dtype=np.int64)
            neg_px[0] = 500  # test_30042_chip0001 flagged
            neg_maxp = np.linspace(0.1, 0.9, len(neg_ids), dtype=np.float32)

            sids = ["test_10916", "test_55515", "test_8109"]
            t0 = np.ones((4, 4), dtype=np.uint8)
            p0 = np.ones((4, 4), dtype=np.float32) * 0.95
            pb = np.ones((4, 4), dtype=np.float32) * 0.60
            np.savez(
                npz_a,
                site_ids=np.array(sids),
                true_0=t0, pred_0=(p0 >= 0.5), prob_0=p0,
                true_1=t0, pred_1=np.zeros((4, 4), dtype=bool), prob_1=p0 * 0.2,
                true_2=t0, pred_2=(p0 >= 0.5), prob_2=p0,
                neg_chip_ids=np.array(neg_ids),
                neg_pred_pixels=neg_px,
                neg_max_prob=neg_maxp,
            )
            np.savez(
                npz_b,
                site_ids=np.array(sids),
                true_0=t0, pred_0=(pb >= 0.8), prob_0=pb,
                true_1=t0, pred_1=(pb >= 0.8), prob_1=pb,
                true_2=t0, pred_2=(pb >= 0.8), prob_2=pb,
                neg_chip_ids=np.array(neg_ids),
                neg_pred_pixels=neg_px,
                neg_max_prob=neg_maxp,
            )
            bd = evaluate_npz_archive_breakdown(
                npz_a,
                root / "data/splits/control_adjudication_v2.json",
                root / "data/processed/chips/manifest.json",
            )
            self.assertAlmostEqual(bd["regional_breakdown"]["EG_utility"]["pooled_iou"], 1.0, places=6)
            self.assertAlmostEqual(bd["regional_breakdown"]["EG_small"]["pooled_iou"], 0.0, places=6)
            self.assertAlmostEqual(bd["regional_breakdown"]["DZ"]["pooled_iou"], 1.0, places=6)
            self.assertEqual(bd["control_denominators"]["all_210"]["fp_count"], 1)
            self.assertEqual(bd["control_denominators"]["clean_209"]["fp_count"], 0)
            self.assertIn("fpr_5pct", bd["matched_fpr_operating_points"])

            mat = build_hierarchical_arrays_from_npz_pairs([npz_a], [npz_b])
            self.assertEqual(mat[0].shape, (3, 1))

            # Synthetic Morocco val raster check
            syn_img = td / "val_0.npy"
            np.save(syn_img, np.full((6, 8, 8), 0.25, dtype=np.float32))
            syn_man = td / "syn_man.json"
            syn_man.write_text(json.dumps([{"split": "val", "img_path": "val_0.npy"}]), encoding="utf-8")
            ma_rep = audit_morocco_val_distribution(syn_man, td)
            self.assertEqual(ma_rep["status"], "verified")
            self.assertTrue(ma_rep["flat_20m_bands_detected"])

            # Real manifest spatial cluster map (39 pos sites -> 33 clusters, 210 controls -> 162 clusters)
            cinfo = compute_test_spatial_cluster_map(
                root / "data/splits/test_curated_2022.geojson",
                root / "data/processed/chips/manifest.json",
            )
            self.assertEqual(cinfo["n_pos_sites"], 39)
            self.assertEqual(cinfo["n_pos_clusters"], 33)
            self.assertEqual(cinfo["n_neg_clusters"], 162)

            pair_summary = summarize_paired_npz_groups([npz_a, npz_a], [npz_b, npz_b], cinfo, n_boot=100)
            self.assertEqual(pair_summary["n_seeds"], 2)
            self.assertIn("clean_209", pair_summary["cluster_aware_fpr_tests"])
            self.assertIn("cluster_boot_p_two_sided", pair_summary["cluster_aware_fpr_tests"]["clean_209"])
            self.assertIn("point_site39_mean_diff", pair_summary["hierarchical_clusters_x_seeds"])
            self.assertIn("pooled_mde_80pct_approx", pair_summary["hierarchical_clusters_x_seeds"])

    def test_revision5_eval_helpers_and_cluster_seed_fpr(self) -> None:
        from src.training.colab_drive_audits import cluster_seed_fpr_bootstrap
        from src.training.cpu_statistical_audits import holm_adjust_pure
        from src.training.eval_saved_checkpoints import (
            infer_bands_from_config_or_channels,
            summarize_records_clean_and_regional,
        )
        from src.training.evaluate import evaluate_test_suite, extract_final_epoch_metrics

        adj = holm_adjust_pure([0.01, 0.04, 0.03])
        self.assertEqual(adj, [0.03, 0.06, 0.06])

        self.assertEqual(infer_bands_from_config_or_channels(None, 3, "unet_source_rgb"), ("B4", "B3", "B2"))
        self.assertEqual(infer_bands_from_config_or_channels(None, 6, "unet_source"), ("B2", "B3", "B4", "B8A", "B11", "B12"))

        flags = np.array([[1, 0], [1, 0], [0, 0], [0, 0]], dtype=np.int64)
        cboot = cluster_seed_fpr_bootstrap(flags, ["c0", "c0", "c1", "c2"], n_boot=200, seed=42)
        self.assertEqual(cboot["n_clusters"], 3)
        self.assertAlmostEqual(cboot["mean_fpr"], 0.25, places=6)
        self.assertAlmostEqual(cboot["median_fpr"], 0.25, places=6)

        yt = np.zeros((16, 16), dtype=bool)
        yt[:4, :4] = True
        recs = [
            {"chip_id": "test_10916_chip0000", "site_id": "test_10916", "region": "EG", "stratum": "positive_site", "is_positive": True, "y_true": yt, "y_pred": yt, "y_prob": yt.astype(np.float32)},
            {"chip_id": "neg_a", "site_id": "s_neg_a", "region": "DZ", "stratum": "quartz_sand_dunes", "is_positive": False, "y_true": np.zeros((16, 16), dtype=bool), "y_pred": yt, "y_prob": yt.astype(np.float32)},
        ]
        ev = evaluate_test_suite(recs, n_boot=50, seed=42)
        self.assertEqual(ev["neg_total_fp_pixels"], 16)
        self.assertAlmostEqual(ev["neg_fp_area_ha"], 0.16, places=6)
        fem = extract_final_epoch_metrics(ev, epoch=50, val_iou=0.5, val_iou_key="val_iou", fin_cal_th=0.5, fin_cal_test={"test_point_iou": 1.0, "neg_chip_fp_rate": 1.0})
        self.assertIn("test_all_pooled_iou", fem)
        self.assertIn("test_all_pixel_ap", fem)
        self.assertIn("neg_fp_area_ha", fem)
        reg = summarize_records_clean_and_regional(recs)
        self.assertAlmostEqual(reg["regional_breakdown"]["EG_utility"]["pooled_iou"], 1.0, places=6)

    def test_hierarchical_bootstrap_floor_and_holm_reconciliation(self) -> None:
        from src.training.cpu_statistical_audits import apply_hierarchical_bootstrap_floor_to_drive_report

        mock_drive = {
            "hierarchical_and_cluster_fpr_pairs": {
                "c_zero": {
                    "hierarchical_clusters_x_seeds": {
                        "n_boot": 2000,
                        "pooled_p_two_sided": 0.0,
                        "site_mean_p_two_sided": 0.0,
                        "site39_mean_p_two_sided": 0.0,
                    },
                    "cluster_aware_fpr_tests": {"clean_209": {"cluster_boot_p_two_sided": 0.001}},
                },
                "c_mid": {
                    "hierarchical_clusters_x_seeds": {
                        "n_boot": 2000,
                        "pooled_p_two_sided": 0.002,
                        "site_mean_p_two_sided": 0.05,
                    },
                    "cluster_aware_fpr_tests": {"clean_209": {"cluster_boot_p_two_sided": 0.2}},
                },
            },
            "table_v_fixed_final_holm": {
                "c_zero": {"p_cl_raw": 0.0, "p_cl_holm": 0.0},
                "c_mid": {"p_cl_raw": 0.002, "p_cl_holm": 0.002},
            },
            "table_vi_holm_primary": {
                "c_zero": {"iou_p": 0.0, "iou_p_holm": 0.0, "clean209_boot_p": 0.001, "clean209_boot_p_holm": 0.002},
                "c_mid": {"iou_p": 0.002, "iou_p_holm": 0.002, "clean209_boot_p": 0.2, "clean209_boot_p_holm": 0.2},
            },
        }
        reconciled = apply_hierarchical_bootstrap_floor_to_drive_report(mock_drive)
        floor = 2.0 / 2001.0
        self.assertAlmostEqual(
            reconciled["hierarchical_and_cluster_fpr_pairs"]["c_zero"]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"],
            floor,
            places=9,
        )
        self.assertAlmostEqual(reconciled["table_v_fixed_final_holm"]["c_zero"]["p_cl_raw"], floor, places=9)
        self.assertAlmostEqual(reconciled["table_v_fixed_final_holm"]["c_zero"]["p_cl_holm"], 2.0 * floor, places=9)
        self.assertAlmostEqual(reconciled["table_v_fixed_final_holm"]["c_mid"]["p_cl_holm"], 0.002, places=9)
        self.assertAlmostEqual(reconciled["table_vi_holm_primary"]["c_zero"]["iou_p_holm"], 2.0 * floor, places=9)

    def test_summarize_external_eval_ex_oman(self) -> None:
        from src.training.cpu_statistical_audits import summarize_external_eval_ex_oman

        mock_ext = {
            "checkpoints": {
                "m_a_seed42__final__target_welford": {
                    "dir_name": "m_a_seed42",
                    "ckpt_kind": "final",
                    "norm_mode": "target_welford",
                    "arch": "unet",
                    "bands": ["B4", "B3", "B2"],
                    "test_point_iou": 0.30,
                    "test_ci_lower": 0.10,
                    "test_ci_upper": 0.50,
                    "test_all_pooled_iou": 0.30,
                    "test_all_pixel_ap": 0.60,
                    "neg_chip_fp_rate": 2.0 / 35.0,
                    "neg_fp_area_ha": 1.5,
                    "footprint_total_true_ha": 100.0,
                    "footprint_total_pred_ha": 40.0,
                    "by_country": {
                        "ISR": {"pos_iou": 0.50, "n_pos": 11, "n_neg": 9, "neg_fpr5": 1.0 / 9.0, "neg_fp_area_ha": 0.5},
                        "TUN": {"pos_iou": 0.80, "n_pos": 2, "n_neg": 5, "neg_fpr5": 0.0, "neg_fp_area_ha": 0.0},
                        "MRT": {"pos_iou": 0.60, "n_pos": 1, "n_neg": 5, "neg_fpr5": 0.0, "neg_fp_area_ha": 0.0},
                        "NAM": {"pos_iou": 0.40, "n_pos": 5, "n_neg": 7, "neg_fpr5": 0.0, "neg_fp_area_ha": 0.0},
                        "PER": {"pos_iou": 0.40, "n_pos": 10, "n_neg": 6, "neg_fpr5": 0.0, "neg_fp_area_ha": 0.0},
                        "OMN": {"pos_iou": 0.05, "n_pos": 9, "n_neg": 3, "neg_fpr5": 1.0 / 3.0, "neg_fp_area_ha": 1.0},
                    },
                    "test_by_region": {
                        "ISR": {"point_iou": 0.50, "ci_lower": 0.4, "ci_upper": 0.6, "n_sites": 3, "n_chips": 11},
                        "TUN": {"point_iou": 0.80, "ci_lower": 0.7, "ci_upper": 0.9, "n_sites": 2, "n_chips": 2},
                        "MRT": {"point_iou": 0.60, "ci_lower": 0.6, "ci_upper": 0.6, "n_sites": 1, "n_chips": 1},
                        "NAM": {"point_iou": 0.40, "ci_lower": 0.2, "ci_upper": 0.6, "n_sites": 3, "n_chips": 5},
                        "PER": {"point_iou": 0.40, "ci_lower": 0.2, "ci_upper": 0.6, "n_sites": 4, "n_chips": 10},
                        "OMN": {"point_iou": 0.05, "ci_lower": 0.01, "ci_upper": 0.1, "n_sites": 2, "n_chips": 9},
                    },
                }
            },
            "multi_seed_group_means": {
                "m_a__final__target_welford": {"members": ["m_a_seed42__final__target_welford"]}
            },
        }
        res = summarize_external_eval_ex_oman(mock_ext)
        ck = res["checkpoints_summary"]["m_a_seed42__final__target_welford"]
        self.assertAlmostEqual(ck["ex_oman_country_macro_pos_iou"], 0.54, places=6)
        self.assertAlmostEqual(ck["ex_oman_chip_weighted_pos_iou"], (0.5*11 + 0.8*2 + 0.6*1 + 0.4*5 + 0.4*10) / 29.0, places=6)
        self.assertAlmostEqual(ck["ex_oman_site_weighted_pos_iou"], (0.5*3 + 0.8*2 + 0.6*1 + 0.4*3 + 0.4*4) / 13.0, places=6)
        self.assertAlmostEqual(ck["ex_oman_neg_fpr5"], 1.0 / 32.0, places=6)
        self.assertAlmostEqual(ck["ex_oman_neg_fp_area_ha"], 0.5, places=6)
        self.assertEqual(res["cohort_table"]["m_a__final__target_welford"]["ckpt_kinds"], ["final"])

    def test_colab_option2_external_ex_glasshouse_synthetic(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from src.training.checkpointed_and_external_audits import run_option2_external_ex_glasshouse
        from src.training.evaluate import save_site_predictions_npz

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data/external_test").mkdir(parents=True)
            (root / "experiments/logs/external_test_preds").mkdir(parents=True)
            manifest = [
                {"chip_id": "c_isr_0", "site_id": "external_test_tzsam_10406", "region": "ISR", "is_positive": True},
                {"chip_id": "c_omn_pv", "site_id": "external_test_tzsam_52820", "region": "OMN", "is_positive": True},
                {"chip_id": "c_omn_gh", "site_id": "external_test_tzsam_57011", "region": "OMN", "is_positive": True},
                {"chip_id": "c_neg_isr", "site_id": "neg_0", "region": "ISR", "is_positive": False},
                {"chip_id": "c_neg_omn", "site_id": "neg_1", "region": "OMN", "is_positive": False},
            ]
            (root / "data/external_test/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            yt = np.zeros((5, 4, 4), dtype=np.uint8)
            yt[0, :2, :2] = 1  # ISR: 4 px
            yt[1, :2, :2] = 1  # OMN valid PV: 4 px
            yt[2, :, :] = 1    # OMN glasshouse: 16 px
            yp = np.zeros((5, 4, 4), dtype=np.uint8)
            yp[0, :2, :2] = 1  # perfect ISR
            yp[1, :2, :2] = 1  # perfect OMN valid PV
            yp[2, :, :] = 0    # missed glasshouse
            yp[4, :3, :2] = 1  # 6 FP px on OMN neg (flags all35 but not ex_omn32)
            pr = yp.astype(np.float32) * 0.9 + 0.05

            chip_records = []
            for idx, m in enumerate(manifest):
                chip_records.append({
                    "chip_id": m["chip_id"],
                    "site_id": m["site_id"],
                    "region": m["region"],
                    "stratum": "positive_site" if m["is_positive"] else "bare_rock",
                    "is_positive": m["is_positive"],
                    "y_true": yt[idx],
                    "y_pred": yp[idx],
                    "y_prob": pr[idx],
                })

            npz_rel = "experiments/logs/external_test_preds/unet_source_ft_all_seed42__final__target_welford.npz"
            save_site_predictions_npz(chip_records, str(root / npz_rel), save_probs=True)

            ext_eval = {
                "checkpoints": {
                    "unet_source_ft_all_seed42__final__target_welford": {
                        "npz_path": npz_rel,
                        "ckpt_kind": "final",
                        "norm_mode": "target_welford",
                    }
                },
                "multi_seed_group_means": {
                    "unet_source_ft_all__final__target_welford": {
                        "members": ["unet_source_ft_all_seed42__final__target_welford"]
                    }
                },
            }
            (root / "experiments/logs/external_test_eval.json").write_text(json.dumps(ext_eval), encoding="utf-8")

            res = run_option2_external_ex_glasshouse(root, n_boot=200, seed=42)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["n_complexes"], 2)
            self.assertEqual(res["n_pos_chips"], 2)
            coh = res["cohorts"]["unet_source_ft_all__final__target_welford"]
            self.assertAlmostEqual(coh["ex_glasshouse_pos_iou_mean"], 1.0, places=6)
            self.assertAlmostEqual(coh["fpr5_all35_mean"], 0.5, places=6)
            self.assertAlmostEqual(coh["fpr5_ex_omn32_mean"], 0.0, places=6)
            self.assertTrue(coh["has_prob"])
            self.assertGreater(coh["ex_glasshouse_pos_ap_mean"], 0.9)
            self.assertAlmostEqual(coh["ex_glasshouse_top5_roc_auc_mean"], 0.5, places=6)
            self.assertAlmostEqual(coh["ex_glasshouse_loco_pos_iou_mean"], 1.0, places=6)
            self.assertAlmostEqual(coh["ex_glasshouse_m6_macro_mean"], 1.0, places=6)
            self.assertGreater(coh["isr_pos_ap_mean"], 0.9)
            self.assertEqual(len(coh["ex_glasshouse_pos_ap_ci_95"]), 2)

    def test_unequal_seed_bootstrap_and_poly54_spearman(self) -> None:
        from pathlib import Path
        from src.training.checkpointed_and_external_audits import (
            _cluster_sign_and_bootstrap_stats,
            _paired_pos_ap_hierarchical,
            run_wetland_and_ep30_audits,
        )

        # Unequal seed counts (N_A=6 vs N_B=3) across 10 clusters where A > B everywhere
        ia = np.full((10, 6), 80.0)
        ua = np.full((10, 6), 100.0)
        ib = np.full((10, 3), 50.0)
        ub = np.full((10, 3), 100.0)
        res = _cluster_sign_and_bootstrap_stats(ia, ua, ib, ub, n_boot=199, seed=42, paired_seeds=False)
        self.assertAlmostEqual(res["point_pooled_diff"], 0.30, places=6)
        self.assertAlmostEqual(res["cluster_median_diff"], 0.30, places=6)
        self.assertIsNotNone(res["cluster_wilcoxon_p"])
        self.assertLess(res["cluster_wilcoxon_p"], 0.01)
        self.assertEqual(res["clusters_pos"], 10)
        self.assertEqual(res["boot_n_cross"], 0)
        self.assertAlmostEqual(res["pooled_p_two_sided"], 2.0 / 200.0, places=6)

        # Threshold-free Pos-AP hierarchical bootstrap: A separates pos/neg cleanly, B is inverted
        pos_a = np.zeros((6, 3, 16), dtype=np.float64)
        neg_a = np.zeros((6, 3, 16), dtype=np.float64)
        pos_a[:, :, -1] = 100.0
        neg_a[:, :, 0] = 100.0
        pos_b = np.zeros((6, 3, 16), dtype=np.float64)
        neg_b = np.zeros((6, 3, 16), dtype=np.float64)
        pos_b[:, :, 0] = 100.0
        neg_b[:, :, -1] = 100.0
        ap_res = _paired_pos_ap_hierarchical(pos_a, neg_a, pos_b, neg_b, n_boot=99, seed=42, paired_seeds=True)
        self.assertGreater(ap_res["mean_ap_a"], 0.99)
        self.assertLess(ap_res["mean_ap_b"], 0.55)
        self.assertGreater(ap_res["point_ap_diff"], 0.45)
        self.assertEqual(ap_res["boot_n_cross"], 0)

        # Verify poly54 Spearman rho on live drive_audit_report.json
        w = run_wetland_and_ep30_audits(Path("."))
        self.assertEqual(w["status"], "ok")
        p54 = w["poly54_rank_and_wetland_audit"]
        self.assertEqual(p54["n_total_checkpoints"], 12)
        self.assertGreater(p54["spearman_rho_all12"], 0.85)
        self.assertLess(p54["spearman_rho_all12"], 0.98)


if __name__ == "__main__":
    unittest.main()

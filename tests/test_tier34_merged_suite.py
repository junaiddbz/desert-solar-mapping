"""Unit tests for the Tier 3+4 merged peer-review suite (Gulf CV, multi-seed source, Prithvi calibration, notebook)."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestGulfLocoLrCv(unittest.TestCase):
    """Verify country-disjoint 3-fold Gulf CV partition and pre-committed LR selection."""

    def test_real_manifest_gulf_folds_strictly_disjoint(self) -> None:
        from src.training.gulf_loco_lr_cv import build_gulf_cv_folds

        manifest = json.loads((REPO_ROOT / "data/processed/chips/manifest.json").read_text(encoding="utf-8"))
        folds = build_gulf_cv_folds(manifest)
        self.assertEqual(len(folds), 3)
        self.assertEqual(sum(f["n_val_chips"] for f in folds), 267)
        self.assertEqual(sum(f["n_val_pos_sites"] for f in folds), 113)
        by_name = {f["name"]: f for f in folds}
        self.assertEqual(by_name["fold1_holdout_AE"]["val_regions"], ["AE"])
        self.assertEqual(by_name["fold1_holdout_AE"]["n_val_chips"], 49)
        self.assertEqual(by_name["fold2_holdout_GCC_TN"]["n_val_chips"], 39)
        self.assertEqual(by_name["fold3_holdout_JO"]["val_regions"], ["JO"])
        self.assertEqual(by_name["fold3_holdout_JO"]["n_val_chips"], 179)
        for f in folds:
            self.assertTrue(set(f["val_regions"]).isdisjoint(set(f["train_regions"])))
            self.assertTrue(set(f["val_regions"]).isdisjoint({"EG", "DZ", "MA"}))

    def test_aggregate_lr_cv_selection_and_tiebreak(self) -> None:
        from src.training.gulf_loco_lr_cv import aggregate_lr_cv_results, format_lr_key

        folds = ["fold1_holdout_AE", "fold2_holdout_GCC_TN", "fold3_holdout_JO"]
        runs = []
        # 5e-5 and 1e-4 tie on mean_fold_pos_iou=0.60, but 5e-5 has lower neg_fpr5 (0.02 vs 0.10)
        for lr, iou, fpr in ((3e-4, 0.50, 0.05), (1e-4, 0.60, 0.10), (5e-5, 0.60, 0.02), (2e-5, 0.55, 0.01)):
            lk = format_lr_key(lr)
            for fn in folds:
                runs.append({
                    "lr": lr,
                    "lr_key": lk,
                    "fold_name": fn,
                    "final_val_pos_pooled_iou": iou,
                    "final_val_all_pooled_iou": iou * 0.9,
                    "final_val_site_mean_iou": iou * 0.8,
                    "final_val_pos_pixel_ap": iou + 0.1,
                    "final_val_neg_fpr5": fpr,
                    "final_val_pos_inter_px": int(iou * 1000),
                    "final_val_pos_union_px": 1000,
                })
        summaries, sel = aggregate_lr_cv_results(runs, [3e-4, 1e-4, 5e-5, 2e-5], folds)
        self.assertIsNotNone(sel)
        self.assertEqual(sel["selected_lr_key"], "5e-5")
        self.assertEqual(summaries["5e-5"]["n_folds_completed"], 3)


class TestMultiseedSourceSuite(unittest.TestCase):
    """Verify multi-seed source checkpoint resolution, TTA aggregation, and external cohort matching."""

    def test_checkpoint_and_cv_lr_resolution(self) -> None:
        from src.training.run_multiseed_source_suite import (
            resolve_selected_lr_from_gulf_cv,
            resolve_source_checkpoint_for_seed,
        )

        self.assertTrue(str(resolve_source_checkpoint_for_seed(42)).replace("\\", "/").endswith("unet_source/best_model.pt"))
        self.assertTrue(str(resolve_source_checkpoint_for_seed(7)).replace("\\", "/").endswith("unet_source_seed7/best_model.pt"))
        self.assertTrue(str(resolve_source_checkpoint_for_seed(2024)).replace("\\", "/").endswith("unet_source_seed2024/best_model.pt"))

        with tempfile.TemporaryDirectory() as tmp:
            cv_p = Path(tmp) / "gulf_cv.json"
            cv_p.write_text(json.dumps({"selection": {"selected_lr": 5e-5}}), encoding="utf-8")
            lr, lk, src = resolve_selected_lr_from_gulf_cv(cv_p)
            self.assertAlmostEqual(lr, 5e-5)
            self.assertEqual(lk, "5e-5")
            self.assertIn("gulf_cv.json", src)

    def test_aggregate_multiseed_tta_from_synthetic_npz(self) -> None:
        from src.training.evaluate import save_site_predictions_npz
        from src.training.run_multiseed_source_suite import aggregate_multiseed_tta_from_npz

        manifest_p = REPO_ROOT / "data/processed/chips/manifest.json"
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        pos_sites = sorted({c["site_id"] for c in manifest if c.get("split") == "test" and c.get("is_positive")})[:6]
        neg_chips = [c for c in manifest if c.get("split") == "test" and not c.get("is_positive")][:10]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            per_seed_reports = {}
            for s_idx, s in enumerate((42, 7, 2024)):
                s_dir = root / f"seed{s}"
                s_dir.mkdir(parents=True, exist_ok=True)
                cond_reports = {}
                for cond, tp_frac, neg_fp in (
                    ("source_welford_base", 0.40 + 0.02 * s_idx, 0),
                    ("target_welford_base", 0.75 + 0.01 * s_idx, 1),
                    ("source_welford_adabn", 0.70, 4),
                    ("source_welford_tent", 0.72, 5),
                ):
                    recs = []
                    for sid in pos_sites:
                        yt = np.zeros((16, 16), dtype=bool)
                        yt[:8, :8] = True
                        yp = np.zeros((16, 16), dtype=bool)
                        k = max(1, int(round(8 * tp_frac)))
                        yp[:k, :8] = True
                        recs.append({
                            "chip_id": f"{sid}_chip0000",
                            "site_id": sid,
                            "region": "DZ",
                            "stratum": "positive_site",
                            "is_positive": True,
                            "y_true": yt,
                            "y_pred": yp,
                            "y_prob": yp.astype(np.float32) * 0.9,
                        })
                    for ni, nc in enumerate(neg_chips):
                        yp_n = np.zeros((16, 16), dtype=bool)
                        if ni < neg_fp:
                            yp_n[:3, :3] = True  # 9 px >= 5
                        recs.append({
                            "chip_id": nc["chip_id"],
                            "site_id": nc["site_id"],
                            "region": nc.get("region", "DZ"),
                            "stratum": nc.get("stratum", "pure_barren"),
                            "is_positive": False,
                            "y_true": np.zeros((16, 16), dtype=bool),
                            "y_pred": yp_n,
                            "y_prob": yp_n.astype(np.float32) * 0.8,
                        })
                    save_site_predictions_npz(recs, str(s_dir / f"{cond}.npz"), save_probs=True)
                    cond_reports[cond] = {
                        "test_point_iou": tp_frac,
                        "test_all_pooled_iou": tp_frac * 0.95,
                        "test_pixel_ap": tp_frac + 0.05,
                        "test_all_pixel_ap": tp_frac,
                        "neg_chip_fp_rate": neg_fp / len(neg_chips),
                        "neg_fp_area_ha": neg_fp * 0.09,
                    }
                per_seed_reports[str(s)] = {"conditions": cond_reports}

            agg = aggregate_multiseed_tta_from_npz(
                seeds=(42, 7, 2024),
                tta_preds_root=root,
                manifest_path=manifest_p,
                per_seed_reports=per_seed_reports,
                n_boot=200,
                boot_seed=42,
            )
            self.assertEqual(agg["n_seeds"], 3)
            self.assertIn("target_welford_base", agg["conditions"])
            self.assertIn("target_welford_base_vs_source_welford_base", agg["paired_contrasts_holm"])
            c = agg["paired_contrasts_holm"]["target_welford_base_vs_source_welford_base"]
            self.assertGreater(c["point_pooled_diff"], 0.25)
            self.assertIn("pooled_p_holm", c)

    def test_external_norm_controls_cohort_matching(self) -> None:
        from src.training.eval_external_norm_controls import _match_cohort_for_entry

        self.assertEqual(_match_cohort_for_entry({"dir_name": "unet_source", "ckpt_kind": "best"}), "unet_source")
        self.assertEqual(_match_cohort_for_entry({"dir_name": "unet_source_seed7", "ckpt_kind": "best"}), "unet_source")
        self.assertEqual(_match_cohort_for_entry({"dir_name": "unet_source_seed2024", "ckpt_kind": "best"}), "unet_source")
        self.assertEqual(_match_cohort_for_entry({"dir_name": "unet_target_all_seed42", "ckpt_kind": "final"}), "unet_target_all")
        self.assertEqual(
            _match_cohort_for_entry({"dir_name": "unet_source_ft_srcpaired_all_lr5e-05_seed2024", "ckpt_kind": "final"}),
            "unet_source_ft_srcpaired_all_lr5e-05",
        )


class TestPrithviCalibrationAudit(unittest.TestCase):
    """Verify Prithvi vs. DINOv2 probability-histogram & threshold-sweep pipeline on synthetic NPZ."""

    def test_calibration_audit_and_figure_render(self) -> None:
        from src.training.audit_prithvi_calibration import run_prithvi_calibration_audit
        from src.training.evaluate import save_site_predictions_npz

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz_dir = root / "experiments/logs/revision5_preds/backfill/final_epoch"
            npz_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(123)

            for variant, fg_mean in (("dinov2_lora", 0.85), ("prithvi_6b_lora", 0.32), ("prithvi_6b_probe", 0.25)):
                for s in (42, 7, 2024):
                    recs = []
                    for i in range(4):
                        yt = np.zeros((16, 16), dtype=bool)
                        yt[2:10, 2:10] = True
                        prob = np.clip(rng.normal(0.03, 0.02, size=(16, 16)), 0.0, 1.0).astype(np.float32)
                        prob[yt] = np.clip(rng.normal(fg_mean, 0.10, size=int(yt.sum())), 0.01, 0.99)
                        recs.append({
                            "chip_id": f"pos_{i}",
                            "site_id": f"site_{i}",
                            "region": "DZ",
                            "stratum": "positive_site",
                            "is_positive": True,
                            "y_true": yt,
                            "y_pred": prob > 0.5,
                            "y_prob": prob,
                        })
                    for j in range(6):
                        prob_n = np.clip(rng.normal(0.02, 0.02, size=(16, 16)), 0.0, 1.0).astype(np.float32)
                        recs.append({
                            "chip_id": f"neg_{j}",
                            "site_id": f"neg_{j}",
                            "region": "DZ",
                            "stratum": "pure_barren",
                            "is_positive": False,
                            "y_true": np.zeros((16, 16), dtype=bool),
                            "y_pred": prob_n > 0.5,
                            "y_prob": prob_n,
                        })
                    save_site_predictions_npz(recs, str(npz_dir / f"{variant}_all_seed{s}.npz"), save_probs=True)

            rep = run_prithvi_calibration_audit(
                repo_root=root,
                output_json="experiments/logs/prithvi_calibration_audit.json",
                output_fig="reports/figures/fig9_prithvi_calibration.png",
                eval_neg_exact=False,
            )
            self.assertIn("dinov2_lora", rep["cohorts"])
            self.assertIn("prithvi_6b_lora", rep["cohorts"])
            # Prithvi's foreground mass should sit mostly below 0.50 and prefer tau* < 0.50
            self.assertGreater(rep["cohorts"]["prithvi_6b_lora"]["fg_frac_lt_050_mean"], 0.70)
            self.assertLess(rep["cohorts"]["prithvi_6b_lora"]["optimal_threshold_tau_star"], 0.50)
            self.assertLess(rep["cohorts"]["dinov2_lora"]["fg_frac_lt_050_mean"], 0.15)
            self.assertTrue((root / "reports/figures/fig9_prithvi_calibration.png").is_file())


class TestColabNotebookIntegrity(unittest.TestCase):
    """Verify notebooks/colab_runner.ipynb parses cleanly and wires Tier 3+4 suite properly."""

    def test_colab_notebook_syntax_and_wiring(self) -> None:
        nb_p = REPO_ROOT / "notebooks/colab_runner.ipynb"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        full_code = []
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"colab_runner_cell_{idx}.py")
                full_code.append(src)
        joined = "\n".join(full_code)
        self.assertIn("CPU_AUDIT_ONLY = False", joined)
        self.assertIn("RUN_TIER34_MERGED_SUITE = True", joined)
        self.assertIn("gulf_loco_lr_cv.py", joined)
        self.assertIn("run_multiseed_source_suite.py", joined)
        self.assertIn("audit_prithvi_calibration.py", joined)
        self.assertIn("fig4_qualitative_predictions.png", joined)
        self.assertIn("fig9_prithvi_calibration.png", joined)
        self.assertNotIn("sync_to_drive(LOGS_DIR", joined)


if __name__ == "__main__":
    unittest.main()

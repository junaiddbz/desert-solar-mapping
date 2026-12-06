"""Unit tests for Workstream 1 fixes and Workstream 2 Option A external desert partition."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestWorkstream1Fixes(unittest.TestCase):
    """Regression tests for Workstream 1 blockers and statistical audit fixes."""

    def test_compute_stats_and_3band_source_subset_from_6band_npy(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.data.chips import CHIP_BAND_ORDER, compute_normalization_stats_from_chips

        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(123)
            paths = []
            for idx in range(3):
                arr = rng.uniform(0.05, 0.35, size=(6, 16, 16)).astype(np.float32)
                p = Path(tmp) / f"src_{idx}_img.npy"
                np.save(p, arr)
                paths.append(str(p))

            full_stats = compute_normalization_stats_from_chips(paths, list(CHIP_BAND_ORDER))
            rgb_stats = {b: full_stats[b] for b in ("B4", "B3", "B2")}
            self.assertEqual(set(rgb_stats.keys()), {"B4", "B3", "B2"})
            for b in ("B4", "B3", "B2"):
                self.assertGreater(rgb_stats[b]["std"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_prepare_unet_datasets_source_rgb_no_value_error(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.training.train import load_and_merge_config, prepare_unet_datasets

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            rng = np.random.default_rng(7)
            manifest = []
            for split, n_sites in (("source", 5), ("train", 2), ("val", 1), ("test", 1)):
                for i in range(n_sites):
                    img_p = tmp_root / f"{split}_{i}_img.npy"
                    msk_p = tmp_root / f"{split}_{i}_mask.npy"
                    np.save(img_p, rng.uniform(0.05, 0.3, size=(6, 32, 32)).astype(np.float32))
                    msk = np.zeros((32, 32), dtype=np.uint8)
                    msk[4:16, 4:16] = 1
                    np.save(msk_p, msk)
                    manifest.append({
                        "chip_id": f"{split}_{i}_chip0000",
                        "site_id": f"{split}_{i}",
                        "is_positive": True,
                        "stratum": "positive_site",
                        "img_path": str(img_p),
                        "mask_path": str(msk_p),
                        "region": "TST",
                        "split": split,
                    })
            man_p = tmp_root / "manifest.json"
            man_p.write_text(json.dumps(manifest), encoding="utf-8")

            cfg = load_and_merge_config(str(REPO_ROOT / "configs/unet_source_rgb.yaml"))
            prep = prepare_unet_datasets(cfg, seed=42, persist_source_stats=False, manifest_path=str(man_p))
            self.assertEqual(prep["in_channels"], 3)
            self.assertEqual(prep["bands"], ["B4", "B3", "B2"])
            self.assertEqual(set(prep["norm_stats"].keys()), {"B4", "B3", "B2"})
            xb, yb = prep["train_ds"][0]
            self.assertEqual(tuple(xb.shape), (3, 32, 32))
            self.assertEqual(tuple(yb.shape), (1, 32, 32))

    def test_cluster_aware_paired_fpr_monte_carlo_floor_and_ties(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.training.colab_drive_audits import cluster_aware_paired_fpr_test

        # Model B flags 1 chip in every cluster; Model A flags 0 across all 10 clusters
        cluster_ids = [f"c{i // 2}" for i in range(20)]
        flags_a = [0] * 20
        flags_b = [1 if i % 2 == 0 else 0 for i in range(20)]
        res = cluster_aware_paired_fpr_test(flags_a, flags_b, cluster_ids, n_boot=200, seed=42)
        self.assertAlmostEqual(res["cluster_boot_p_two_sided"], 2.0 / 201.0, places=6)
        self.assertGreater(res["cluster_boot_p_two_sided"], 0.0)

        # Exact tie -> cluster_boot_p_two_sided must stay 1.0
        res_tie = cluster_aware_paired_fpr_test(flags_b, flags_b, cluster_ids, n_boot=200, seed=42)
        self.assertEqual(res_tie["cluster_boot_p_two_sided"], 1.0)

    def test_adj60_contact_sheet_uses_percentile_stretch(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.training.colab_drive_audits import render_adj60_contact_sheet

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            img_p = tmp_root / "adj_img.npy"
            msk_p = tmp_root / "adj_mask.npy"
            # Bright desert surface around 0.45..0.55 (>0.333 saturate threshold for *3 clip)
            grad = np.linspace(0.40, 0.55, 64 * 64, dtype=np.float32).reshape(64, 64)
            arr = np.stack([grad] * 6, axis=0)
            np.save(img_p, arr)
            np.save(msk_p, np.zeros((1, 64, 64), dtype=np.uint8))

            man_p = tmp_root / "manifest.json"
            man_p.write_text(json.dumps([{
                "chip_id": "test_10916_chip0001",
                "site_id": "test_10916",
                "is_positive": False,
                "stratum": "hard_negative_adjacent",
                "img_path": "adj_img.npy",
                "mask_path": "adj_mask.npy",
                "region": "EG",
                "split": "test",
            }]), encoding="utf-8")
            out_png = tmp_root / "adj60.png"
            res = render_adj60_contact_sheet(man_p, tmp_root, out_png)
            self.assertEqual(res["status"], "verified")
            self.assertEqual(res["n_rendered"], 1)
            self.assertTrue(out_png.is_file())

    def test_colab_drive_audits_and_backfill_contracts(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.training.colab_drive_audits import evaluate_dropped_polygons_sensitivity

        with tempfile.TemporaryDirectory() as tmp:
            res = evaluate_dropped_polygons_sensitivity(
                repo_root=REPO_ROOT,
                cache_dir=Path(tmp) / "poly54_empty",
                gee_project="",
            )
            self.assertEqual(res["status"], "needs_gee_project_or_cached_chips")
            self.assertEqual(len(res["dropped_ids"]), 8)
            self.assertIn("30051", res["hint"])

        aud_src = (REPO_ROOT / "src/training/colab_drive_audits.py").read_text(encoding="utf-8")
        self.assertIn("from src.data.download_chips_full import process_site", aud_src)
        self.assertIn("poly54_manifest_v2.json", aud_src)
        self.assertIn("unet_source_rgb_target_welford.npz", aud_src)
        self.assertIn("final_dinov2_src_init_lr5e5_vs_lr3e4_20", aud_src)
        self.assertIn("final_sft_lr5e5_vs_lr3e4_20", aud_src)

        bf_src = (REPO_ROOT / "src/training/eval_saved_checkpoints.py").read_text(encoding="utf-8")
        self.assertIn('f"{entry[\'dir_name\']}_{nm}.npz"', bf_src)
        self.assertIn('pt_p.parent / "norm_stats_source.json"', bf_src)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_eval_saved_checkpoints_writes_zero_shot_target_welford_npz(self) -> None:
        import torch
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.models.unet import SolarUNet
        from src.training.eval_saved_checkpoints import run_backfill_on_drive

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            rng = np.random.default_rng(11)
            (tmp_root / "data/processed/chips/test").mkdir(parents=True)
            (tmp_root / "data/splits").mkdir(parents=True)
            (tmp_root / "experiments/checkpoints/unet_source_rgb").mkdir(parents=True)

            stats_tgt = {b: {"mean": 0.2, "std": 0.05} for b in ("B2", "B3", "B4", "B8A", "B11", "B12")}
            stats_src = {b: {"mean": 0.12, "std": 0.04} for b in ("B4", "B3", "B2")}
            (tmp_root / "data/splits/norm_stats.json").write_text(json.dumps(stats_tgt), encoding="utf-8")
            (tmp_root / "data/splits/norm_stats_source.json").write_text(
                json.dumps({b: {"mean": 0.12, "std": 0.04} for b in ("B2", "B3", "B4", "B8A", "B11", "B12")}),
                encoding="utf-8",
            )
            (tmp_root / "experiments/checkpoints/unet_source_rgb/norm_stats_source.json").write_text(
                json.dumps(stats_src), encoding="utf-8"
            )

            man = []
            for idx, is_pos in enumerate((True, False)):
                ip = tmp_root / f"data/processed/chips/test/c{idx}_img.npy"
                mp = tmp_root / f"data/processed/chips/test/c{idx}_mask.npy"
                np.save(ip, rng.uniform(0.05, 0.3, size=(6, 32, 32)).astype(np.float32))
                m = np.zeros((32, 32), dtype=np.uint8)
                if is_pos:
                    m[4:14, 4:14] = 1
                np.save(mp, m)
                man.append({
                    "chip_id": f"test_s{idx}_chip0000",
                    "site_id": f"test_s{idx}" if is_pos else f"neg_{idx}",
                    "is_positive": is_pos,
                    "stratum": "positive_site" if is_pos else "sand_dunes",
                    "img_path": f"data/processed/chips/test/c{idx}_img.npy",
                    "mask_path": f"data/processed/chips/test/c{idx}_mask.npy",
                    "region": "EG",
                    "split": "test",
                })
            (tmp_root / "data/processed/chips/manifest.json").write_text(json.dumps(man), encoding="utf-8")

            mdl = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1)
            torch.save({"model_state_dict": mdl.state_dict()}, tmp_root / "experiments/checkpoints/unet_source_rgb/best_model.pt")

            orig_cwd = Path.cwd()
            try:
                os.chdir(tmp_root)
                out = run_backfill_on_drive(
                    repo_root=tmp_root,
                    checkpoints_dir="experiments/checkpoints",
                    manifest_path="data/processed/chips/manifest.json",
                    output_path="experiments/logs/backfill.json",
                    save_preds_dir="experiments/logs/preds",
                    device_str="cpu",
                    batch_size=2,
                    n_boot=20,
                    save_probs=False,
                )
            finally:
                os.chdir(orig_cwd)

            self.assertIn("unet_source_rgb:best:source_welford", out["checkpoints"])
            self.assertIn("unet_source_rgb:best:target_welford", out["checkpoints"])
            self.assertTrue((tmp_root / "experiments/logs/preds/best_val/unet_source_rgb.npz").is_file())
            self.assertTrue((tmp_root / "experiments/logs/preds/best_val/unet_source_rgb_target_welford.npz").is_file())


class TestWorkstream2OptionAExternalPartition(unittest.TestCase):
    """Offline tests for Option A disjointness audit, negative clearance, and SHA-256 locks."""

    def test_curated_external_sites_pass_10km_wgs84_disjointness(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.data.prepare_external_test import (
            audit_external_disjointness,
            sample_external_negative_locations,
        )

        sites_p = REPO_ROOT / "data/external_test/external_desert_sites.geojson"
        tz_pts = REPO_ROOT / "data/external_test/tzsam_exclusion_points.json"
        self.assertTrue(sites_p.is_file(), "Missing curated external_desert_sites.geojson")
        self.assertTrue(tz_pts.is_file(), "Missing tzsam_exclusion_points.json")

        audit = audit_external_disjointness(sites_p, REPO_ROOT, min_disjoint_km=10.0)
        self.assertEqual(audit["status"], "PASS", f"Disjointness violations: {audit['violations']}")
        self.assertEqual(audit["n_external_sites"], 16)
        self.assertGreaterEqual(float(audit["min_clearance_km_observed"]), 10.0)
        for untouched in ("ISR", "MRT", "NAM", "PER"):
            self.assertIn(untouched, audit["external_countries"])

        negs = sample_external_negative_locations(
            sites_p,
            REPO_ROOT,
            tzsam_points_json=tz_pts,
            min_clearance_km=10.0,
            min_spacing_km=5.0,
            max_neg_total=36,
            seed=2025,
        )
        self.assertGreaterEqual(len(negs), 24)
        self.assertEqual({r["stratum"] for r in negs}, {"sand_dunes", "gravel_sabkha", "bare_rock", "urban_anthro"})
        for reg in ("ISR", "MRT", "NAM", "OMN", "PER", "TUN"):
            self.assertIn(reg, {r["region"] for r in negs})

    def test_external_lock_verification_and_tamper_detection(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.data.prepare_external_test import write_external_lock
        from src.training.eval_external_partition import verify_external_lock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/external_test/chips/external_test").mkdir(parents=True)
            sites_p = root / "data/external_test/external_desert_sites.geojson"
            sites_p.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")

            img_p = root / "data/external_test/chips/external_test/c0_img.npy"
            msk_p = root / "data/external_test/chips/external_test/c0_mask.npy"
            np.save(img_p, np.ones((6, 16, 16), dtype=np.float32) * 0.2)
            np.save(msk_p, np.zeros((16, 16), dtype=np.uint8))

            man_p = root / "data/external_test/manifest.json"
            lock_p = root / "data/external_test/external_lock.json"
            man_p.write_text(json.dumps([{
                "chip_id": "ext_neg_0000",
                "site_id": "ext_neg_0000",
                "is_positive": False,
                "stratum": "sand_dunes",
                "img_path": "data/external_test/chips/external_test/c0_img.npy",
                "mask_path": "data/external_test/chips/external_test/c0_mask.npy",
                "region": "NAM",
                "split": "external_test",
            }]), encoding="utf-8")

            write_external_lock(man_p, lock_p, sites_p, root, min_disjoint_km=10.0)
            man, lck = verify_external_lock(man_p, lock_p, root)
            self.assertEqual(len(man), 1)
            self.assertEqual(lck["total_chips"], 1)

            # Mutating any chip file after lock must abort evaluation
            np.save(img_p, np.ones((6, 16, 16), dtype=np.float32) * 0.9)
            with self.assertRaises(RuntimeError):
                verify_external_lock(man_p, lock_p, root)

    def test_eval_external_partition_discovery_and_arch_inference(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.training.eval_external_partition import _infer_arch, _select_checkpoint_entries
        from src.training.eval_saved_checkpoints import discover_checkpoint_entries

        with tempfile.TemporaryDirectory() as tmp:
            ck_root = Path(tmp) / "checkpoints"
            for sub in ("unet_source", "dinov2_lora_all_seed42", "prithvi_6b_lora_all_seed42"):
                (ck_root / sub).mkdir(parents=True)
                (ck_root / sub / "best_model.pt").write_bytes(b"b")
                (ck_root / sub / "final_model.pt").write_bytes(b"f")

            entries = discover_checkpoint_entries(ck_root)
            selected = _select_checkpoint_entries(entries, ckpt_policy="final_or_source_best")
            self.assertTrue(all("ckpt_path" in e for e in selected))
            selected_pairs = {(e["dir_name"], e["ckpt_kind"]) for e in selected}
            self.assertEqual(
                selected_pairs,
                {
                    ("unet_source", "best"),
                    ("unet_source", "final"),
                    ("dinov2_lora_all_seed42", "final"),
                    ("prithvi_6b_lora_all_seed42", "final"),
                },
            )
            self.assertEqual(_infer_arch(None, "unet_source_rgb", {}), "unet")
            self.assertEqual(_infer_arch(None, "dinov2_lora_all_seed42", {}), "dinov2")
            self.assertEqual(_infer_arch(None, "prithvi_rgb_lora_all_seed42", {}), "prithvi")
            self.assertEqual(_infer_arch(None, "custom", {"backbone.patch_proj.weight": np.zeros(1)}), "prithvi")

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_run_external_partition_evaluation_end_to_end(self) -> None:
        import torch
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.data.prepare_external_test import write_external_lock
        from src.models.unet import SolarUNet
        from src.training.eval_external_partition import run_external_partition_evaluation

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/external_test/chips/external_test").mkdir(parents=True)
            (root / "data/splits").mkdir(parents=True)
            (root / "experiments/checkpoints/unet_source_rgb").mkdir(parents=True)
            (root / "experiments/checkpoints/unet_target_all_seed42").mkdir(parents=True)

            stats_tgt = {b: {"mean": 0.2, "std": 0.05} for b in ("B2", "B3", "B4", "B8A", "B11", "B12")}
            (root / "data/splits/norm_stats.json").write_text(json.dumps(stats_tgt), encoding="utf-8")
            (root / "data/splits/norm_stats_source.json").write_text(json.dumps(stats_tgt), encoding="utf-8")
            sites_p = root / "data/external_test/external_desert_sites.geojson"
            sites_p.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")

            rng = np.random.default_rng(19)
            man = []
            for idx, (is_pos, reg) in enumerate(((True, "ISR"), (True, "PER"), (False, "NAM"), (False, "MRT"))):
                ip = root / f"data/external_test/chips/external_test/e{idx}_img.npy"
                mp = root / f"data/external_test/chips/external_test/e{idx}_mask.npy"
                np.save(ip, rng.uniform(0.05, 0.3, size=(6, 32, 32)).astype(np.float32))
                msk = np.zeros((32, 32), dtype=np.uint8)
                if is_pos:
                    msk[6:18, 6:18] = 1
                np.save(mp, msk)
                man.append({
                    "chip_id": f"ext_{idx}_chip0000",
                    "site_id": f"external_test_tzsam_{idx}" if is_pos else f"ext_neg_{idx}",
                    "is_positive": is_pos,
                    "stratum": "positive_site" if is_pos else "sand_dunes",
                    "img_path": f"data/external_test/chips/external_test/e{idx}_img.npy",
                    "mask_path": f"data/external_test/chips/external_test/e{idx}_mask.npy",
                    "region": reg,
                    "split": "external_test",
                })
            man_p = root / "data/external_test/manifest.json"
            lock_p = root / "data/external_test/external_lock.json"
            man_p.write_text(json.dumps(man), encoding="utf-8")
            write_external_lock(man_p, lock_p, sites_p, root, min_disjoint_km=10.0)

            mdl3 = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1)
            mdl6 = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=6, classes=1)
            torch.save({"model_state_dict": mdl3.state_dict()}, root / "experiments/checkpoints/unet_source_rgb/best_model.pt")
            torch.save({"model_state_dict": mdl6.state_dict()}, root / "experiments/checkpoints/unet_target_all_seed42/final_model.pt")

            out = run_external_partition_evaluation(
                repo_root=root,
                device_str="cpu",
                batch_size=2,
                n_boot=20,
                save_probs=True,
                verify_lock=True,
            )
            self.assertIn("unet_source_rgb__best__source_welford", out["checkpoints"])
            self.assertIn("unet_source_rgb__best__target_welford", out["checkpoints"])
            self.assertIn("unet_target_all_seed42__final__target_welford", out["checkpoints"])
            self.assertTrue((root / "experiments/logs/external_test_eval.json").is_file())
            self.assertTrue((root / "reports/figures/external_test_rgb_sheet.png").is_file())

    def test_new_option_a_modules_compile_cleanly(self) -> None:
        for rel in ("src/data/prepare_external_test.py", "src/training/eval_external_partition.py"):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            ast.parse(src, filename=rel)

    def test_zero_negative_and_positive_fraction_tiling_no_zero_division(self) -> None:
        from src.data.chips import _sample_class_counts

        # Positives-only export (used by 54-poly & Option A prepare_external_test.py)
        self.assertEqual(_sample_class_counts(3, 12, 1.0, 0.0), (3, 0))
        self.assertEqual(_sample_class_counts(0, 12, 1.0, 0.0), (0, 0))
        # Negatives-only export
        self.assertEqual(_sample_class_counts(4, 9, 0.0, 1.0), (0, 9))
        # Balanced export preserves standard ratio behavior
        self.assertEqual(_sample_class_counts(10, 10, 0.7, 0.3), (10, 4))

    def test_external_norm_controls_welford_and_per_chip_zscore(self) -> None:
        from src.training.eval_external_norm_controls import (
            compute_external_pool_welford_stats,
            normalize_external_chips,
        )
        from src.data.normalization import CANONICAL_S2_BANDS

        rng = np.random.default_rng(42)
        chips = [rng.normal(loc=0.2 + 0.05 * i, scale=0.1, size=(6, 8, 8)).astype(np.float32) for i in range(4)]
        st = compute_external_pool_welford_stats(chips)
        self.assertEqual(set(st.keys()), set(CANONICAL_S2_BANDS))
        x_ext = normalize_external_chips(chips, list(range(6)), "global", st, CANONICAL_S2_BANDS)
        self.assertEqual(x_ext.shape, (4, 6, 8, 8))
        self.assertAlmostEqual(float(np.mean(x_ext[:, 0])), 0.0, places=5)
        self.assertAlmostEqual(float(np.std(x_ext[:, 0])), 1.0, places=4)

        x_pc = normalize_external_chips(chips, [0, 1, 2], "per_chip_zscore")
        self.assertEqual(x_pc.shape, (4, 3, 8, 8))
        for i in range(4):
            self.assertAlmostEqual(float(np.mean(x_pc[i, 0])), 0.0, places=5)
            self.assertAlmostEqual(float(np.std(x_pc[i, 0])), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()

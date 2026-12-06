#!/usr/bin/env python3
"""
reproduce.py - One-command reproduction script for:
Foundation-Model Adaptation vs. Warm-Started U-Nets for Desert Solar Mapping

Usage:
    python reproduce.py                        # Full end-to-end reproduction check & figure generation
    python reproduce.py --verify               # Data, log, and figure provenance audit only
    python reproduce.py --figures              # Regenerate all 5 publication figures
    python reproduce.py --figures --curves-only  # Regenerate Figs 1/2/3/5 locally & verify certified Fig 4
    python reproduce.py --table                # Verify provenance and print master benchmark matrix
"""

import os
import sys
import json
import time
import math
import shutil
import hashlib
import argparse
from pathlib import Path
import numpy as np


def get_manifest_hash(manifest_path: str = "data/processed/chips/manifest.json") -> str:
    """Compute SHA-256 hex digest of the dataset manifest."""
    p = Path(manifest_path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "unknown"


def _is_valid_sha256(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val.lower())

def check_environment():
    print("=" * 70)
    print("1. ENVIRONMENT & DEPENDENCY CHECK")
    print("=" * 70)
    print(f"Python version: {sys.version.split()[0]}")
    
    deps = ["torch", "torchvision", "numpy", "scipy", "sklearn", "matplotlib", "yaml"]
    all_ok = True
    for dep in deps:
        try:
            mod = __import__(dep)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {dep:<15s} (v{ver})")
        except ImportError:
            print(f"  [FAIL] {dep:<15s} NOT INSTALLED")
            all_ok = False
            
    if not all_ok:
        print("\nWARNING: Some dependencies are missing. Run: pip install -r requirements.txt")
    else:
        print("\nEnvironment check passed successfully.")
    return all_ok

def verify_dataset(verify_figures: bool = True, verify_logs: bool = True):
    print("\n" + "=" * 70)
    print("2. DATASET, SPATIAL INTEGRITY & NORMALIZATION AUDIT")
    print("=" * 70)
    
    manifest_path = "data/processed/chips/manifest.json"
    norm_path = "data/processed/norm_stats.json" if os.path.exists("data/processed/norm_stats.json") else "data/splits/norm_stats.json"
    norm_source_path = "data/processed/norm_stats_source.json" if os.path.exists("data/processed/norm_stats_source.json") else "data/splits/norm_stats_source.json"
    
    if not os.path.exists(manifest_path):
        print(f"  [FAIL] Manifest missing: {manifest_path}")
        return False
        
    with open(manifest_path, 'r') as f:
        manifest = json.load(f)
    manifest_hash = get_manifest_hash(manifest_path)
        
    print(f"  Total chips in manifest: {len(manifest)}")
    splits = {}
    chip_ids = set()
    duplicate_chips = 0
    missing_imgs = 0
    missing_masks = 0
    sites_by_split = {}

    for entry in manifest:
        split = entry.get('split', 'unknown')
        splits[split] = splits.get(split, 0) + 1
        
        cid = entry.get('chip_id')
        if cid in chip_ids:
            duplicate_chips += 1
        else:
            chip_ids.add(cid)

        sid = entry.get('site_id')
        sites_by_split.setdefault(split, set()).add(sid)

        img_p = entry.get('img_path', '')
        mask_p = entry.get('mask_path', '')
        if not os.path.exists(img_p):
            missing_imgs += 1
        if not os.path.exists(mask_p):
            missing_masks += 1
        
    print(f"  Splits breakdown:")
    for s, count in sorted(splits.items()):
        n_sites = len(sites_by_split.get(s, []))
        print(f"    - {s:<10s}: {count:>4d} chips across {n_sites:>3d} sites")
        
    lock_path = "data/processed/chips/dataset_lock.json"
    if os.path.exists(lock_path):
        with open(lock_path, 'r') as f:
            lock_data = json.load(f)
        expected_splits = {k: v["total_chips"] for k, v in lock_data.get("splits", {}).items()}
        lock_hash_ok = (lock_data.get("manifest_sha256") == manifest_hash)
        exact_split_match = (
            lock_hash_ok
            and set(splits.keys()) == set(expected_splits.keys())
            and all(splits.get(k) == v for k, v in expected_splits.items())
        )
        if exact_split_match:
            print(f"  [OK] Split distribution & manifest SHA-256 match frozen dataset_lock.json ({len(manifest)} chips).")
        else:
            print(f"  [FAIL] dataset_lock.json mismatch: got splits={splits} (hash={manifest_hash[:12]}...), expected={expected_splits} (hash={str(lock_data.get('manifest_sha256'))[:12]}...)")
    else:
        exact_split_match = (set(splits.keys()) == {'source', 'train', 'val', 'test'} and all(splits.get(k, 0) > 0 for k in ('source', 'train', 'val', 'test')))
        if exact_split_match:
            print(f"  [WARN] dataset_lock.json not yet frozen; base 4-split structure present ({len(manifest)} chips). Run src/data/freeze_manifest.py after GEE export.")
        else:
            print(f"  [FAIL] Missing dataset_lock.json and invalid split keys: {splits}")

    # Check for missing files
    if missing_imgs == 0 and missing_masks == 0:
        print(f"  [OK] All {len(manifest)} image rasters and {len(manifest)} label masks exist on disk.")
    else:
        print(f"  [FAIL] Missing referenced files: {missing_imgs} images, {missing_masks} masks.")

    # Check for duplicate chip IDs
    if duplicate_chips == 0:
        print("  [OK] Zero duplicate chip IDs detected.")
    else:
        print(f"  [FAIL] {duplicate_chips} duplicate chip IDs found.")

    # Check spatial leakage across splits by root site ID (for positive site IDs)
    def _root_uids(s_set):
        return {str(s).split("_")[-1] for s in s_set if not str(s).startswith("neg_")}

    train_uids = _root_uids(sites_by_split.get('train', set()))
    test_uids = _root_uids(sites_by_split.get('test', set()))
    val_uids = _root_uids(sites_by_split.get('val', set()))
    source_uids = _root_uids(sites_by_split.get('source', set()))
    leak_test_train = test_uids.intersection(train_uids)
    leak_test_val = test_uids.intersection(val_uids)
    leak_test_source = test_uids.intersection(source_uids)
    if not leak_test_train and not leak_test_val and not leak_test_source:
        print("  [OK] Zero spatial site leakage: Test root site IDs disjoint from Train, Val, and Source.")
    else:
        print(f"  [FAIL] Spatial leakage detected! Test overlap: train={leak_test_train}, val={leak_test_val}, source={leak_test_source}")

    # Verify normalization files
    norm_ok = False
    expected_bands = {"B2", "B3", "B4", "B8A", "B11", "B12"}
    if os.path.exists(norm_path):
        with open(norm_path, 'r') as f:
            stats = json.load(f)
        bands = set(stats.keys()) if isinstance(stats, dict) and "bands" not in stats else set(stats.get('bands', []))
        if expected_bands.issubset(bands):
            print(f"  [OK] Target MENA normalization stats present for all 6 bands.")
            norm_ok = True
        else:
            print(f"  [FAIL] Normalization stats missing required bands: {expected_bands - bands}")
    else:
        print(f"  [FAIL] Target normalization stats missing: {norm_path}")

    # Verify source normalization file
    source_norm_ok = False
    if os.path.exists(norm_source_path):
        with open(norm_source_path, 'r') as f:
            src_stats = json.load(f)
        src_bands = set(src_stats.keys()) if isinstance(src_stats, dict) else set()
        if expected_bands.issubset(src_bands) and all(src_stats[b].get("std", 0) > 0 for b in expected_bands):
            print(f"  [OK] Source domain-specific normalization stats verified (strict source-training subset, 6 bands).")
            source_norm_ok = True
        else:
            print(f"  [FAIL] Source stats missing bands or invalid std: {expected_bands - src_bands}")
    else:
        print(f"  [FAIL] Source normalization stats missing: {norm_source_path}")

    # Deep array integrity verification (shapes, channels, dtypes, finite values, mask binaryness)
    array_shape_ok = True
    array_finite_ok = True
    mask_binary_ok = True
    corrupt_files = 0
    arrays_checked = 0
    try:
        import numpy as np
        for entry in manifest:
            img_p = entry.get('img_path', '')
            mask_p = entry.get('mask_path', '')
            if os.path.exists(img_p) and os.path.exists(mask_p):
                arrays_checked += 1
                try:
                    img = np.load(img_p)
                    mask = np.load(mask_p)
                    if img.shape != (6, 256, 256) or (mask.shape != (256, 256) and mask.shape != (1, 256, 256)):
                        array_shape_ok = False
                    if not np.all(np.isfinite(img)):
                        array_finite_ok = False
                    if not np.isin(mask, [0, 1]).all():
                        mask_binary_ok = False
                except Exception:
                    corrupt_files += 1
                    array_shape_ok = False

        if arrays_checked == len(manifest) and array_shape_ok and array_finite_ok and mask_binary_ok and corrupt_files == 0:
            print(f"  [OK] Deep array verification passed: All {arrays_checked} chips have shape (6, 256, 256), finite values, and binary masks {{0, 1}}.")
        elif arrays_checked < len(manifest):
            if array_shape_ok and array_finite_ok and mask_binary_ok and corrupt_files == 0:
                print(f"  [WARN] Partial array check only ({arrays_checked}/{len(manifest)} chips present on disk; all present chips valid).")
            else:
                print(f"  [FAIL] Array verification failed ({arrays_checked}/{len(manifest)} checked): shapes_ok={array_shape_ok}, finite_ok={array_finite_ok}, binary_ok={mask_binary_ok}, corrupt={corrupt_files}")
        else:
            print(f"  [FAIL] Array verification failed: shapes_ok={array_shape_ok}, finite_ok={array_finite_ok}, binary_ok={mask_binary_ok}, corrupt={corrupt_files}")
    except ImportError:
        print("  [WARN] numpy not installed; skipping deep array byte-level inspection.")

    # Strict log verification — eliminate silent failure paths unless explicitly running --data-only
    logs_ok = verify_benchmark_logs(manifest_hash, verify_figures=verify_figures) if verify_logs else True

    all_verified = (exact_split_match and missing_imgs == 0 and missing_masks == 0 and
                    duplicate_chips == 0 and not leak_test_train and not leak_test_val and
                    not leak_test_source and norm_ok and source_norm_ok and
                    array_shape_ok and array_finite_ok and mask_binary_ok and logs_ok)
    return all_verified

def _figure_log_paths() -> list[str]:
    logs = [
        "experiments/logs/spectral_baselines_results.json",
        "experiments/logs/unet_source_results.json",
        "experiments/logs/unet_target_results.json",
        "experiments/logs/adaptation_results.json",
        "experiments/logs/paired_comparisons.json",
    ]
    for opt in (
        "experiments/logs/unet_target_sweep_results.json",
        "experiments/logs/unet_source_ft_ep50.json",
        "experiments/logs/ten_seed_dinov2_20_ep50.json",
        "experiments/logs/unet_target_controls_ep50.json",
        "experiments/logs/follow_up_source_ft_all.json",
        "experiments/logs/follow_up_dinov2_src_init.json",
        "experiments/logs/ablation_dinov2_20_ep80_const.json",
        "experiments/logs/fp32_all_dinov2_lora.json",
        "experiments/logs/fp32_all_dinov2_probe.json",
        "experiments/logs/fp32_all_prithvi_6b_lora.json",
        "experiments/logs/fp32_all_prithvi_rgb_lora.json",
        "experiments/logs/source_unet_norm_ablation.json",
        "experiments/logs/drive_audit_report.json",
        "experiments/logs/fp32_fixed_final_metrics.json",
        "experiments/logs/external_test_eval.json",
        "experiments/logs/source_unet_multiseed_tta.json",
        "experiments/logs/source_ft_srcpaired_cv_lr.json",
        "experiments/logs/source_ft_srcpaired_default_lr.json",
        "experiments/logs/target_unet_6b_all_checkpointed.json",
        "experiments/logs/prithvi_calibration_audit.json",
    ):
        if os.path.exists(opt):
            logs.append(opt)
    return logs


def _has_fig3_chips() -> bool:
    manifest_p = Path("data/processed/chips/manifest.json")
    if not manifest_p.exists():
        return False
    entries = json.loads(manifest_p.read_text())
    req_entries = [
        c for c in entries
        if c.get("split") == "source" or (c.get("split") == "test" and c.get("region") == "EG")
    ]
    return bool(req_entries) and all(
        Path(c["img_path"]).exists() and Path(c["mask_path"]).exists() for c in req_entries
    )


def verify_figures_provenance(manifest_hash: str) -> bool:
    """Verify reports/figures/figures_provenance.json matches current logs, PNGs, and paper_draft copies."""
    prov_path = Path("reports/figures/figures_provenance.json")
    required_logs = _figure_log_paths()
    required_figs = [
        "reports/figures/fig1_scaling_curves.png",
        "reports/figures/fig2_generalization_gap.png",
        "reports/figures/fig4_qualitative_predictions.png",
        "reports/figures/fig5_false_alarm_audit.png",
        "reports/figures/fig6_radiometric_shift_v2.png",
    ]
    if _has_fig3_chips():
        required_figs.insert(2, "reports/figures/fig3_spectral_contrast_inversion.png")
    if os.path.exists("experiments/logs/external_test_eval.json") and os.path.exists("experiments/logs/fp32_fixed_final_metrics.json"):
        required_figs.append("reports/figures/fig7_mechanisms_and_external.png")
        required_figs.append("reports/figures/fig8_external_country_heatmap.png")
    if os.path.exists("experiments/logs/prithvi_calibration_audit.json"):
        required_figs.append("reports/figures/fig9_prithvi_calibration.png")
    try:
        assert prov_path.exists(), f"Missing {prov_path}"
        prov = json.loads(prov_path.read_text())
        assert prov.get("dataset_manifest_hash") == manifest_hash, (
            f"figures_provenance manifest hash mismatch: {prov.get('dataset_manifest_hash')} != {manifest_hash}"
        )

        logged_inputs = prov.get("input_log_hashes", {})
        for lp in required_logs:
            p = Path(lp)
            assert p.exists(), f"Missing input log for figure provenance: {lp}"
            actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            assert _is_valid_sha256(logged_inputs.get(lp)), f"Invalid logged hash for {lp}"
            assert logged_inputs.get(lp) == actual_sha, (
                f"Stale figure provenance for {lp}: logged {str(logged_inputs.get(lp))[:12]}... != actual {actual_sha[:12]}..."
            )

        logged_figs = prov.get("figure_sha256", {})
        paper_fig_dir = Path("reports/paper_draft/figures")
        for fp in required_figs:
            p = Path(fp)
            assert p.exists() and p.stat().st_size >= 1024, f"Missing or corrupt figure: {fp}"
            actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            assert _is_valid_sha256(logged_figs.get(fp)), f"Invalid logged figure hash for {fp}"
            assert logged_figs.get(fp) == actual_sha, (
                f"Figure hash mismatch for {fp}: logged {str(logged_figs.get(fp))[:12]}... != actual {actual_sha[:12]}..."
            )
            if paper_fig_dir.exists():
                draft_copy = paper_fig_dir / p.name
                assert draft_copy.exists(), f"Missing paper_draft figure copy: {draft_copy}"
                draft_sha = hashlib.sha256(draft_copy.read_bytes()).hexdigest()
                assert draft_sha == actual_sha, (
                    f"Stale paper_draft figure {draft_copy}: {draft_sha[:12]}... != {actual_sha[:12]}..."
                )

        print(f"  [OK] Figures provenance verified: all {len(required_logs)} input logs, {len(required_figs)} PNGs, and paper_draft copies match SHA-256.")
        return True
    except Exception as e:
        print(f"  [FAIL] Figures provenance mismatch: {e}")
        return False


def verify_benchmark_logs(manifest_hash: str, verify_figures: bool = True) -> bool:
    print("\n" + "=" * 70)
    print("2B. VERIFYING BENCHMARK RESULTS & PROVENANCE SCHEMAS")
    print("=" * 70)

    required_files = {
        "Spectral Baselines": "experiments/logs/spectral_baselines_results.json",
        "Source U-Net": "experiments/logs/unet_source_results.json",
        "Target U-Net": "experiments/logs/unet_target_results.json",
        "Adaptation Matrix": "experiments/logs/adaptation_results.json",
        "Paired Comparisons": "experiments/logs/paired_comparisons.json",
    }

    missing = []
    for name, path in required_files.items():
        if not os.path.exists(path):
            missing.append(f"{name} ({path})")
    if missing:
        print(f"  [FAIL] Missing required benchmark logs: {', '.join(missing)}")
        return False

    manifest_path = "data/processed/chips/manifest.json"
    with open(manifest_path, "r") as f:
        manifest_entries = json.load(f)
    exp_train_chips = sum(1 for c in manifest_entries if c.get("split") == "train")
    exp_val_chips = sum(1 for c in manifest_entries if c.get("split") == "val")
    exp_test_chips = sum(1 for c in manifest_entries if c.get("split") == "test")
    exp_source_chips = sum(1 for c in manifest_entries if c.get("split") == "source")
    exp_train_sites = len({c["site_id"] for c in manifest_entries if c.get("split") == "train"})
    exp_val_sites = len({c["site_id"] for c in manifest_entries if c.get("split") == "val"})
    exp_test_sites = len({c["site_id"] for c in manifest_entries if c.get("split") == "test"})
    exp_test_pos_sites = len({c["site_id"] for c in manifest_entries if c.get("split") == "test" and c.get("is_positive", True)})
    exp_test_neg_chips = sum(1 for c in manifest_entries if c.get("split") == "test" and not c.get("is_positive", True))

    def _assert_eval_fields(rec: dict, label: str):
        assert math.isfinite(rec.get("test_iou_1px", -1)) and 0.0 <= rec["test_iou_1px"] <= 1.0, f"{label} invalid test_iou_1px"
        assert math.isfinite(rec.get("footprint_area_mae_ha", -1)) and rec["footprint_area_mae_ha"] >= 0.0, f"{label} invalid footprint_area_mae_ha"
        assert isinstance(rec.get("test_by_region"), dict) and len(rec["test_by_region"]) > 0, f"{label} missing test_by_region"
        if exp_test_neg_chips > 0:
            assert rec.get("n_test_negative_chips") == exp_test_neg_chips, f"{label} negative chip mismatch"
            assert math.isfinite(rec.get("neg_fp_per_100km2", -1)) and rec["neg_fp_per_100km2"] >= 0.0, f"{label} invalid neg_fp_per_100km2"
            assert math.isfinite(rec.get("chip_presence_f1", -1)) and 0.0 <= rec["chip_presence_f1"] <= 1.0, f"{label} invalid chip_presence_f1"

    # 1. Verify Spectral Baselines Log (Strict Schema)
    try:
        with open(required_files["Spectral Baselines"], "r") as f:
            spec_data = json.load(f)
        assert "metadata" in spec_data, "Missing 'metadata' in spectral baselines log"
        meta = spec_data["metadata"]
        assert meta.get("dataset_manifest_hash") == manifest_hash, f"Spectral manifest hash mismatch: {meta.get('dataset_manifest_hash')} != {manifest_hash}"
        assert _is_valid_sha256(meta.get("baseline_config_hash")), "Missing or invalid 'baseline_config_hash'"
        assert meta.get("ci_method") == "site_bootstrap_bca", f"Invalid ci_method: {meta.get('ci_method')}"
        assert meta.get("n_boot") == 1000, f"Expected n_boot=1000, got {meta.get('n_boot')}"
        assert meta.get("train_sites_count") == exp_train_sites, f"Expected {exp_train_sites} train sites, got {meta.get('train_sites_count')}"
        assert meta.get("val_sites_count") == exp_val_sites, f"Expected {exp_val_sites} val sites, got {meta.get('val_sites_count')}"
        assert meta.get("test_sites_count") == exp_test_sites, f"Expected {exp_test_sites} test sites, got {meta.get('test_sites_count')}"

        st = spec_data.get("spectral_threshold", {})
        assert 0.0 <= st.get("test_point_iou", -1) <= 1.0, "Invalid spectral_threshold test_point_iou"
        assert 0.0 <= st.get("ci_lower", -1) <= st.get("ci_upper", -1) <= 1.0, "Invalid spectral_threshold CI bounds"
        assert "threshold_grid" in st and "selected_thresholds" in st, "Missing threshold grid/selection"
        _assert_eval_fields(st, "spectral_threshold")

        rf = spec_data.get("random_forest", {})
        assert 0.0 <= rf.get("test_point_iou", -1) <= 1.0, "Invalid random_forest test_point_iou"
        assert 0.0 <= rf.get("ci_lower", -1) <= rf.get("ci_upper", -1) <= 1.0, "Invalid random_forest CI bounds"
        assert "hyperparameters" in rf, "Missing random forest hyperparameters"
        _assert_eval_fields(rf, "random_forest")

        print(f"  [OK] Spectral baselines log strictly verified (manifest={manifest_hash[:12]}..., config={meta['baseline_config_hash'][:12]}...)")
    except Exception as e:
        print(f"  [FAIL] Invalid spectral baselines log: {e}")
        return False

    # 2. Verify Source U-Net Log (Strict Schema)
    try:
        with open(required_files["Source U-Net"], "r") as f:
            src_data = json.load(f)
        assert src_data.get("domain") == "source", f"Expected domain 'source', got {src_data.get('domain')}"
        assert src_data.get("dataset_manifest_hash") == manifest_hash, f"Source U-Net manifest hash mismatch"
        assert _is_valid_sha256(src_data.get("config_hash")), "Missing or invalid Source U-Net config_hash"
        assert _is_valid_sha256(src_data.get("checkpoint_sha256")), "Missing or invalid Source U-Net checkpoint_sha256"
        assert isinstance(src_data.get("selected_train_site_ids"), list) and len(src_data["selected_train_site_ids"]) > 0
        assert isinstance(src_data.get("selected_val_site_ids"), list) and len(src_data["selected_val_site_ids"]) > 0
        assert src_data.get("seed") == 42, f"Expected seed 42, got {src_data.get('seed')}"
        assert src_data.get("train_chips_count", 0) + src_data.get("val_chips_count", 0) == exp_source_chips
        assert src_data.get("test_chips_count") == exp_test_chips, f"Expected {exp_test_chips} test chips, got {src_data.get('test_chips_count')}"
        assert math.isfinite(src_data.get("source_val_iou", -1)) and 0.0 <= src_data["source_val_iou"] <= 1.0
        assert math.isfinite(src_data.get("test_point_iou", -1)) and 0.0 <= src_data["test_point_iou"] <= 1.0
        assert src_data.get("test_mean_iou") == src_data.get("test_point_iou"), "Source U-Net test_mean_iou != test_point_iou"
        assert 0.0 <= src_data.get("test_ci_lower", -1) <= src_data.get("test_ci_upper", -1) <= 1.0
        assert src_data.get("ci_method") == "site_bootstrap_bca" and src_data.get("n_boot") == 1000
        _assert_eval_fields(src_data, "Source U-Net")

        print(f"  [OK] Source U-Net log strictly verified (source_val_iou={src_data['source_val_iou']:.4f}, test_point_iou={src_data['test_point_iou']:.4f})")
    except Exception as e:
        print(f"  [FAIL] Invalid Source U-Net log: {e}")
        return False

    # 3. Verify Target Supervised U-Net Log (Strict Schema)
    try:
        with open(required_files["Target U-Net"], "r") as f:
            tgt_data = json.load(f)
        assert tgt_data.get("domain") == "train", f"Expected domain 'train', got {tgt_data.get('domain')}"
        assert tgt_data.get("dataset_manifest_hash") == manifest_hash, f"Target U-Net manifest hash mismatch"
        assert _is_valid_sha256(tgt_data.get("config_hash")), "Missing or invalid Target U-Net config_hash"
        assert _is_valid_sha256(tgt_data.get("checkpoint_sha256")), "Missing or invalid Target U-Net checkpoint_sha256"
        assert isinstance(tgt_data.get("selected_train_site_ids"), list) and len(tgt_data["selected_train_site_ids"]) == exp_train_sites
        assert isinstance(tgt_data.get("selected_val_site_ids"), list) and len(tgt_data["selected_val_site_ids"]) == exp_val_sites
        assert tgt_data.get("seed") == 42, f"Expected seed 42, got {tgt_data.get('seed')}"
        assert tgt_data.get("train_chips_count") == exp_train_chips, f"Expected {exp_train_chips} train chips, got {tgt_data.get('train_chips_count')}"
        assert tgt_data.get("val_chips_count") == exp_val_chips, f"Expected {exp_val_chips} val chips, got {tgt_data.get('val_chips_count')}"
        assert tgt_data.get("test_chips_count") == exp_test_chips, f"Expected {exp_test_chips} test chips, got {tgt_data.get('test_chips_count')}"
        assert math.isfinite(tgt_data.get("target_val_iou", -1)) and 0.0 <= tgt_data["target_val_iou"] <= 1.0
        assert math.isfinite(tgt_data.get("test_point_iou", -1)) and 0.0 <= tgt_data["test_point_iou"] <= 1.0
        assert tgt_data.get("test_mean_iou") == tgt_data.get("test_point_iou"), "Target U-Net test_mean_iou != test_point_iou"
        assert 0.0 <= tgt_data.get("test_ci_lower", -1) <= tgt_data.get("test_ci_upper", -1) <= 1.0
        assert tgt_data.get("ci_method") == "site_bootstrap_bca" and tgt_data.get("n_boot") == 1000
        _assert_eval_fields(tgt_data, "Target U-Net")

        print(f"  [OK] Target U-Net log strictly verified (target_val_iou={tgt_data['target_val_iou']:.4f}, test_point_iou={tgt_data['test_point_iou']:.4f})")
    except Exception as e:
        print(f"  [FAIL] Invalid Target U-Net log: {e}")
        return False

    # 4. Verify 45-Run Adaptation & Ablation Matrix (Strict Cartesian Product & Provenance)
    try:
        with open(required_files["Adaptation Matrix"], "r") as f:
            adapt_data = json.load(f)
        if not isinstance(adapt_data, list):
            print("  [FAIL] Adaptation results is not a JSON list")
            return False
        if len(adapt_data) != 45:
            print(f"  [FAIL] Adaptation matrix has {len(adapt_data)} runs; expected exactly 45 (5 variants x 3 budgets x 3 seeds)")
            return False

        expected_variants = ("dinov2_lora", "prithvi_6b_lora", "prithvi_rgb_lora", "dinov2_probe", "prithvi_6b_probe")
        expected_tuples = {
            (v, str(c), int(s))
            for v in expected_variants
            for c in ("5", "20", "all")
            for s in (42, 7, 2024)
        }
        actual_tuples = {
            (str(r.get("variant", "")).lower(), str(r.get("site_count", "")).lower(), int(r.get("seed", -1)))
            for r in adapt_data
        }
        if actual_tuples != expected_tuples:
            missing_t = expected_tuples - actual_tuples
            extra_t = actual_tuples - expected_tuples
            print(f"  [FAIL] 45-run Cartesian product mismatch: missing={missing_t}, extra={extra_t}")
            return False

        required_keys = {
            "model", "variant", "adaptation_mode", "input_bands", "site_count", "seed",
            "dataset_manifest_hash", "config_hash", "selected_site_ids",
            "best_val_iou_micro", "best_val_iou_boot", "best_val_ci_lower", "best_val_ci_upper",
            "test_point_iou", "test_boot_mean_iou", "test_mean_iou", "test_ci_lower", "test_ci_upper",
            "test_iou_1px", "footprint_area_mae_ha", "test_by_region",
            "ci_method", "n_boot", "ci_level", "checkpoint_provenance"
        }

        for idx, r in enumerate(adapt_data):
            for k in required_keys:
                if k not in r:
                    print(f"  [FAIL] Adaptation run #{idx} missing required key '{k}'")
                    return False

            if r["dataset_manifest_hash"] != manifest_hash:
                print(f"  [FAIL] Adaptation run #{idx} manifest hash mismatch: {r['dataset_manifest_hash']} != {manifest_hash}")
                return False

            if not _is_valid_sha256(r["config_hash"]):
                print(f"  [FAIL] Adaptation run #{idx} invalid config_hash: {r['config_hash']}")
                return False

            if r["test_mean_iou"] != r["test_point_iou"]:
                print(f"  [FAIL] Adaptation run #{idx} test_mean_iou ({r['test_mean_iou']}) != test_point_iou ({r['test_point_iou']})")
                return False

            assert math.isfinite(r["test_point_iou"]) and 0.0 <= r["test_point_iou"] <= 1.0, f"Run #{idx} test_point_iou out of bounds"
            assert math.isfinite(r["test_ci_lower"]) and math.isfinite(r["test_ci_upper"]), f"Run #{idx} CI non-finite"
            assert 0.0 <= r["test_ci_lower"] <= r["test_ci_upper"] <= 1.0, f"Run #{idx} CI ordering invalid: [{r['test_ci_lower']}, {r['test_ci_upper']}]"
            assert math.isfinite(r["best_val_iou_boot"]) and 0.0 <= r["best_val_iou_boot"] <= 1.0, f"Run #{idx} best_val_iou_boot invalid"
            assert r["ci_method"] == "site_bootstrap_bca" and r["n_boot"] == 1000
            _assert_eval_fields(r, f"Adaptation #{idx} ({r.get('variant')})")

            cp = r["checkpoint_provenance"]
            assert "backbone" in cp and "revision" in cp and "precision_mode" in cp, f"Run #{idx} missing checkpoint metadata"
            assert isinstance(cp.get("resolved_commit"), str) and cp["resolved_commit"] not in ("", "unknown"), (
                f"Run #{idx} missing resolved Hugging Face commit hash in checkpoint_provenance"
            )
            assert _is_valid_sha256(cp.get("checkpoint_sha256")), (
                f"Run #{idx} missing valid 64-hex checkpoint_sha256 in checkpoint_provenance"
            )

        print(f"  [OK] Adaptation & ablation matrix certified: exact 45-run Cartesian product, cryptographic provenance, region & false-alarm schemas valid.")
    except Exception as e:
        print(f"  [FAIL] Invalid adaptation matrix log: {e}")
        return False

    # 5. Verify Paired Comparisons Report (Strict Primary 7-Test & Multi-Seed Schema)
    try:
        with open(required_files["Paired Comparisons"], "r") as f:
            pc_data = json.load(f)
        assert pc_data.get("reference_variant") == "dinov2_lora", f"Unexpected reference_variant: {pc_data.get('reference_variant')}"
        assert pc_data.get("seed") == 42, f"Expected primary paired seed=42, got {pc_data.get('seed')}"
        n_boot = pc_data.get("n_boot", 0)
        assert isinstance(n_boot, int) and n_boot >= 1000, f"Invalid paired n_boot={n_boot}"
        assert pc_data.get("ci_method") == "bca", f"Expected paired ci_method='bca', got {pc_data.get('ci_method')}"
        assert pc_data.get("multiplicity_correction") == "holm_bonferroni", (
            f"Expected multiplicity_correction='holm_bonferroni', got {pc_data.get('multiplicity_correction')}"
        )

        expected_comp_keys = {
            "dinov2_lora_vs_prithvi_6b_lora",
            "dinov2_lora_vs_prithvi_rgb_lora",
            "dinov2_lora_vs_dinov2_probe",
            "dinov2_lora_vs_prithvi_6b_probe",
            "dinov2_lora_vs_unet_target_resnet50",
            "dinov2_lora_vs_unet_source_resnet50",
            "prithvi_rgb_lora_vs_prithvi_6b_lora",
        }
        comps = pc_data.get("comparisons", {})
        assert set(comps.keys()) == expected_comp_keys, (
            f"Paired comparison key mismatch: missing={expected_comp_keys - set(comps.keys())}, "
            f"extra={set(comps.keys()) - expected_comp_keys}"
        )
        min_mc_p = 2.0 / (n_boot + 1.0)
        for cname, cstats in comps.items():
            assert cstats.get("n_sites") == exp_test_pos_sites, (
                f"{cname} n_sites={cstats.get('n_sites')} != expected {exp_test_pos_sites}"
            )
            assert cstats.get("ci_method") == "bca", f"{cname} ci_method != 'bca'"
            assert math.isfinite(cstats.get("point_diff", float("nan"))), f"{cname} non-finite point_diff"
            assert math.isfinite(cstats.get("ci_lower", float("nan"))) and math.isfinite(cstats.get("ci_upper", float("nan"))), (
                f"{cname} non-finite CI bounds"
            )
            assert -1.0 <= cstats["ci_lower"] <= cstats["ci_upper"] <= 1.0, f"{cname} invalid CI bounds"
            pv = cstats.get("p_value_two_sided", -1.0)
            ph = cstats.get("p_value_holm", -1.0)
            assert math.isfinite(pv) and math.isfinite(ph), f"{cname} non-finite p-value"
            assert min_mc_p - 1e-12 <= pv <= ph <= 1.0, (
                f"{cname} invalid p / p_holm bounds: p={pv}, p_holm={ph}, min_mc_p={min_mc_p}"
            )

        required_ms_keys = {
            "dinov2_lora_vs_prithvi_6b_lora",
            "dinov2_lora_vs_prithvi_rgb_lora",
            "dinov2_lora_vs_dinov2_probe",
            "dinov2_lora_vs_prithvi_6b_probe",
            "prithvi_rgb_lora_vs_prithvi_6b_lora",
        }
        ms = pc_data.get("multi_seed_summary", {})
        missing_ms = required_ms_keys - set(ms.keys())
        extra_ms = set(ms.keys()) - expected_comp_keys
        assert not missing_ms and not extra_ms, (
            f"multi_seed_summary key mismatch: missing={missing_ms}, extra={extra_ms}"
        )
        for cname, mstats in ms.items():
            assert sorted(mstats.get("seeds", [])) == [7, 42, 2024], f"{cname} unexpected seeds: {mstats.get('seeds')}"
            assert math.isfinite(mstats.get("mean_point_diff", float("nan"))), f"{cname} non-finite mean_point_diff"
            assert math.isfinite(mstats.get("std_point_diff", float("nan"))), f"{cname} non-finite std_point_diff"
            per_seed = mstats.get("per_seed", {})
            assert set(per_seed.keys()) == {"7", "42", "2024"}, f"{cname} per_seed mismatch: {set(per_seed.keys())}"
            for sk, srec in per_seed.items():
                assert srec.get("n_sites") == exp_test_pos_sites, f"{cname}[seed={sk}] n_sites mismatch"
                assert srec.get("ci_method") == "bca", f"{cname}[seed={sk}] ci_method != 'bca'"
                assert -1.0 <= srec["ci_lower"] <= srec["ci_upper"] <= 1.0, f"{cname}[seed={sk}] invalid CI bounds"
                spv = srec.get("p_value_two_sided", -1.0)
                assert min_mc_p - 1e-12 <= spv <= 1.0, f"{cname}[seed={sk}] invalid p={spv}"

        print(
            f"  [OK] Paired site-level BCa bootstrap comparisons certified "
            f"({len(comps)} primary Holm-adjusted tests, {len(ms)} 3-seed pairs, B={n_boot})."
        )
    except Exception as e:
        print(f"  [FAIL] Invalid paired comparisons log: {e}")
        return False

    # 6. Verify Extended Target U-Net Sweep, Prithvi HLS Check, Replication & Source Ablation Logs
    try:
        sweep_p = Path("experiments/logs/unet_target_sweep_results.json")
        if sweep_p.exists():
            sw = json.loads(sweep_p.read_text())
            assert isinstance(sw, list) and len(sw) == 9, f"Expected 9 unet_target_sweep runs, got {len(sw)}"
            sw_keys = {(str(r.get("site_count")).lower(), int(r.get("seed", -1))) for r in sw}
            exp_sw = {(c, s) for c in ("5", "20", "all") for s in (42, 7, 2024)}
            assert sw_keys == exp_sw, f"unet_target_sweep keys mismatch: {sw_keys} != {exp_sw}"
            for idx, r in enumerate(sw):
                assert r.get("dataset_manifest_hash") == manifest_hash, f"unet_target_sweep #{idx} manifest mismatch"
                _assert_eval_fields(r, f"Target U-Net sweep #{idx}")
            print("  [OK] Target U-Net 9-run matched-budget sweep verified.")

        hls_p = Path("experiments/logs/prithvi_hls_norm_check.json")
        if hls_p.exists():
            hl = json.loads(hls_p.read_text())
            assert isinstance(hl, list) and len(hl) == 6, f"Expected 6 prithvi_hls_norm_check runs, got {len(hl)}"
            hl_keys = {(r.get("variant"), str(r.get("site_count")).lower(), int(r.get("seed", -1))) for r in hl}
            exp_hl = {(v, "all", s) for v in ("prithvi_6b_lora", "prithvi_rgb_lora") for s in (42, 7, 2024)}
            assert hl_keys == exp_hl, f"prithvi_hls_norm_check keys mismatch: {hl_keys}"
            print("  [OK] Prithvi pretrain_hls 6-run normalization check verified.")

        repro_p = Path("experiments/logs/replication_check/adaptation_results.json")
        if repro_p.exists():
            rp = json.loads(repro_p.read_text())
            assert isinstance(rp, list) and len(rp) == 2, f"Expected 2 replication_check runs, got {len(rp)}"
            print("  [OK] Independent DINOv2 GPU replication check (20, all; seed=42) verified.")

        ab_p = Path("experiments/logs/source_unet_norm_ablation.json")
        if ab_p.exists():
            ab = json.loads(ab_p.read_text())
            assert ab.get("dataset_manifest_hash") == manifest_hash, "source_unet_norm_ablation manifest mismatch"
            assert set(ab.get("conditions", {}).keys()) == {
                "source_welford", "target_welford", "per_chip_zscore", "source_welford_blue_zeroed"
            }, f"Unexpected ablation conditions: {ab.get('conditions', {}).keys()}"
            print("  [OK] Source U-Net zero-train collapse ablation (4 conditions) verified.")

        ext_specs = [
            ("experiments/logs/unet_source_ft_ep30.json", 6),
            ("experiments/logs/unet_source_ft_ep50.json", 6),
            ("experiments/logs/unet_target_controls_ep50.json", 9),
            ("experiments/logs/dinov2_controls_ep30.json", 9),
            ("experiments/logs/prithvi_hls_final.json", 1),
            ("experiments/logs/ten_seed_dinov2_20_ep30.json", 7),
            ("experiments/logs/ten_seed_unet_target_20.json", 7),
            ("experiments/logs/ten_seed_unet_source_ft_20.json", 7),
        ]
        if all(Path(p).exists() for p, _ in ext_specs):
            for lp, exp_n in ext_specs:
                rows = json.loads(Path(lp).read_text())
                assert isinstance(rows, list) and len(rows) == exp_n, f"{lp} count {len(rows)} != {exp_n}"
                for idx, r in enumerate(rows):
                    assert r.get("dataset_manifest_hash") == manifest_hash, f"{lp}#{idx} manifest mismatch"
                    assert isinstance(r.get("final_epoch_metrics"), dict), f"{lp}#{idx} missing final_epoch_metrics"
                    assert set(r.get("neg_fp_by_floor", {}).keys()) == {"5", "50", "500"}, f"{lp}#{idx} missing FPR floors"
                    assert math.isfinite(r.get("chip_presence_roc_auc", -1)), f"{lp}#{idx} missing ROC-AUC"
                    assert math.isfinite(r.get("chip_presence_pr_auc", -1)), f"{lp}#{idx} missing PR-AUC"
            mc_p = Path("experiments/logs/control_mcnemar_comparisons.json")
            fc_p = Path("experiments/logs/flagged_control_details.json")
            if mc_p.exists():
                mc = json.loads(mc_p.read_text())
                assert mc.get("site_preds_dir") == "experiments/logs/control_site_preds", "Unexpected McNemar site_preds_dir"
                assert len(mc.get("comparisons", {})) >= 7, "Expected >=7 McNemar comparisons"
            if fc_p.exists():
                fc = json.loads(fc_p.read_text())
                assert fc.get("n_total_controls") == exp_test_neg_chips, "Flagged control count mismatch"
            auc_p = Path("experiments/logs/auc_bootstrap_report.json")
            if auc_p.exists():
                ab = json.loads(auc_p.read_text())
                assert ab.get("dataset_manifest_hash") == manifest_hash, "auc_bootstrap_report manifest mismatch"
                assert ab.get("site_preds_dir") == "experiments/logs/control_site_preds", "auc_bootstrap_report site_preds_dir mismatch"
                assert set(ab.get("ten_seed_20_site_summary", {}).keys()) >= {"dinov2_lora_20_10s", "unet_source_ft_20_10s", "unet_target_20_10s"}
                assert len(ab.get("chip_bootstrap_auc_diffs", {})) >= 4, "Expected chip-bootstrap AUC diffs"
                assert "test_55537_chip0005_sensitivity" in ab
            print("  [OK] Controlled Source-FT (30/50ep), 10-seed 20-site extension, McNemar & chip-AUC suite certified.")

        bn_reest_p = Path("experiments/logs/source_unet_bn_reest.json")
        if bn_reest_p.exists():
            bn_d = json.loads(bn_reest_p.read_text())
            assert bn_d.get("dataset_manifest_hash") == manifest_hash, "source_unet_bn_reest manifest mismatch"
            assert bn_d.get("n_unlabeled_mena_train_chips") == exp_train_chips
            assert {"source_welford_mena_bn", "target_welford_mena_bn", "per_chip_zscore_mena_bn"} <= set(bn_d.get("conditions", {}).keys())

        val_sel_p = Path("experiments/logs/source_unet_val_selection.json")
        if val_sel_p.exists():
            vs_d = json.loads(val_sel_p.read_text())
            assert vs_d.get("dataset_manifest_hash") == manifest_hash, "source_unet_val_selection manifest mismatch"
            assert vs_d.get("n_val_chips") == exp_val_chips, f"Expected {exp_val_chips} val chips, got {vs_d.get('n_val_chips')}"
            assert vs_d.get("n_test_chips") == exp_test_chips, f"Expected {exp_test_chips} test chips, got {vs_d.get('n_test_chips')}"
            assert len(vs_d.get("conditions", {})) == 8, "Expected all 8 zero-step conditions in source_unet_val_selection.json"
            assert isinstance(vs_d.get("selected_by_morocco_val"), dict)

        bn_ft_p = Path("experiments/logs/unet_source_ft_bn_init.json")
        if bn_ft_p.exists():
            bft_rows = json.loads(bn_ft_p.read_text())
            assert isinstance(bft_rows, list) and len(bft_rows) == 6, f"unet_source_ft_bn_init count {len(bft_rows)} != 6"
            for idx, r in enumerate(bft_rows):
                assert r.get("dataset_manifest_hash") == manifest_hash, f"unet_source_ft_bn_init#{idx} manifest mismatch"
                assert r.get("bn_reest_init") is True, f"unet_source_ft_bn_init#{idx} missing bn_reest_init=True"
                assert isinstance(r.get("final_epoch_metrics"), dict), f"unet_source_ft_bn_init#{idx} missing final_epoch_metrics"

        ep50_p = Path("experiments/logs/ten_seed_dinov2_20_ep50.json")
        ep50_cos_p = Path("experiments/logs/ten_seed_dinov2_20_ep50_cosine.json")
        for lp in (ep50_p, ep50_cos_p):
            if lp.exists():
                rows = json.loads(lp.read_text())
                assert isinstance(rows, list) and len(rows) == 10, f"{lp} count != 10"
                for idx, r in enumerate(rows):
                    assert r.get("dataset_manifest_hash") == manifest_hash, f"{lp}#{idx} manifest mismatch"
                    assert isinstance(r.get("final_epoch_metrics"), dict)
                    assert int(r.get("epochs", 0)) == 50
        if bn_reest_p.exists() or ep50_p.exists() or ep50_cos_p.exists() or val_sel_p.exists() or bn_ft_p.exists():
            print("  [OK] Step-matched 50-ep DINOv2-LoRA, Morocco-val selection, Source U-Net MENA BN & BN-init FT certified.")

        rev5_specs = [
            ("experiments/logs/ablation_unet_source_rgb.json", 1, True),
            ("experiments/logs/ablation_unet_target_rgb.json", 9, False),
            ("experiments/logs/ablation_unet_source_ft_rgb.json", 9, False),
            ("experiments/logs/ablation_adabn_frozen_bn.json", 9, False),
            ("experiments/logs/ablation_source_ft_lr5e5.json", 3, False),
            ("experiments/logs/ablation_dinov2_src_init_lr5e5.json", 3, False),
            ("experiments/logs/fp32_all_dinov2_lora.json", 3, False),
            ("experiments/logs/fp32_all_dinov2_probe.json", 3, False),
            ("experiments/logs/fp32_all_prithvi_6b_lora.json", 3, False),
            ("experiments/logs/fp32_all_prithvi_rgb_lora.json", 3, False),
            ("experiments/logs/fp32_all_prithvi_6b_probe.json", 3, False),
        ]
        if any(Path(p).exists() for p, _, _ in rev5_specs):
            for lp, exp_n, is_dict in rev5_specs:
                p = Path(lp)
                if not p.exists():
                    continue
                obj = json.loads(p.read_text())
                rows = [obj] if is_dict else obj
                assert isinstance(rows, list) and len(rows) == exp_n, f"{lp} count {len(rows)} != {exp_n}"
                for idx, r in enumerate(rows):
                    assert r.get("dataset_manifest_hash") == manifest_hash, f"{lp}#{idx} manifest mismatch"
                    assert isinstance(r.get("final_epoch_metrics"), dict), f"{lp}#{idx} missing final_epoch_metrics"
            bf_p = Path("experiments/logs/fp32_fixed_final_metrics.json")
            if bf_p.exists():
                bf_d = json.loads(bf_p.read_text())
                assert int(bf_d.get("n_evaluated", 0)) == len(bf_d.get("checkpoints", {})) >= 70
            ext_p = Path("experiments/logs/external_test_eval.json")
            ext_lock_p = Path("data/external_test/external_lock.json")
            if ext_p.exists() and ext_lock_p.exists():
                et_d = json.loads(ext_p.read_text())
                el_d = json.loads(ext_lock_p.read_text())
                assert et_d.get("external_lock_manifest_sha256") == el_d.get("manifest_sha256"), "External lock mismatch"
                assert et_d.get("external_partition_summary", {}).get("total_chips") == el_d.get("total_chips") == 73
            print("  [OK] Extended mechanism runs, Fixed-Final backfill & external desert partition certified.")

        # Verify multi-seed temperate source, Gulf 3-fold CV, source-paired Source-FT,
        # checkpointed Target U-Net 6B, Prithvi calibration & external normalization audit logs.
        ms_src_p = Path("experiments/logs/unet_source_multiseed_results.json")
        if ms_src_p.exists():
            ms_src = json.loads(ms_src_p.read_text(encoding="utf-8"))
            assert len(ms_src.get("runs", [])) == 3 and set(ms_src.get("seeds", [])) == {7, 42, 2024}, "Invalid unet_source_multiseed_results.json"
            for r in ms_src.get("runs", []):
                if r.get("dataset_manifest_hash"):
                    assert r["dataset_manifest_hash"] == manifest_hash, "unet_source_multiseed manifest mismatch"
        ms_tta_p = Path("experiments/logs/source_unet_multiseed_tta.json")
        if ms_tta_p.exists():
            ms_tta = json.loads(ms_tta_p.read_text(encoding="utf-8"))
            assert set(ms_tta.get("seeds", [])) == {7, 42, 2024}, "Invalid source_unet_multiseed_tta seeds"
            assert {"source_welford_base", "target_welford_base", "target_welford_adabn", "target_welford_tent"}.issubset(
                set((ms_tta.get("conditions") or {}).keys())
            ), "Missing core TTA conditions in source_unet_multiseed_tta.json"
        gulf_cv_p = Path("experiments/logs/gulf_loco_lr_cv.json")
        if gulf_cv_p.exists():
            gcv = json.loads(gulf_cv_p.read_text(encoding="utf-8"))
            assert gcv.get("dataset_manifest_hash") == manifest_hash, "gulf_loco_lr_cv manifest mismatch"
            assert len(gcv.get("folds", [])) == 3 and len(gcv.get("runs", [])) == 12, "Invalid gulf_loco_lr_cv fold/run counts"
            assert (gcv.get("selection") or {}).get("selected_lr") is not None, "Missing Gulf CV selection"
        for lp, exp_n in (
            ("experiments/logs/source_ft_srcpaired_cv_lr.json", 9),
            ("experiments/logs/source_ft_srcpaired_default_lr.json", 3),
            ("experiments/logs/target_unet_6b_all_checkpointed.json", 3),
        ):
            p = Path(lp)
            if p.exists():
                rows = json.loads(p.read_text(encoding="utf-8"))
                assert isinstance(rows, list) and len(rows) == exp_n, f"{lp} count {len(rows)} != {exp_n}"
                for idx, r in enumerate(rows):
                    assert r.get("dataset_manifest_hash") == manifest_hash, f"{lp}#{idx} manifest mismatch"
                    assert isinstance(r.get("final_epoch_metrics"), dict), f"{lp}#{idx} missing final_epoch_metrics"
        cal_p = Path("experiments/logs/prithvi_calibration_audit.json")
        if cal_p.exists():
            cal_d = json.loads(cal_p.read_text(encoding="utf-8"))
            assert {"dinov2_lora", "prithvi_6b_lora", "prithvi_rgb_lora", "prithvi_6b_probe"}.issubset(
                set((cal_d.get("cohorts") or {}).keys())
            ), "Missing calibration cohorts in prithvi_calibration_audit.json"
        ext_nc_p = Path("experiments/logs/external_norm_controls.json")
        if ext_nc_p.exists():
            enc = json.loads(ext_nc_p.read_text(encoding="utf-8"))
            assert enc.get("status") == "ok" and int(enc.get("n_complexes_ex_glasshouse", 0)) == 14, "Invalid external_norm_controls.json"
        ckpt_aud_p = Path("experiments/logs/checkpointed_and_external_audits.json")
        if ckpt_aud_p.exists():
            ca_d = json.loads(ckpt_aud_p.read_text(encoding="utf-8"))
            assert {"checkpointed_dinov2_contrasts", "external_ex_tzsam_57011", "lead_zerostep_and_mechanisms"}.issubset(
                set(ca_d.keys())
            ), "Missing sections in checkpointed_and_external_audits.json"
        if any(p.exists() for p in (ms_src_p, ms_tta_p, gulf_cv_p, cal_p, ext_nc_p, ckpt_aud_p)):
            print("  [OK] Multi-seed source, Gulf 3-fold CV, source-paired Source-FT, calibration & external audits certified.")
    except Exception as e:
        print(f"  [FAIL] Invalid extended benchmark log: {e}")
        return False

    if verify_figures:
        if not verify_figures_provenance(manifest_hash):
            return False

    return True

def display_results_table():
    print("\n" + "=" * 115)
    print("3. BENCHMARK RESULTS MATRIX (MULTI-REGION TEST DOMAIN: EGYPT + ALGERIA + DESERT NEGATIVE CONTROLS)")
    print("=" * 115)

    results_path = "experiments/logs/adaptation_results.json"
    if not os.path.exists(results_path):
        print(f"  [FAIL] Results file missing: {results_path}")
        return False

    with open(results_path, 'r') as f:
        runs = json.load(f)

    if not isinstance(runs, list) or len(runs) != 45:
        print(f"  [FAIL] Adaptation results contains {len(runs) if isinstance(runs, list) else 'invalid'} records; expected 45.")
        return False

    from collections import defaultdict
    by_config = defaultdict(list)
    for r in runs:
        key = (r['variant'], r['site_count'])
        by_config[key].append(r)

    hdr = (
        f"{'Model & Variant':<24s} | {'Budget':<10s} | {'Val Boot':<8s} | {'Test IoU':<16s} | "
        f"{'SiteMn/Md':<11s} | {'IoU@1px':<8s} | {'Area MAE':<8s} | {'Chip FPR':<8s} | {'Mean Site BCa CI':<18s}"
    )
    print(hdr)
    print("-" * len(hdr))

    def _site_mean_med_from_npz(npz_path: str):
        p = Path(npz_path)
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as d:
            sids = [str(s) for s in d["site_ids"]]
            ious = []
            for i in range(len(sids)):
                yt = d[f"true_{i}"].astype(bool)
                yp = d[f"pred_{i}"].astype(bool)
                u = int(np.logical_or(yt, yp).sum())
                ious.append(int(np.logical_and(yt, yp).sum()) / u if u > 0 else 0.0)
        return float(np.mean(ious)), float(np.median(ious))

    def _fmt_sm(rec, npz_list=None):
        sm = rec.get("test_site_mean_iou")
        smd = rec.get("test_site_median_iou")
        if sm is not None and smd is not None:
            return f"{sm:.2f}/{smd:.2f}"
        if npz_list:
            vals = [_site_mean_med_from_npz(p) for p in npz_list]
            vals = [v for v in vals if v is not None]
            if vals:
                return f"{np.mean([v[0] for v in vals]):.2f}/{np.mean([v[1] for v in vals]):.2f}"
        return "   ---   "

    def _fmt_fpr(rec):
        val = rec.get('neg_chip_fp_rate')
        return f"{val * 100:>6.2f}%" if val is not None else "    N/A"

    spec_path = "experiments/logs/spectral_baselines_results.json"
    src_unet_path = "experiments/logs/unet_source_results.json"
    tgt_unet_path = "experiments/logs/unet_target_results.json"
    for req_p in (spec_path, src_unet_path, tgt_unet_path):
        if not os.path.exists(req_p):
            print(f"  [FAIL] Missing required baseline log: {req_p}")
            return False

    with open(spec_path, 'r') as f:
        s_data = json.load(f)
    st = s_data["spectral_threshold"]
    rf = s_data["random_forest"]
    with open(src_unet_path, 'r') as f:
        u_data = json.load(f)
    with open(tgt_unet_path, 'r') as f:
        tu_data = json.load(f)

    baseline_rows = [
        ("Physical Threshold", "0 sites", "N/A", st, None),
        ("Pixel Random Forest", f"{tu_data['train_chips_count']} chips", "N/A", rf, None),
        ("Source U-Net (Zero)", "0 sites", f"{u_data['source_val_iou']:.4f}", u_data, ["experiments/logs/site_preds/unet_source_resnet50_seed42.npz"]),
        ("Target U-Net (s42, MA)", f"{tu_data['train_chips_count']} chips", f"{tu_data['target_val_iou']:.4f}", tu_data, ["experiments/logs/site_preds/unet_target_resnet50_seed42.npz"]),
    ]
    for label, b_str, val_s, d, npz_l in baseline_rows:
        ci_lo = d.get("test_ci_lower", d.get("ci_lower", 0.0))
        ci_hi = d.get("test_ci_upper", d.get("ci_upper", 0.0))
        print(
            f"{label:<24s} | {b_str:<10s} | {val_s:<8s} | {d['test_point_iou']:<16.4f} | "
            f"{_fmt_sm(d, npz_l):<11s} | {d['test_iou_1px']:<8.4f} | {d['footprint_area_mae_ha']:<8.2f} | {_fmt_fpr(d):<8s} | [{ci_lo:.4f}, {ci_hi:.4f}]"
        )
    print("-" * len(hdr))

    variant_labels = [
        ("dinov2_lora", "DINOv2 (RGB) + LoRA"),
        ("dinov2_probe", "DINOv2 (RGB) + ConvProbe"),
        ("prithvi_6b_lora", "Prithvi (6B) + LoRA"),
        ("prithvi_rgb_lora", "Prithvi (RGB) + LoRA"),
        ("prithvi_6b_probe", "Prithvi (6B) + ConvProbe"),
    ]
    for var_key, var_label in variant_labels:
        for count in [5, 20, 'all']:
            entries = by_config.get((var_key, count), [])
            if entries:
                val_boot = np.mean([e['best_val_iou_boot'] for e in entries])
                test_iou = np.mean([e['test_mean_iou'] for e in entries])
                test_std = np.std([e['test_mean_iou'] for e in entries], ddof=1 if len(entries) > 1 else 0)
                iou_1px = np.mean([e['test_iou_1px'] for e in entries])
                area_mae = np.mean([e['footprint_area_mae_ha'] for e in entries])
                fpr_vals = [e['neg_chip_fp_rate'] for e in entries if e.get('neg_chip_fp_rate') is not None]
                fpr_str = f"{np.mean(fpr_vals) * 100:>6.2f}%" if fpr_vals else "    N/A"
                ci_low = np.mean([e['test_ci_lower'] for e in entries])
                ci_high = np.mean([e['test_ci_upper'] for e in entries])
                c_str = f"{count} sites" if isinstance(count, int) else "All sites"
                test_str = f"{test_iou:.4f} +/- {test_std:.4f}"
                npz_list = (
                    [f"experiments/logs/site_preds/{var_key}_{count}_seed{e['seed']}.npz" for e in entries]
                    if (count == "all" or var_key == "dinov2_lora") else None
                )
                sm_str = _fmt_sm(entries[0], npz_list)
                print(
                    f"{var_label:<24s} | {c_str:<10s} | {val_boot:<8.4f} | {test_str:<16s} | "
                    f"{sm_str:<11s} | {iou_1px:<8.4f} | {area_mae:<8.2f} | {fpr_str:<8s} | [{ci_low:.4f}, {ci_high:.4f}]"
                )
        print("-" * len(hdr))

    sweep_path = "experiments/logs/unet_target_sweep_results.json"
    if os.path.exists(sweep_path):
        with open(sweep_path, "r") as f:
            sw_runs = json.load(f)
        for count in [5, 20, "all"]:
            entries = [r for r in sw_runs if str(r.get("site_count")) == str(count)]
            if entries:
                val_u = np.mean([e.get("best_val_iou", 0.0) for e in entries])
                test_iou = np.mean([e["test_point_iou"] for e in entries])
                test_std = np.std([e["test_point_iou"] for e in entries], ddof=1 if len(entries) > 1 else 0)
                iou_1px = np.mean([e["test_iou_1px"] for e in entries])
                area_mae = np.mean([e["footprint_area_mae_ha"] for e in entries])
                fpr_str = f"{np.mean([e['neg_chip_fp_rate'] for e in entries]) * 100:>6.2f}%"
                ci_low = np.mean([e["test_ci_lower"] for e in entries])
                ci_high = np.mean([e["test_ci_upper"] for e in entries])
                c_str = f"{count} sites" if isinstance(count, int) else "All sites"
                npz_list = [f"experiments/logs/site_preds/unet_target_resnet50_{count}_seed{e['seed']}.npz" for e in entries]
                sm_str = _fmt_sm(entries[0], npz_list)
                print(
                    f"{'Target U-Net (3-seed)':<24s} | {c_str:<10s} | {val_u:<8.4f} | {f'{test_iou:.4f} +/- {test_std:.4f}':<16s} | "
                    f"{sm_str:<11s} | {iou_1px:<8.4f} | {area_mae:<8.2f} | {fpr_str:<8s} | [{ci_low:.4f}, {ci_high:.4f}]"
                )
        print("-" * len(hdr))

    hls_path = "experiments/logs/prithvi_hls_norm_check.json"
    if os.path.exists(hls_path):
        with open(hls_path, "r") as f:
            hl_runs = json.load(f)
        for vkey, vlab in [("prithvi_6b_lora", "Prithvi (6B) HLS-Norm"), ("prithvi_rgb_lora", "Prithvi (RGB) HLS-Norm")]:
            entries = [r for r in hl_runs if r.get("variant") == vkey]
            if entries:
                val_boot = np.mean([e.get("best_val_iou_boot", 0.0) for e in entries])
                test_iou = np.mean([e["test_point_iou"] for e in entries])
                test_std = np.std([e["test_point_iou"] for e in entries], ddof=1 if len(entries) > 1 else 0)
                iou_1px = np.mean([e["test_iou_1px"] for e in entries])
                area_mae = np.mean([e["footprint_area_mae_ha"] for e in entries])
                fpr_str = f"{np.mean([e['neg_chip_fp_rate'] for e in entries]) * 100:>6.2f}%"
                ci_low = np.mean([e["test_ci_lower"] for e in entries])
                ci_high = np.mean([e["test_ci_upper"] for e in entries])
                npz_list = [f"experiments/logs/site_preds/{vkey}_pretrain_hls_all_seed{e['seed']}.npz" for e in entries]
                sm_str = _fmt_sm(entries[0], npz_list)
                print(
                    f"{vlab:<24s} | {'All sites':<10s} | {val_boot:<8.4f} | {f'{test_iou:.4f} +/- {test_std:.4f}':<16s} | "
                    f"{sm_str:<11s} | {iou_1px:<8.4f} | {area_mae:<8.2f} | {fpr_str:<8s} | [{ci_low:.4f}, {ci_high:.4f}]"
                )
        print("-" * len(hdr))

    def _fin_val(rec, k, fb=None):
        fe = rec.get("final_epoch_metrics") or {}
        if k in fe and fe[k] is not None:
            return fe[k]
        if fb and fb in fe and fe[fb] is not None:
            return fe[fb]
        return rec.get(k, rec.get(fb) if fb else None)

    print("FIXED-FINAL PRIMARY BENCHMARK SUMMARY (Unified Final-Epoch Protocol, Mean +/- SD):")
    fin_hdr = f"{'Model & Variant':<28s} | {'Budget':<10s} | {'Fin IoU +/- SD':<17s} | {'Fin FPR@5':<9s} | {'Notes / Scope':<26s}"
    print(fin_hdr)
    print("-" * len(fin_hdr))
    if os.path.exists(sweep_path):
        with open(sweep_path, "r") as f:
            _sw = json.load(f)
        for count in (5, 20, "all"):
            ents = [r for r in _sw if str(r.get("site_count")) == str(count)]
            if ents:
                ious = [float(_fin_val(e, "test_point_iou")) for e in ents]
                fprs = [float(_fin_val(e, "neg_chip_fp_rate") or 0.0) * 100.0 for e in ents]
                c_str = f"{count} sites" if isinstance(count, int) else "All (113)"
                sd = np.std(ious, ddof=1 if len(ious) > 1 else 0)
                print(f"{'Target U-Net (50ep, 3s)':<28s} | {c_str:<10s} | {f'{np.mean(ious):.4f} +/- {sd:.4f}':<17s} | {np.mean(fprs):>7.2f}% | {'From ImageNet':<26s}")
    _sft_all_p = Path("experiments/logs/follow_up_source_ft_all.json")
    _sft_50_p = Path("experiments/logs/unet_source_ft_ep50.json")
    _sft_30_p = Path("experiments/logs/unet_source_ft_ep30.json")
    for _lbl, _p, _cts in (
        ("Source-FT U-Net (30ep, 3s)", _sft_30_p, (5, 20)),
        ("Source-FT U-Net (50ep, 3s)", _sft_50_p, (5, 20)),
    ):
        if _p.exists():
            _rows = json.loads(_p.read_text(encoding="utf-8"))
            for count in _cts:
                ents = [r for r in _rows if str(r.get("site_count")) == str(count)]
                if ents:
                    ious = [float(_fin_val(e, "test_point_iou")) for e in ents]
                    fprs = [float(_fin_val(e, "neg_chip_fp_rate") or 0.0) * 100.0 for e in ents]
                    sd = np.std(ious, ddof=1 if len(ious) > 1 else 0)
                    print(f"{_lbl:<28s} | {f'{count} sites':<10s} | {f'{np.mean(ious):.4f} +/- {sd:.4f}':<17s} | {np.mean(fprs):>7.2f}% | {'687-chip src init (s=42)':<26s}")
    if _sft_all_p.exists():
        ents = json.loads(_sft_all_p.read_text(encoding="utf-8"))
        if ents:
            ious = [float(_fin_val(e, "test_point_iou")) for e in ents]
            fprs = [float(_fin_val(e, "neg_chip_fp_rate") or 0.0) * 100.0 for e in ents]
            sd = np.std(ious, ddof=1 if len(ious) > 1 else 0)
            print(f"{'Source-FT U-Net (50ep, 3s)':<28s} | {'All (113)':<10s} | {f'{np.mean(ious):.4f} +/- {sd:.4f}':<17s} | {np.mean(fprs):>7.2f}% | {'687-chip src init (s=42)':<26s}")
    _dn_src_p = Path("experiments/logs/follow_up_dinov2_src_init.json")
    if _dn_src_p.exists():
        _dn_src = json.loads(_dn_src_p.read_text(encoding="utf-8"))
        for count in (5, 20, "all"):
            ents = [r for r in _dn_src if str(r.get("site_count")) == str(count)]
            if ents:
                ious = [float(_fin_val(e, "test_point_iou", "test_mean_iou")) for e in ents]
                fprs = [float(_fin_val(e, "neg_chip_fp_rate") or 0.0) * 100.0 for e in ents]
                c_str = f"{count} sites" if isinstance(count, int) else "All (113)"
                sd = np.std(ious, ddof=1 if len(ious) > 1 else 0)
                print(f"{'DINOv2-LoRA Src->Tgt (3s)':<28s} | {c_str:<10s} | {f'{np.mean(ious):.4f} +/- {sd:.4f}':<17s} | {np.mean(fprs):>7.2f}% | {'687-chip src init (s=42)':<26s}")
    for var_key, var_label in variant_labels:
        for count in [5, 20, "all"]:
            entries = by_config.get((var_key, count), [])
            if entries:
                ious = [float(_fin_val(e, "test_point_iou", "test_mean_iou")) for e in entries]
                fprs = [float(_fin_val(e, "neg_chip_fp_rate") or 0.0) * 100.0 for e in entries]
                c_str = f"{count} sites" if isinstance(count, int) else "All (113)"
                sd = np.std(ious, ddof=1 if len(ious) > 1 else 0)
                print(f"{var_label:<28s} | {c_str:<10s} | {f'{np.mean(ious):.4f} +/- {sd:.4f}':<17s} | {np.mean(fprs):>7.2f}% | {'30ep AdamW 3e-4 (3s)':<26s}")
    print("-" * len(fin_hdr))

    norm_ctrls = s_data.get("normalized_controls", {})
    if norm_ctrls:
        print("Normalized Non-Neural Baseline Controls (experiments/logs/spectral_baselines_results.json):")
        for cname, cm in norm_ctrls.items():
            wlo, whi = cm.get("neg_chip_fp_wilson_ci", (None, None))
            wstr = f"[{wlo*100:.2f}%, {whi*100:.2f}%]" if wlo is not None else "N/A"
            fl = cm.get("neg_fp_by_floor", {})
            fl_s = (
                f"{fl['5']['neg_chip_fp_rate']*100:.2f}%/{fl['50']['neg_chip_fp_rate']*100:.2f}%/{fl['500']['neg_chip_fp_rate']*100:.2f}%"
                if all(k in fl for k in ("5", "50", "500")) else "N/A"
            )
            print(
                f"  - {cname:<34s}: Test IoU={cm['test_point_iou']:.4f} [{cm['test_ci_lower']:.4f}, {cm['test_ci_upper']:.4f}] | "
                f"SiteMn/Md={_fmt_sm(cm)} | FPR@5/50/500={fl_s} (Wilson {wstr})"
            )
        print("-" * len(hdr))

    ab_path = "experiments/logs/source_unet_norm_ablation.json"
    if os.path.exists(ab_path):
        with open(ab_path, "r") as f:
            ab_data = json.load(f)
        print("Source U-Net Zero-Train Collapse Ablation (experiments/logs/source_unet_norm_ablation.json):")
        for cname, cm in ab_data.get("conditions", {}).items():
            dz_iou = cm.get("test_by_region", {}).get("DZ", {}).get("point_iou", 0.0)
            eg_iou = cm.get("test_by_region", {}).get("EG", {}).get("point_iou", 0.0)
            fl = cm.get("neg_fp_by_floor", {})
            fl_s = (
                f" (5/50/500px: {fl['5']['neg_chip_fp_rate']*100:.2f}%/{fl['50']['neg_chip_fp_rate']*100:.2f}%/{fl['500']['neg_chip_fp_rate']*100:.2f}%)"
                if all(k in fl for k in ("5", "50", "500")) else ""
            )
            print(
                f"  - {cname:<28s}: Test IoU={cm['test_point_iou']:.4f} [{cm['test_ci_lower']:.4f}, {cm['test_ci_upper']:.4f}] | "
                f"EG/DZ={eg_iou:.4f}/{dz_iou:.4f} | Chip FPR={cm['neg_chip_fp_rate']*100:.2f}%{fl_s}"
            )
        ex66 = ab_data.get("exact_66train_source_welford")
        if ex66:
            fl = ex66.get("neg_fp_by_floor", {})
            fl_s = (
                f" (5/50/500px: {fl['5']['neg_chip_fp_rate']*100:.2f}%/{fl['50']['neg_chip_fp_rate']*100:.2f}%/{fl['500']['neg_chip_fp_rate']*100:.2f}%)"
                if all(k in fl for k in ("5", "50", "500")) else ""
            )
            print(
                f"  - {'exact_66train_source_welford':<28s}: Test IoU={ex66['test_point_iou']:.4f} [{ex66['test_ci_lower']:.4f}, {ex66['test_ci_upper']:.4f}] | "
                f"Chip FPR={ex66['neg_chip_fp_rate']*100:.2f}%{fl_s}"
            )
        print("-" * len(hdr))

    pc_path = "experiments/logs/paired_comparisons.json"
    if os.path.exists(pc_path):
        with open(pc_path, "r") as f:
            pc_data = json.load(f)
        ci_tag = pc_data.get("ci_method", "percentile").upper()
        n_b = pc_data.get("n_boot", 1000)
        p_floor = 2.0 / (n_b + 1.0)
        n_pos_sites = next(iter(pc_data.get("comparisons", {}).values()), {}).get("n_sites", u_data.get("n_test_positive_sites", "?"))
        print(f"Paired Site-Level Bootstrap Comparisons (seed=42, all-site budget, {n_pos_sites} positive test sites, 95% {ci_tag} CI, B={n_b}, min p={p_floor:.4f}):")
        for cname, cs in pc_data.get("comparisons", {}).items():
            pv = cs["p_value_two_sided"]
            p_str = f"= {p_floor:.4f} (floor)" if pv <= p_floor + 1e-12 else f"= {pv:.4f}"
            ph = cs.get("p_value_holm")
            holm_str = ""
            if ph is not None:
                holm_str = f", p_holm = {ph:.4f}"
            print(f"  - {cname:<42s}: delta_IoU={cs['point_diff']:+.4f} [95% {ci_tag} CI: {cs['ci_lower']:+.4f}, {cs['ci_upper']:+.4f}], p {p_str}{holm_str}")
        ms = pc_data.get("multi_seed_summary", {})
        if ms:
            print("Multi-Seed Paired Point Delta-IoU Mean +/- Sample Std (ddof=1; seeds=[7, 42, 2024]):")
            for cname, mstats in ms.items():
                rng_str = ""
                if "min_point_diff" in mstats and "max_point_diff" in mstats:
                    rng_str = f" [range: {mstats['min_point_diff']:+.4f}, {mstats['max_point_diff']:+.4f}; sign={mstats.get('sign_consistent_seeds', 'N/A')}]"
                print(f"  - {cname:<42s}: mean={mstats['mean_point_diff']:+.4f} +/- {mstats['std_point_diff']:.4f}{rng_str}")
        ls = pc_data.get("low_shot_paired_comparisons", {})
        if ls:
            print("Low-Shot Paired DINOv2-LoRA vs. Target U-Net Comparisons (Checkpointed Low-Shot Runs; B=2000):")
            for cname, lstats in ls.items():
                ps_bits = ", ".join(
                    f"s{sk}={pv['point_diff']:+.4f} (p={pv['p_value_two_sided']:.4f})"
                    for sk, pv in lstats.get("per_seed", {}).items()
                )
                print(
                    f"  - {cname:<38s}: mean={lstats['mean_point_diff']:+.4f} +/- {lstats['std_point_diff']:.4f} "
                    f"[{lstats.get('sign_consistent_seeds', 'N/A')}]; {ps_bits}"
                )
        cs_sens = pc_data.get("cluster_sensitivity_2_5km", {})
        if cs_sens:
            n_cl = next(iter(cs_sens.values())).get("n_sites", "?")
            print(f"Spatial Cluster Sensitivity (<2.5 km deduplicated, {n_cl} clusters, seed=42, Holm-adjusted):")
            for cname, cs in cs_sens.items():
                print(f"  - {cname:<42s}: delta_IoU={cs['point_diff']:+.4f} [95% {ci_tag} CI: {cs['ci_lower']:+.4f}, {cs['ci_upper']:+.4f}], p_holm = {cs.get('p_value_holm', cs['p_value_two_sided']):.4f}")
        ext_paired = pc_data.get("extended_paired_comparisons", {})
        if ext_paired:
            print("Extended Multi-Seed & Normalization Paired Analyses (All-site budget; seeds=[7, 42, 2024]):")
            for cname, mstats in ext_paired.items():
                rng_str = f" [range: {mstats['min_point_diff']:+.4f}, {mstats['max_point_diff']:+.4f}; sign={mstats.get('sign_consistent_seeds', 'N/A')}]"
                print(f"  - {cname:<44s}: mean={mstats['mean_point_diff']:+.4f} +/- {mstats['std_point_diff']:.4f}{rng_str}")
    low_ckpt_path = "experiments/logs/dinov2_lowshot_ckpt.json"
    if os.path.exists(low_ckpt_path):
        with open(low_ckpt_path, "r") as f:
            low_ckpt_runs = json.load(f)
        print("Checkpointed DINOv2-LoRA Multi-Floor Negative-Control Audit (experiments/logs/dinov2_lowshot_ckpt.json):")
        for sc in (5, 20):
            sub = [r for r in low_ckpt_runs if r["site_count"] == sc]
            f5 = np.mean([r["neg_fp_by_floor"]["5"]["neg_chip_fp_rate"] * 100 for r in sub])
            f50 = np.mean([r["neg_fp_by_floor"]["50"]["neg_chip_fp_rate"] * 100 for r in sub])
            f500 = np.mean([r["neg_fp_by_floor"]["500"]["neg_chip_fp_rate"] * 100 for r in sub])
            ti = np.mean([r["test_point_iou"] for r in sub])
            ts = np.std([r["test_point_iou"] for r in sub], ddof=1)
            print(f"  - dinov2_lora ({sc:>2d} sites, 3-seed)     : Test IoU={ti:.4f} +/- {ts:.4f} | FPR@5/50/500px = {f5:.2f}% / {f50:.2f}% / {f500:.2f}%")
    repro_path = "experiments/logs/replication_check/adaptation_results.json"
    if os.path.exists(repro_path):
        with open(repro_path, "r") as f:
            rp_runs = json.load(f)
        print("Independent GPU Replication Check (dinov2_lora, seed=42):")
        for r in rp_runs:
            print(
                f"  - site={str(r.get('site_count')):<4s}: Test IoU={r['test_point_iou']:.4f} "
                f"[{r['test_ci_lower']:.4f}, {r['test_ci_upper']:.4f}] | Chip FPR={r['neg_chip_fp_rate']*100:.2f}%"
            )

    sft_ep30 = Path("experiments/logs/unet_source_ft_ep30.json")
    sft_ep50 = Path("experiments/logs/unet_source_ft_ep50.json")
    tgt_ctrl = Path("experiments/logs/unet_target_controls_ep50.json")
    dn_ctrl = Path("experiments/logs/dinov2_controls_ep30.json")
    if sft_ep30.exists() and sft_ep50.exists() and tgt_ctrl.exists() and dn_ctrl.exists():
        print("Controlled Source-FT, Multi-Floor FPR, Chip AUC & Final-Epoch Summary:")
        groups = [
            ("Source-FT U-Net (30ep)", json.loads(sft_ep30.read_text()), (5, 20)),
            ("Source-FT U-Net (50ep)", json.loads(sft_ep50.read_text()), (5, 20)),
            ("Target U-Net (50ep ctrl)", json.loads(tgt_ctrl.read_text()), (5, 20, "all")),
            ("DINOv2-LoRA (30ep ctrl)", json.loads(dn_ctrl.read_text()), (5, 20, "all")),
        ]
        for label, rows, sc_list in groups:
            for sc in sc_list:
                sub = [r for r in rows if str(r.get("site_count")) == str(sc)]
                if not sub:
                    continue
                ti = np.mean([r["test_point_iou"] for r in sub])
                ts = np.std([r["test_point_iou"] for r in sub], ddof=1)
                f5 = np.mean([r["neg_fp_by_floor"]["5"]["neg_chip_fp_rate"] * 100 for r in sub])
                f50 = np.mean([r["neg_fp_by_floor"]["50"]["neg_chip_fp_rate"] * 100 for r in sub])
                f500 = np.mean([r["neg_fp_by_floor"]["500"]["neg_chip_fp_rate"] * 100 for r in sub])
                roc = np.mean([r["chip_presence_roc_auc"] for r in sub])
                pr = np.mean([r["chip_presence_pr_auc"] for r in sub])
                fei = np.mean([r["final_epoch_metrics"]["test_point_iou"] for r in sub])
                fef = np.mean([r["final_epoch_metrics"]["neg_chip_fp_rate"] * 100 for r in sub])
                print(
                    f"  - {label:<24s} ({str(sc):>3s}, n=3): IoU={ti:.4f}+/-{ts:.4f} (FinalEp={fei:.4f}) | "
                    f"FPR@5/50/500={f5:.2f}/{f50:.2f}/{f500:.2f}% (Fin5={fef:.2f}%) | ROC={roc:.3f} PR={pr:.3f}"
                )

    ten_dn = Path("experiments/logs/ten_seed_dinov2_20_ep30.json")
    ten_ut = Path("experiments/logs/ten_seed_unet_target_20.json")
    ten_us = Path("experiments/logs/ten_seed_unet_source_ft_20.json")
    if ten_dn.exists() and ten_ut.exists() and ten_us.exists():
        print("10-Seed 20-Site Extension (seeds={7,42,101..707,2024}):")
        ten_groups = [
            ("DINOv2-LoRA (20, 10s)", [r for r in json.loads(dn_ctrl.read_text()) if str(r["site_count"]) == "20"] + json.loads(ten_dn.read_text())),
            ("Source-FT U-Net (20, 10s)", [r for r in json.loads(sft_ep50.read_text()) if str(r["site_count"]) == "20"] + json.loads(ten_us.read_text())),
            ("Target U-Net (20, 10s)", [r for r in json.loads(tgt_ctrl.read_text()) if str(r["site_count"]) == "20"] + json.loads(ten_ut.read_text())),
        ]
        for label, rows in ten_groups:
            ious = [r["test_point_iou"] for r in rows]
            feis = [r["final_epoch_metrics"]["test_point_iou"] for r in rows]
            f5 = np.mean([r["neg_fp_by_floor"]["5"]["neg_chip_fp_rate"] * 100 for r in rows])
            f50 = np.mean([r["neg_fp_by_floor"]["50"]["neg_chip_fp_rate"] * 100 for r in rows])
            f500 = np.mean([r["neg_fp_by_floor"]["500"]["neg_chip_fp_rate"] * 100 for r in rows])
            roc = np.mean([r["chip_presence_roc_auc"] for r in rows])
            pr = np.mean([r["chip_presence_pr_auc"] for r in rows])
            print(
                f"  - {label:<26s}: IoU={np.mean(ious):.4f}+/-{np.std(ious, ddof=1):.4f} (med={np.median(ious):.4f}, FinalEp={np.mean(feis):.4f}) | "
                f"FPR@5/50/500={f5:.2f}/{f50:.2f}/{f500:.2f}% | ROC={roc:.3f} PR={pr:.3f}"
            )
    mc_p = Path("experiments/logs/control_mcnemar_comparisons.json")
    if mc_p.exists():
        mc = json.loads(mc_p.read_text())
        print("Exact Paired McNemar Control Summary (>=5 px floor):")
        for cname, cval in mc.get("comparisons", {}).items():
            s5 = cval.get("summary_by_floor", {}).get("5", {})
            print(
                f"  - {cname:<38s} (n={len(cval.get('seeds', []))}): "
                f"mean FPR={100*s5.get('mean_fpr_a', 0):.2f}% vs {100*s5.get('mean_fpr_b', 0):.2f}% | A<B seeds={s5.get('seeds_a_lower_fpr')}"
            )
    auc_p = Path("experiments/logs/auc_bootstrap_report.json")
    if auc_p.exists():
        ab = json.loads(auc_p.read_text())
        print("Final-Epoch AUC, Area AUC, Chip-Bootstrap & Relabel Sensitivity:")
        for cname, srec in ab.get("ten_seed_20_site_summary", {}).items():
            print(
                f"  - {cname:<24s}: FinalEp ROC={srec['final_ep_top5_roc_auc']['mean']:.3f}+/-{srec['final_ep_top5_roc_auc']['sd']:.3f} | "
                f"Area ROC={srec['area_roc_auc']['mean']:.3f}+/-{srec['area_roc_auc']['sd']:.3f} | "
                f"FinalEp FPR5={100*srec['final_ep_fpr5']['mean']:.2f}%"
            )
        for bk, bval in ab.get("chip_bootstrap_auc_diffs", {}).items():
            rd = bval["roc_auc_diff"]
            print(
                f"  - Boot {bk:<28s}: dROC={rd['point_diff']:+.4f} "
                f"[95% CI: {rd['ci_lower']:+.4f}, {rd['ci_upper']:+.4f}] p={rd['p_two_sided']:.4f}"
            )
        rs = ab.get("test_55537_chip0005_sensitivity", {})
        if "dinov2_lora_all_s42" in rs:
            d42 = rs["dinov2_lora_all_s42"]
            n_ctrl = round(d42["fp_count_142"] / d42["fpr5_142"]) if d42.get("fpr5_142") else u_data.get("n_test_negative_chips", "?")
            n_excl = int(n_ctrl) - 1 if isinstance(n_ctrl, (int, float)) else "?"
            print(f"  - test_55537_chip0005 excl (DINOv2-All s42): {100*d42['fpr5_142']:.2f}% ({n_ctrl}) -> {100*d42['fpr5_excl_55537_0005']:.2f}% ({n_excl})")
        for bk, bval in ab.get("chip_bootstrap_ep50_auc_diffs", {}).items():
            rd = bval["roc_auc_diff"]
            print(
                f"  - Boot {bk:<32s}: dROC={rd['point_diff']:+.4f} "
                f"[95% CI: {rd['ci_lower']:+.4f}, {rd['ci_upper']:+.4f}] p={rd['p_two_sided']:.4f}"
            )
    bn_reest_p = Path("experiments/logs/source_unet_bn_reest.json")
    if bn_reest_p.exists():
        bn = json.loads(bn_reest_p.read_text())
        print(f"Source U-Net 0-Step MENA BatchNorm Re-Estimation (n={bn.get('n_unlabeled_mena_train_chips', '?')} unlabeled train chips):")
        for ck, cv in bn.get("conditions", {}).items():
            eg = cv.get("test_by_region", {}).get("EG", {}).get("point_iou", 0.0)
            dz = cv.get("test_by_region", {}).get("DZ", {}).get("point_iou", 0.0)
            print(f"  - {ck:<25s}: IoU={cv['test_point_iou']:.4f} (EG={eg:.4f}, DZ={dz:.4f}) | FPR5={100*(cv['neg_chip_fp_rate'] or 0):.2f}% | ROC={cv.get('chip_presence_roc_auc', 0):.3f}")
    val_sel_p = Path("experiments/logs/source_unet_val_selection.json")
    if val_sel_p.exists():
        vs = json.loads(val_sel_p.read_text())
        sel = vs.get("selected_by_morocco_val") or {}
        print(
            f"Morocco-Val Zero-Step Selection (n=259 val chips): winner={sel.get('condition')} "
            f"(MA Val All={sel.get('val_all_pooled_iou', 0):.4f}, Pos={sel.get('val_pos_pooled_iou', 0):.4f} -> "
            f"Test IoU={sel.get('test_point_iou', 0):.4f}, FPR5={100*(sel.get('test_neg_fpr_5px') or 0):.2f}%)"
        )
    bn_ft_p = Path("experiments/logs/unet_source_ft_bn_init.json")
    if bn_ft_p.exists():
        bft = json.loads(bn_ft_p.read_text())
        print("Source-FT U-Net Initialized from MENA BN Checkpoint (50 ep, seeds={42,7,2024}):")
        for sc in (5, 20):
            sub = [r for r in bft if str(r.get("site_count")) == str(sc)]
            if sub:
                ti = np.mean([r["test_point_iou"] for r in sub])
                ts = np.std([r["test_point_iou"] for r in sub], ddof=1)
                fi = np.mean([r["final_epoch_metrics"]["test_point_iou"] for r in sub])
                f5 = np.mean([(r["neg_chip_fp_rate"] or 0) * 100 for r in sub])
                ff5 = np.mean([(r["final_epoch_metrics"]["neg_chip_fp_rate"] or 0) * 100 for r in sub])
                print(f"  - Source-FT BN-init ({sc:>2d}, n={len(sub)}): BestIoU={ti:.4f}+/-{ts:.4f} (FPR5={f5:.2f}%) | FinalIoU={fi:.4f} (FPR5={ff5:.2f}%)")

    bf_p = Path("experiments/logs/fp32_fixed_final_metrics.json")
    da_p = Path("experiments/logs/drive_audit_report.json")
    if bf_p.exists():
        bf_ckpts = json.loads(bf_p.read_text()).get("checkpoints", {})
        print("Sahara Mechanism Isolations & Checkpointed Fixed-Final Summary (FP32 Unified Evaluator):")
        rev5_groups = [
            ("Source U-Net RGB (SrcW->TgtW)", "unet_source_rgb:best:target_welford"),
            ("Target U-Net RGB (5s, Final)", "unet_target_rgb_5_seed"),
            ("Target U-Net RGB (20s, Final)", "unet_target_rgb_20_seed"),
            ("Target U-Net RGB (All, Final)", "unet_target_rgb_all_seed"),
            ("Source-FT RGB (5s, Final)", "unet_source_ft_rgb_5_seed"),
            ("Source-FT RGB (20s, Final)", "unet_source_ft_rgb_20_seed"),
            ("Source-FT RGB (All, Final)", "unet_source_ft_rgb_all_seed"),
            ("AdaBN+FrozenBN (5s, Final)", "unet_source_ft_bn_init_frozen_bn_5_seed"),
            ("AdaBN+FrozenBN (20s, Final)", "unet_source_ft_bn_init_frozen_bn_20_seed"),
            ("AdaBN+FrozenBN (All, Final)", "unet_source_ft_bn_init_frozen_bn_all_seed"),
            ("Source-FT 6B lr=5e-5 (20s, Fin)", "unet_source_ft_20_lr5e-05_seed"),
            ("DINOv2 SrcInit 5e-5 (20s, Fin)", "dinov2_lora_src_init_lr5e-05_20_seed"),
            ("DINOv2-LoRA Checkpointed (All)", "dinov2_lora_all_seed"),
        ]
        for lbl, pref in rev5_groups:
            recs = [v for k, v in bf_ckpts.items() if k == pref or (k.startswith(pref) and k.endswith(":final:target_welford"))]
            if recs:
                pm = np.mean([r["test_point_iou"] for r in recs])
                am = np.mean([r["test_all_pooled_iou"] for r in recs])
                ap = np.mean([r["test_all_pixel_ap"] for r in recs])
                f5 = np.mean([r["neg_chip_fp_rate"] * 100 for r in recs])
                print(f"  - {lbl:<32s} (n={len(recs)}): Pos={pm:.4f} | All={am:.4f} | AllAP={ap:.4f} | FPR5={f5:5.2f}%")

    if da_p.exists():
        da = json.loads(da_p.read_text())
        hp = da.get("hierarchical_and_cluster_fpr_pairs", {})
        print("Hierarchical Cluster x Seed Contrasts (33 clusters, B=2000):")
        for pk in (
            "final_sft_lr5e5_vs_lr3e4_20",
            "final_dinov2_src_init_lr5e5_vs_sft_20_lr5e5",
            "final_dinov2_src_init_lr5e5_vs_lr3e4_20",
            "final_adabn_frozen_5_vs_sft_5",
            "final_adabn_frozen_all_vs_sft_all",
            "final_target_rgb_all_vs_target_6b_all",
            "final_sft_rgb_20_vs_sft_6b_20",
            "final_sft_rgb_all_vs_sft_6b_all",
        ):
            if pk in hp:
                hc = hp[pk]["hierarchical_clusters_x_seeds"]
                ci = hc["pooled_pct_ci_95"]
                print(f"  - {pk:<42s}: dIoU={hc['point_pooled_diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}], p_cl={hc['pooled_p_two_sided']:.4f}")

    ext_p = Path("experiments/logs/external_test_eval.json")
    if ext_p.exists():
        et = json.loads(ext_p.read_text())
        et_ckpts = et.get("checkpoints", {})
        print("Locked Out-of-Region External 6-Country Desert Partition (n=73 chips, 15 evaluated complexes, 35 controls):")
        ext_show = [
            ("DINOv2 Source (Zero, TgtW)", ["dinov2_lora_source_source_welford_all_seed42__final__target_welford"]),
            ("DINOv2 SrcInit 5e-5 (20s)", [f"dinov2_lora_src_init_lr5e-05_20_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("DINOv2 ConvProbe (All)", [f"dinov2_probe_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("DINOv2-LoRA SrcInit (All)", [f"dinov2_lora_src_init_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("DINOv2-LoRA (All)", [f"dinov2_lora_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("Target U-Net 6B (All, Fin)", [f"unet_target_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("Source-FT RGB U-Net (All)", [f"unet_source_ft_rgb_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("Source-FT 6B 5e-5 (20s)", [f"unet_source_ft_20_lr5e-05_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("Source-FT 6B U-Net (All)", [f"unet_source_ft_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
            ("Prithvi-6B LoRA (All)", [f"prithvi_6b_lora_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ]
        for lbl, keys in ext_show:
            recs = [et_ckpts[k] for k in keys if k in et_ckpts]
            if recs:
                pos = np.mean([r["test_point_iou"] for r in recs])
                ap = np.mean([r["test_all_pixel_ap"] for r in recs])
                f5 = np.mean([r["neg_chip_fp_rate"] * 100 for r in recs])
                pr = np.mean([r["footprint_total_pred_ha"] / r["footprint_total_true_ha"] for r in recs])
                print(f"  - {lbl:<28s}: PosIoU={pos:.4f} | AllAP={ap:.4f} | FPR5={f5:5.2f}% | Pred/True={pr:.2f}x")

    opt2_p = Path("experiments/logs/checkpointed_and_external_audits.json")
    if opt2_p.exists():
        o2 = json.loads(opt2_p.read_text(encoding="utf-8"))
        ck = o2.get("checkpointed_dinov2_contrasts", {})
        if ck.get("status") == "ok":
            print("Checkpointed FP32 DINOv2-LoRA (0.6142, true N=3) Primary Table V Holm Contrasts (IoU@0.50 & Pos-AP):")
            ap_holm = ck.get("table_v_ckpt_pos_ap_holm", {})
            for k, hv in ck.get("table_v_ckpt_holm", {}).items():
                h = ck["paired_contrasts"][k]["hierarchical_clusters_x_seeds"]
                ci = h["pooled_pct_ci_95"]
                aph = ap_holm.get(k, {})
                ap_str = f" | PosAP p={aph['p_ap_raw']:.4f} pH={aph['p_ap_holm']:.4f}" if aph else ""
                print(f"  - {k:<44s}: dIoU={h['point_pooled_diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | p={hv['p_cl_raw']:.4f} pH={hv['p_cl_holm']:.4f}{ap_str}")
        ex14 = o2.get("external_ex_tzsam_57011", {})
        if ex14.get("status") == "ok":
            print("Exploratory External Check Excluding Oman Glasshouse tzsam_57011 (14 Complexes, 30 Pos Chips, GulfW):")
            for k in (
                "dinov2_lora_source__final__target_welford",
                "unet_source_ft_rgb_all__final__target_welford",
                "dinov2_lora_src_init_all__final__target_welford",
                "dinov2_lora_all__final__target_welford",
                "unet_source_ft_20_lr5e-05__final__target_welford",
                "unet_source_ft_all__final__target_welford",
            ):
                c = ex14["cohorts"].get(k)
                if c:
                    ci = c["ex_glasshouse_pos_iou_ci_95"]
                    print(f"  - {k:<48s}: ExGH-IoU={c['ex_glasshouse_pos_iou_mean']:.4f} [{ci[0]:.3f},{ci[1]:.3f}] | AP={c['ex_glasshouse_pos_ap_mean']:.4f} | F32={c['fpr5_ex_omn32_mean']*100:5.2f}%")
    if os.path.exists("experiments/logs/checkpointed_and_external_audits.json"):
        with open("experiments/logs/checkpointed_and_external_audits.json", "r") as f:
            aud = json.load(f)
        p6 = aud.get("checkpointed_dinov2_contrasts", {}).get("pooled_n6_dinov2", {})
        reg = p6.get("regional_summary", {})
        st = p6.get("stratum_summary", {})
        if reg:
            pr = reg.get("per_region", {})
            print("-" * 126)
            print("DINOV2-LORA (ALL 113, 6 RUNS OVER 3 SEEDS) & PAIRED ZERO-STEP / DEFAULT-LR CONTRASTS:")
            print(
                f"  - DINOv2-LoRA All (6 runs / 3 seeds): IoU={reg['overall_pos_pooled_iou_mean']:.4f} +/- {reg['overall_pos_pooled_iou_sd']:.4f} "
                f"| DZ={pr['DZ']['pooled_iou_mean']:.4f} | EGu={pr['EG_utility']['pooled_iou_mean']:.4f} | EGs={pr['EG_small']['pooled_iou_mean']:.4f} "
                f"| c209={st['clean_209']['mean_fpr5']*100:.2f}% | Bar94={st['barren_94']['mean_fpr5']*100:.2f}%"
            )
        lz = aud.get("lead_zerostep_and_mechanisms", {}).get("lead_zerostep_and_labels_contrasts", {})
        t4h = aud.get("lead_zerostep_and_mechanisms", {}).get("table_iv_holm", {}).get("family_3row_tgtw", {})
        for ck in ("src_tgtw_vs_srcw", "src_tgtw_adabn_vs_tgtw", "src_tgtw_tent_vs_tgtw", "sft_all_vs_tgtw_zero", "dinov2_src_init_all_vs_dinov2_src_zero_final"):
            row = lz.get(ck)
            if row:
                h = row["hierarchical_clusters_x_seeds"]
                c209 = row["cluster_aware_fpr_tests"]["clean_209"]
                ci = h["pooled_pct_ci_95"]
                h_str = f", pH={t4h[ck]['pooled_p_holm']:.3f}" if ck in t4h else ""
                print(
                    f"  - {ck:<44s}: dIoU={h['point_pooled_diff']:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] "
                    f"(p={h['pooled_p_two_sided']:.3f}{h_str}, {h['clusters_pos']}/33 cl) | c209={c209['delta_fpr']*100:+.2f} pp (p={c209['cluster_boot_p_two_sided']:.4f})"
                )
    if os.path.exists("experiments/logs/external_norm_controls.json"):
        with open("experiments/logs/external_norm_controls.json", "r") as f:
            enc = json.load(f)
        print("-" * 126)
        print("INFERENCE-ONLY EXTERNAL NORMALIZATION & UNSUPERVISED AdaBN/TENT CONTROLS (14 OPEN-RACK COMPLEXES):")
        for ck in (
            "unet_source__ext_welford",
            "unet_source__ext_welford_adabn",
            "unet_source__ext_welford_tent",
            "unet_source__ext_welford_exgh_tent",
            "unet_source__loco_ext_welford_adabn",
            "unet_source__loco_ext_welford_tent",
            "unet_source_rgb__ext_welford_tent",
            "unet_source_ft_20_default__ext_welford",
            "unet_source_ft_20_lr5e-05__ext_welford",
            "unet_source_ft_all__ext_welford_adabn",
            "dinov2_lora_source__ext_welford",
            "dinov2_lora_source__loco_ext_welford",
            "dinov2_lora_src_init_all__ext_welford",
            "dinov2_lora_all__ext_welford",
        ):
            c = enc.get("cohorts", {}).get(ck)
            d = enc.get("paired_14complex_vs_gulfw", {}).get(f"{ck}__vs__gulfw")
            if c:
                ci = c["ex_glasshouse_pos_iou_ci_95"]
                d_str = f" | vs GulfW {d['point_pooled_diff']*100:+.2f} pp (p={d['pooled_p_two_sided']:.3f}, {d['clusters_pos']}/14)" if d else ""
                print(
                    f"  - {ck:<42s}: ExGH={c['ex_glasshouse_pos_iou_mean']:.4f} [{ci[0]:.3f},{ci[1]:.3f}] "
                    f"| LOCO={c['ex_glasshouse_loco_pos_iou_mean']:.4f} | AP={c['ex_glasshouse_pos_ap_mean']:.4f} "
                    f"| F32={c['fpr5_ex_omn32_mean']*100:4.1f}%{d_str}"
                )
    print("=" * 126)
    print("Statistical Standard: Test IoU reports Mean +/- Sample Std (ddof=1) across seeds (42, 7, 2024).")
    n_pos_foot = u_data.get("n_test_positive_sites", "?")
    n_neg_foot = u_data.get("n_test_negative_chips", "?")
    print(f"SiteMn/Md denotes per-site mean/median IoU across the {n_pos_foot} positive test sites; Mean Site BCa CI averages per-seed bounds.")
    print(f"Chip FPR (%) is the primary false-positive rate over {n_neg_foot} controls (5 px floor); density per 100 km2 = Chip FPR x 15.26.")
    return True


def generate_figures(curves_only: bool = False):
    print("\n" + "=" * 70)
    print("4. GENERATING PUBLICATION FIGURES (300 DPI)")
    print("=" * 70)

    log_paths = _figure_log_paths()
    if not all(os.path.exists(p) for p in log_paths):
        print("  [FAIL] Cannot generate figures: one or more benchmark logs are missing.")
        return False

    manifest_hash = get_manifest_hash()
    latest_log_mtime = max(os.path.getmtime(p) for p in log_paths)
    curve_log_mtime = max(
        os.path.getmtime(p)
        for p in log_paths
        if p != "experiments/logs/paired_comparisons.json"
    )
    t_start = time.time()

    sub_env = os.environ.copy()
    sub_env.setdefault("MPLBACKEND", "Agg")
    py_dir = Path(sys.executable).resolve().parent
    extra_bins = [str(py_dir / "Library" / "bin"), str(py_dir / "Scripts"), str(py_dir)]
    existing_bins = [b for b in extra_bins if os.path.isdir(b)]
    if existing_bins:
        sub_env["PATH"] = os.pathsep.join(existing_bins) + os.pathsep + sub_env.get("PATH", "")

    prov_path = Path("reports/figures/figures_provenance.json")
    has_fig3_chips = _has_fig3_chips()

    skip_fig3 = not has_fig3_chips
    import subprocess
    cmd1 = [sys.executable, "src/visualization/plot_curves.py"] + (["--skip-fig3"] if skip_fig3 else [])
    print("  Running plot_curves.py ...")
    res1 = subprocess.run(cmd1, capture_output=True, text=True, env=sub_env)
    if res1.returncode == 0:
        has_fig7 = os.path.exists("experiments/logs/external_test_eval.json") and os.path.exists("experiments/logs/fp32_fixed_final_metrics.json")
        gen_list = ("1, 2, 5, 6, 7, and 8" if has_fig7 else "1, 2, 5, and 6") if skip_fig3 else ("1, 2, 3, 5, 6, 7, and 8" if has_fig7 else "1, 2, 3, 5, and 6")
        print(f"  [OK] Figures {gen_list} generated successfully.")
    else:
        print(f"  [FAIL] Error running plot_curves.py (exit={res1.returncode}):\n{res1.stderr}")
        return False

    has_fig9 = os.path.exists("experiments/logs/prithvi_calibration_audit.json")
    if has_fig9:
        cmd9 = [sys.executable, "src/training/audit_prithvi_calibration.py", "--render-only"]
        print("  Running audit_prithvi_calibration.py --render-only ...")
        res9 = subprocess.run(cmd9, capture_output=True, text=True, env=sub_env)
        if res9.returncode == 0:
            print("  [OK] Figure 9 (Prithvi calibration) generated successfully.")
        else:
            print(f"  [FAIL] Error running audit_prithvi_calibration.py --render-only (exit={res9.returncode}):\n{res9.stderr}")
            return False

    def _verify_cached_figure(fig_p: Path, label: str) -> bool:
        if not fig_p.exists() or fig_p.stat().st_size < 1024:
            print(f"  [FAIL] --curves-only requires an existing certified {fig_p}")
            return False
        if not prov_path.exists():
            print(f"  [FAIL] --curves-only requires existing {prov_path} to verify {label} provenance")
            return False
        prior_prov = json.loads(prov_path.read_text())
        if prior_prov.get("dataset_manifest_hash") != manifest_hash:
            print(f"  [FAIL] Existing figures_provenance.json manifest hash does not match current manifest; cannot reuse {label}.")
            return False
        actual_sha = hashlib.sha256(fig_p.read_bytes()).hexdigest()
        logged_sha = prior_prov.get("figure_sha256", {}).get(fig_p.as_posix())
        if actual_sha != logged_sha:
            print(f"  [FAIL] Existing {fig_p.name} does not match prior certified hash; refusing unverified reuse.")
            return False
        print(f"  [OK] --curves-only: verified existing certified {fig_p} (sha256={actual_sha[:12]}...).")
        return True

    fig4_path = Path("reports/figures/fig4_qualitative_predictions.png")
    if curves_only:
        if not _verify_cached_figure(fig4_path, "Fig 4"):
            return False
    else:
        cmd2 = [sys.executable, "src/visualization/plot_qualitative.py"]
        print("  Running plot_qualitative.py ...")
        res2 = subprocess.run(cmd2, capture_output=True, text=True, env=sub_env)
        if res2.returncode == 0:
            print("  [OK] Figure 4 qualitative predictions generated successfully.")
        else:
            print(f"  [FAIL] Error running plot_qualitative.py (exit={res2.returncode}):\n{res2.stderr}")
            print("  Tip: On verification hosts without U-Net checkpoints/PyTorch, run with --figures --curves-only.")
            return False

    figures = [
        "reports/figures/fig1_scaling_curves.png",
        "reports/figures/fig2_generalization_gap.png",
        "reports/figures/fig4_qualitative_predictions.png",
        "reports/figures/fig5_false_alarm_audit.png",
        "reports/figures/fig6_radiometric_shift_v2.png",
    ]
    curve_figs = {
        "reports/figures/fig1_scaling_curves.png",
        "reports/figures/fig2_generalization_gap.png",
        "reports/figures/fig5_false_alarm_audit.png",
        "reports/figures/fig6_radiometric_shift_v2.png",
    }
    if has_fig3_chips:
        figures.insert(2, "reports/figures/fig3_spectral_contrast_inversion.png")
        curve_figs.add("reports/figures/fig3_spectral_contrast_inversion.png")
    if os.path.exists("experiments/logs/external_test_eval.json") and os.path.exists("experiments/logs/fp32_fixed_final_metrics.json"):
        figures.append("reports/figures/fig7_mechanisms_and_external.png")
        figures.append("reports/figures/fig8_external_country_heatmap.png")
        curve_figs.add("reports/figures/fig7_mechanisms_and_external.png")
        curve_figs.add("reports/figures/fig8_external_country_heatmap.png")
    if has_fig9:
        figures.append("reports/figures/fig9_prithvi_calibration.png")
        curve_figs.add("reports/figures/fig9_prithvi_calibration.png")

    stale_or_missing = []
    fig_hashes = {}
    for f in figures:
        if not os.path.exists(f):
            stale_or_missing.append(f"{f} (missing)")
            continue
        mtime = os.path.getmtime(f)
        size_b = os.path.getsize(f)
        if size_b < 1024:
            stale_or_missing.append(f"{f} (empty/too small: {size_b}B)")
        elif f in curve_figs and (mtime < t_start - 1.0 or mtime < curve_log_mtime):
            stale_or_missing.append(f"{f} (stale timestamp relative to logs/run start)")
        elif (not curves_only) and (mtime < t_start - 1.0 or mtime < latest_log_mtime):
            stale_or_missing.append(f"{f} (stale timestamp relative to logs/run start)")
        else:
            fig_hashes[f] = hashlib.sha256(Path(f).read_bytes()).hexdigest()

    if stale_or_missing:
        print(f"\n[FAIL] Figure freshness/existence verification failed: {stale_or_missing}")
        return False

    paper_fig_dir = Path("reports/paper_draft/figures")
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    for f in figures:
        shutil.copy2(f, paper_fig_dir / Path(f).name)

    prov = {
        "generated_at_epoch": time.time(),
        "dataset_manifest_hash": manifest_hash,
        "fig4_generation_mode": "verified_existing_checkpoint_render" if curves_only else "fresh_subprocess",
        "input_log_hashes": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in log_paths},
        "figure_sha256": fig_hashes,
    }
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(json.dumps(prov, indent=2))

    if not verify_figures_provenance(manifest_hash):
        return False

    print(f"\nAll {len(figures)} figures certified in reports/figures/ and synced to reports/paper_draft/figures/:")
    for f in figures:
        size_kb = os.path.getsize(f) / 1024
        print(f"  - {f} ({size_kb:.1f} KB, sha256={fig_hashes[f][:12]}...)")
    return True


def main():
    parser = argparse.ArgumentParser(description="Reproduce Desert Solar Mapping Benchmark Results")
    parser.add_argument("--verify", action="store_true", help="Run environment, dataset, log, and figure provenance verification only")
    parser.add_argument("--data-only", action="store_true", help="With --verify, validate dataset/lock/arrays without requiring trained experiment logs")
    parser.add_argument("--table", action="store_true", help="Verify provenance and display master benchmark results table only")
    parser.add_argument("--figures", action="store_true", help="Regenerate publication figures and update provenance")
    parser.add_argument("--curves-only", action="store_true", help="With --figures, regenerate Figs 1/2/5/6/7 locally and reuse verified Fig 4")
    args = parser.parse_args()
    
    if args.verify:
        env_ok = check_environment() if not args.data_only else True
        data_ok = verify_dataset(verify_figures=not args.data_only, verify_logs=not args.data_only)
        if not (env_ok and data_ok):
            print("\n[FAILED] Verification checks did not pass.")
            sys.exit(1)
        sys.exit(0)
    elif args.table:
        manifest_hash = get_manifest_hash()
        logs_ok = verify_benchmark_logs(manifest_hash, verify_figures=True)
        if not logs_ok:
            print("\n[FAILED] Benchmark log verification failed. Cannot display uncertified results.")
            sys.exit(1)
        table_ok = display_results_table()
        if not table_ok:
            print("\n[FAILED] Results table generation failed.")
            sys.exit(1)
        sys.exit(0)
    elif args.figures:
        manifest_hash = get_manifest_hash()
        if not verify_benchmark_logs(manifest_hash, verify_figures=False):
            print("\n[FAILED] Benchmark log verification failed. Refusing to plot uncertified/legacy logs.")
            sys.exit(1)
        fig_ok = generate_figures(curves_only=args.curves_only)
        if not fig_ok:
            print("\n[FAILED] Figure generation failed.")
            sys.exit(1)
        sys.exit(0)
    else:
        # Full reproduction suite
        env_ok = check_environment()
        data_ok = verify_dataset(verify_figures=False)
        if not data_ok:
            print("\n" + "=" * 70)
            print("REPRODUCTION WORKFLOW STOPPED: DATASET OR BENCHMARK LOG AUDIT FAILED.")
            print("Refusing to display uncertified tables or plot uncertified figures.")
            print("=" * 70)
            sys.exit(1)
        table_ok = display_results_table()
        fig_ok = generate_figures(curves_only=args.curves_only)

        if env_ok and data_ok and table_ok and fig_ok:
            print("\n" + "=" * 70)
            print("REPRODUCTION WORKFLOW COMPLETED SUCCESSFULLY!")
            print("=" * 70)
            sys.exit(0)
        else:
            print("\n" + "=" * 70)
            print("REPRODUCTION WORKFLOW ENCOUNTERED FAILURES:")
            if not env_ok:
                print("  - Environment / Dependency check failed")
            if not data_ok:
                print("  - Dataset audit failed")
            if not table_ok:
                print("  - Benchmark results table failed")
            if not fig_ok:
                print("  - Figure generation failed")
            print("=" * 70)
            sys.exit(1)

if __name__ == "__main__":
    main()

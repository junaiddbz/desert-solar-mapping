#!/usr/bin/env python3
"""
run_all_experiments.py
=======================
Automated Master Retraining & Verification Runner for Desert Solar Farm Mapping.

Executes the complete experimental matrix with:
1. Pure source U-Net training (80/20 in-distribution source split, zero target leakage).
2. Non-neural baselines (Spectral Thresholding & Pixel Random Forest).
3. 45-run foundation adaptation & ablation matrix:
   {dinov2_lora, prithvi_6b_lora, prithvi_rgb_lora, dinov2_probe, prithvi_6b_probe} x [5, 20, all] x seeds [42, 7, 2024].
4. Paired site-level delta-IoU bootstrap CIs & disaggregated positive/negative false-alarm evaluation.
5. Optional extended suites: matched-budget Target U-Net sweep & Prithvi HLS / Source U-Net ablations (`--include-ablations`),
   warm-started Source-FT U-Net & control sweeps (`--include-source-ft`), 10-seed 20-site extension (`--include-ten-seed`),
   50-ep step-matched DINOv2-LoRA const/cosine (`--include-ep50`), 0-step MENA BN re-estimation (`--include-bn-reest`),
   and McNemar / AUC bootstrap / visual control audits (`--include-control-audits`), or `--include-all`.
6. Dynamic provenance logging (SHA-256 dataset hash, config hash, checkpoint hash, BCa bootstrap CIs) & figures.

Usage:
  python run_all_experiments.py [--device cuda|cpu] [--epochs-adapt 30] [--epochs-unet 80] [--epochs-target 50] [--include-all] [--resume] [--smoke-check]
"""

import os
import sys
import argparse
import subprocess
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Retrain and reproduce all desert solar benchmark experiments.")
    parser.add_argument("--device", type=str, default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
                        help="Device to run on (cuda or cpu)")
    parser.add_argument("--epochs-unet", type=int, default=80, help="Epochs for Source U-Net baseline (default: 80, matching unet_source.yaml)")
    parser.add_argument("--epochs-target", type=int, default=50, help="Epochs for Target Supervised U-Net baseline (default: 50, matching unet_target.yaml)")
    parser.add_argument("--epochs-adapt", type=int, default=30, help="Epochs per LoRA adaptation run")
    parser.add_argument("--skip-source", action="store_true", help="Skip Source U-Net training")
    parser.add_argument("--skip-target", action="store_true", help="Skip Target Supervised U-Net training")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip spectral/RF non-neural baselines")
    parser.add_argument("--skip-adaptation", action="store_true", help="Skip LoRA adaptation runs")
    parser.add_argument("--include-ablations", action="store_true", help="Also run Target U-Net budget sweep, Prithvi HLS norm check, and Source U-Net collapse ablation")
    parser.add_argument("--include-source-ft", action="store_true", help="Also run Source-FT U-Net (30/50 ep) & Target/DINOv2 control sweeps")
    parser.add_argument("--include-ten-seed", action="store_true", help="Also run 10-seed 20-site extension across DINOv2-LoRA, Source-FT, and Target U-Net")
    parser.add_argument("--include-ep50", action="store_true", help="Also run step-matched 50-epoch 10-seed DINOv2-LoRA (constant & cosine LR)")
    parser.add_argument("--include-bn-reest", action="store_true", help="Also run 0-step Source U-Net MENA BatchNorm re-estimation control and Morocco val selection")
    parser.add_argument("--include-bn-ft", action="store_true", help="Also run optional Source-FT U-Net fine-tuning initialized from MENA BN-re-estimated checkpoint (5/20 sites)")
    parser.add_argument("--include-control-audits", action="store_true", help="Also compute McNemar, AUC/bootstrap reports, and flagged control audit sheets")
    parser.add_argument("--save-probs", action="store_true", help="Save float16 prediction probability maps inside .npz archives for pixel-AP analysis")
    parser.add_argument("--include-revision-suite", action="store_true",
                        help="Also run revision suites (Frozen-BN, negative-balanced 5-site, Brightness-Aug, schedule/LR parity, Prithvi-4B No-SWIR, DINOv2-FullFT, and TENT)")
    parser.add_argument("--include-all", action="store_true", help="Run all primary, ablation, Source-FT, 10-seed, 50-ep, BN, and statistical audit suites")
    parser.add_argument("--clean", action="store_true", default=True, help="Clean-run isolation: archive existing logs before fresh retraining")
    parser.add_argument("--no-clean", dest="clean", action="store_false", help="Do not archive existing logs")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted run: skip steps/seeds already completed for current manifest")
    parser.add_argument("--smoke-check", action="store_true", help="Run 1-batch smoke checks for DINOv2, Prithvi, and U-Net and exit")
    parser.add_argument("--figures-only", action="store_true", help="Only re-generate publication figures")
    return parser.parse_args()


def run_cmd(cmd: list, desc: str):
    print(f"\n{'='*70}\n>>> {desc}\nCMD: {' '.join(cmd)}\n{'='*70}")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"FAILED: {desc} exited with code {res.returncode} ({elapsed:.1f}s)")
        sys.exit(res.returncode)
    print(f"COMPLETED: {desc} ({elapsed:.1f}s)")


def _sync_tree_incremental(src_dir: Path, dst_dir: Path) -> int:
    """Copy new or modified files from src_dir to dst_dir; return count copied."""
    import shutil

    copied = 0
    if not src_dir.exists():
        return copied
    for src_file in src_dir.rglob("*"):
        if not src_file.is_file():
            continue
        dst_file = dst_dir / src_file.relative_to(src_dir)
        st = src_file.stat()
        if dst_file.exists():
            dst_st = dst_file.stat()
            if dst_st.st_size == st.st_size and int(dst_st.st_mtime) >= int(st.st_mtime):
                continue
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        copied += 1
    return copied


REQUIRED_DRIVE_CKPTS = (
    "unet_source",
    "unet_target",
    "unet_target_all_seed42",
    "unet_target_20_seed42",
    "unet_source_ft_20_seed42",
    "dinov2_lora_all_seed42",
    "dinov2_lora_20_seed42",
)


def sync_logs_to_drive():
    """Mirror experiments/logs, norm stats, and downstream checkpoints to Google Drive if mounted."""
    if not Path("/content/drive/MyDrive").is_dir():
        return
    import shutil

    drive_root = Path(
        os.environ.get("DRIVE_CKPT_DIR", "/content/drive/MyDrive/SolarMapping_Revision/gpu_checkpoint")
    )
    n_logs = _sync_tree_incremental(PROJECT_ROOT / "experiments" / "logs", drive_root / "experiments" / "logs")
    n_ckpts = 0
    for ck_name in REQUIRED_DRIVE_CKPTS:
        n_ckpts += _sync_tree_incremental(
            PROJECT_ROOT / "experiments" / "checkpoints" / ck_name,
            drive_root / "experiments" / "checkpoints" / ck_name,
        )
    for fname in ("norm_stats.json", "norm_stats_source.json"):
        src_nf = PROJECT_ROOT / "data" / "splits" / fname
        if src_nf.is_file():
            dst_nf = drive_root / "data" / "splits" / fname
            dst_nf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_nf, dst_nf)
    print(f"[Drive Sync] Mirrored to {drive_root} (+{n_logs} log/pred files, +{n_ckpts} required checkpoint files)")


def main():
    args = parse_args()

    # Pre-flight environment check
    try:
        import torch
        if args.device == "cuda":
            if not torch.cuda.is_available():
                print("FATAL ERROR: --device cuda was requested, but CUDA is not available on this host.")
                print("Aborting to prevent unintentional CPU execution.")
                sys.exit(1)
            actual_device = "cuda"
            print(f"PyTorch version: {torch.__version__} | Target device: cuda ({torch.cuda.get_device_name(0)})")
        else:
            actual_device = "cpu"
            print(f"PyTorch version: {torch.__version__} | Target device: cpu")
    except ImportError:
        print("ERROR: PyTorch is not installed in the current Python environment.")
        print("Please activate an environment with: pip install -r requirements.txt")
        sys.exit(1)

    manifest_path = PROJECT_ROOT / "data" / "processed" / "chips" / "manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: Dataset manifest not found at {manifest_path}")
        sys.exit(1)

    if args.figures_only:
        run_cmd([sys.executable, "reproduce.py", "--figures"], "Regenerating Publication Figures")
        print("\nAll figures regenerated successfully.")
        return

    if args.smoke_check:
        print("\n" + "="*70)
        print(">>> RUNNING PRE-FLIGHT SMOKE CHECKS (DINOv2/Prithvi LoRA & Probes, U-Net)")
        print("="*70)
        smoke_configs = [
            ("configs/dinov2_lora.yaml", "DINOv2-LoRA"),
            ("configs/dinov2_full_ft.yaml", "DINOv2-FullFT"),
            ("configs/prithvi_lora.yaml", "Prithvi-6B LoRA"),
            ("configs/prithvi_noswir_lora.yaml", "Prithvi-4B No-SWIR LoRA"),
            ("configs/prithvi_rgb_lora.yaml", "Prithvi-RGB LoRA"),
            ("configs/dinov2_probe.yaml", "DINOv2 Linear Probe"),
            ("configs/prithvi_probe.yaml", "Prithvi-6B Linear Probe"),
        ]
        for cfg_p, label in smoke_configs:
            run_cmd([
                sys.executable, "src/training/adapt.py",
                "--config", cfg_p,
                "--smoke-check",
                "--device", actual_device,
            ], f"{label} Real-Batch Smoke Check, Gradient Isolation & AMP VRAM Verification")
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_source.yaml",
            "--smoke-check",
            "--device", actual_device,
        ], "Source U-Net Real-Batch Smoke Check, Normalization & AMP VRAM Verification")
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_source_rgb.yaml",
            "--smoke-check",
            "--device", actual_device,
        ], "Source U-Net RGB Real-Batch Smoke Check, Normalization & AMP VRAM Verification")
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_target.yaml",
            "--smoke-check",
            "--device", actual_device,
        ], "Target U-Net Real-Batch Smoke Check, Normalization & AMP VRAM Verification")
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_target_rgb.yaml",
            "--smoke-check",
            "--device", actual_device,
        ], "Target U-Net RGB Real-Batch Smoke Check, Normalization & AMP VRAM Verification")
        print("\n" + "="*70)
        print("ALL PRE-FLIGHT SMOKE CHECKS PASSED SUCCESSFULLY! SAFE TO LAUNCH RETRAINING.")
        print("="*70)
        return

    import hashlib
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    def _log_matches_manifest(rel_path: str) -> bool:
        p = PROJECT_ROOT / rel_path
        if not p.exists():
            return False
        try:
            d = json.loads(p.read_text())
            if "metadata" in d:
                return d["metadata"].get("dataset_manifest_hash") == manifest_hash
            return d.get("dataset_manifest_hash") == manifest_hash
        except Exception:
            return False

    # Clean-Run Isolation: Archive legacy logs & prediction dirs only on unskipped primary runs
    partial_skip = args.skip_source or args.skip_target or args.skip_baselines or args.skip_adaptation
    if args.clean and not args.resume and not partial_skip:
        logs_dir = PROJECT_ROOT / "experiments" / "logs"
        if logs_dir.exists():
            existing_logs = [f for f in logs_dir.glob("*.json") if f.is_file() and not f.name.startswith(".")]
            pred_dir_names = (
                "site_preds",
                "control_site_preds",
                "control_preds_ep30",
                "lowshot_ckpt_site_preds",
                "dinov2_20_ep50_preds",
                "dinov2_20_ep50_cosine_preds",
                "bn_init_preds",
                "revision_preds",
                "replication_check",
            )
            existing_dirs = [
                logs_dir / dname for dname in pred_dir_names
                if (logs_dir / dname).exists() and any((logs_dir / dname).iterdir())
            ]
            if existing_logs or existing_dirs:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                archive_dir = logs_dir / f"legacy_archive_{timestamp}"
                archive_dir.mkdir(parents=True, exist_ok=True)
                print(f"\n>>> Clean-Run Isolation: Archiving prior run artifacts to {archive_dir.name}/")
                import shutil
                for log_file in existing_logs:
                    shutil.copy2(log_file, archive_dir / log_file.name)
                    log_file.unlink()
                for dpath in existing_dirs:
                    shutil.move(str(dpath), str(archive_dir / dpath.name))
                print(">>> Legacy logs & predictions successfully archived. Starting fresh benchmark run.")

    prob_flag = ["--save-probs"] if args.save_probs else []

    # Part 1a: Train Source U-Net Baseline
    if not args.skip_source:
        if args.resume and _log_matches_manifest("experiments/logs/unet_source_results.json"):
            print("\n[Resume Skip] Source U-Net log already matches current manifest.")
        else:
            run_cmd([
                sys.executable, "src/training/train.py",
                "--config", "configs/unet_source.yaml",
                "--device", actual_device,
                "--epochs", str(args.epochs_unet),
                *prob_flag,
            ], f"Training Source U-Net Baseline (80/20 in-distribution source split, {args.epochs_unet} epochs)")
            sync_logs_to_drive()

    # Part 1b: Train Target Supervised U-Net Baseline (MENA train split)
    if not args.skip_target:
        if args.resume and _log_matches_manifest("experiments/logs/unet_target_results.json"):
            print("\n[Resume Skip] Target U-Net log already matches current manifest.")
        else:
            run_cmd([
                sys.executable, "src/training/train.py",
                "--config", "configs/unet_target.yaml",
                "--device", actual_device,
                "--epochs", str(args.epochs_target),
                *prob_flag,
            ], f"Training Target Supervised U-Net Baseline (MENA target train split, {args.epochs_target} epochs)")
            sync_logs_to_drive()

    # Part 2: Evaluate Non-Neural Baselines
    if not args.skip_baselines:
        if args.resume and _log_matches_manifest("experiments/logs/spectral_baselines_results.json"):
            print("\n[Resume Skip] Spectral & RF baselines log already matches current manifest.")
        else:
            run_cmd([
                sys.executable, "src/models/spectral_baseline.py",
            ], "Evaluating Non-Neural Spectral Threshold and Random Forest Baselines")
            sync_logs_to_drive()

    # Part 3: Run 45-Run Foundation Adaptation & Ablation Matrix (5 variants x 3 budgets x 3 seeds)
    if not args.skip_adaptation:
        adaptation_suites = [
            ("configs/dinov2_lora.yaml", "DINOv2-LoRA (RGB)", True),
            ("configs/prithvi_lora.yaml", "Prithvi-100M LoRA (6-Band)", False),
            ("configs/prithvi_rgb_lora.yaml", "Prithvi-100M LoRA (RGB Spectral Ablation)", False),
            ("configs/dinov2_probe.yaml", "DINOv2 Linear Probe (RGB)", False),
            ("configs/prithvi_probe.yaml", "Prithvi-100M Linear Probe (6-Band)", False),
        ]
        for cfg_path, label, is_first in adaptation_suites:
            cmd = [
                sys.executable, "src/training/adapt.py",
                "--config", cfg_path,
                "--site-counts", "5,20,all",
                "--seeds", "42,7,2024",
                "--device", actual_device,
                "--epochs", str(args.epochs_adapt),
                *prob_flag,
            ]
            if args.resume:
                cmd.append("--resume")
            elif is_first:
                cmd.append("--clean")
            run_cmd(cmd, f"Executing {label} Suite (9 runs, {args.epochs_adapt} epochs)")
            sync_logs_to_drive()

    # Part 4: Paired Site-Level Significance Comparisons
    site_preds_path = PROJECT_ROOT / "experiments" / "logs" / "site_preds"
    if site_preds_path.exists() and any(site_preds_path.glob("*.npz")):
        run_cmd([
            sys.executable, "src/training/evaluate.py",
            "--paired-report",
        ], "Computing Paired Site-Level Delta-IoU Bootstrap CIs")

    run_abl = args.include_all or args.include_ablations
    run_sft = args.include_all or args.include_source_ft
    run_10s = args.include_all or args.include_ten_seed
    run_ep50 = args.include_all or args.include_ep50
    run_bn = args.include_all or args.include_bn_reest
    run_bn_ft = args.include_bn_ft
    run_rev = args.include_revision_suite
    run_aud = args.include_all or args.include_control_audits

    if run_abl:
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_target.yaml",
            "--site-counts", "5,20,all", "--seeds", "42,7,2024",
            "--epochs", str(args.epochs_target), "--device", actual_device, "--resume",
            "--output-file", "experiments/logs/unet_target_sweep_results.json",
            *prob_flag,
        ], "Running Matched-Budget Target U-Net Sweep (3 budgets x 3 seeds)")
        for cfg_path, lbl in [
            ("configs/prithvi_lora.yaml", "Prithvi-100M (6B)"),
            ("configs/prithvi_rgb_lora.yaml", "Prithvi-100M (RGB)"),
        ]:
            run_cmd([
                sys.executable, "src/training/adapt.py",
                "--config", cfg_path,
                "--site-counts", "all", "--seeds", "42,7,2024",
                "--epochs", str(args.epochs_adapt), "--norm-mode", "pretrain_hls",
                "--device", actual_device, "--resume",
                "--output-file", "experiments/logs/prithvi_hls_norm_check.json",
                *prob_flag,
            ], f"Running {lbl} pretrain_hls Normalization Check (all sites, 3 seeds)")
        run_cmd([
            sys.executable, "src/training/adapt.py",
            "--config", "configs/prithvi_lora.yaml",
            "--site-counts", "all", "--seeds", "42",
            "--epochs", str(args.epochs_adapt), "--norm-mode", "pretrain_hls",
            "--device", actual_device, "--resume",
            "--output-file", "experiments/logs/prithvi_hls_final.json",
            "--preds-dir", "experiments/logs/control_preds_ep30",
            *prob_flag,
        ], "Running Prithvi-100M (6B) pretrain_hls Final-Epoch Control Run (seed=42)")
        run_cmd([
            sys.executable, "src/training/ablate_source_unet.py",
            "--device", actual_device, "--batch-size", "16", "--n-boot", "1000",
        ], "Running Zero-Train Source U-Net Collapse Ablation")
        sync_logs_to_drive()

    if run_sft:
        for ep, pred_dir in [("30", "experiments/logs/control_preds_ep30"), ("50", "experiments/logs/control_site_preds")]:
            run_cmd([
                sys.executable, "src/training/train.py",
                "--config", "configs/unet_source_ft.yaml",
                "--site-counts", "5,20", "--seeds", "42,7,2024",
                "--epochs", ep, "--device", actual_device, "--resume",
                "--output-file", f"experiments/logs/unet_source_ft_ep{ep}.json",
                "--preds-dir", pred_dir,
                *prob_flag,
            ], f"Training Warm-Started Source-FT U-Net ({ep} epochs, 5/20 sites)")
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_target.yaml",
            "--site-counts", "5,20,all", "--seeds", "42,7,2024",
            "--epochs", "50", "--device", actual_device, "--resume",
            "--output-file", "experiments/logs/unet_target_controls_ep50.json",
            "--preds-dir", "experiments/logs/control_site_preds",
            *prob_flag,
        ], "Archival Target U-Net Control-Logit Sweep (3 seeds)")
        run_cmd([
            sys.executable, "src/training/adapt.py",
            "--config", "configs/dinov2_lora.yaml",
            "--site-counts", "5,20,all", "--seeds", "42,7,2024",
            "--epochs", "30", "--device", actual_device, "--resume", "--save-checkpoint",
            "--output-file", "experiments/logs/dinov2_controls_ep30.json",
            "--preds-dir", "experiments/logs/control_site_preds",
            *prob_flag,
        ], "Archival DINOv2-LoRA Control-Logit Sweep (3 seeds)")
        sync_logs_to_drive()

    if run_10s:
        extra_seeds = "101,202,303,404,505,606,707"
        for script, cfg, ep, out_f in [
            ("src/training/adapt.py", "configs/dinov2_lora.yaml", "30", "experiments/logs/ten_seed_dinov2_20_ep30.json"),
            ("src/training/train.py", "configs/unet_target.yaml", "50", "experiments/logs/ten_seed_unet_target_20.json"),
            ("src/training/train.py", "configs/unet_source_ft.yaml", "50", "experiments/logs/ten_seed_unet_source_ft_20.json"),
        ]:
            run_cmd([
                sys.executable, script, "--config", cfg,
                "--site-counts", "20", "--seeds", extra_seeds, "--epochs", ep,
                "--device", actual_device, "--resume",
                "--output-file", out_f, "--preds-dir", "experiments/logs/control_site_preds",
                *prob_flag,
            ], f"Running 10-Seed 20-Site Extension ({cfg}, {ep} epochs)")
        sync_logs_to_drive()

    if run_ep50:
        ten_seeds = "42,7,2024,101,202,303,404,505,606,707"
        for sched, out_f, pdir in [
            ("none", "experiments/logs/ten_seed_dinov2_20_ep50.json", "experiments/logs/dinov2_20_ep50_preds"),
            ("cosine", "experiments/logs/ten_seed_dinov2_20_ep50_cosine.json", "experiments/logs/dinov2_20_ep50_cosine_preds"),
        ]:
            run_cmd([
                sys.executable, "src/training/adapt.py",
                "--config", "configs/dinov2_lora.yaml",
                "--site-counts", "20", "--seeds", ten_seeds, "--epochs", "50",
                "--lr-scheduler", sched, "--device", actual_device, "--resume",
                "--output-file", out_f, "--preds-dir", pdir,
                *prob_flag,
            ], f"Running 50-Epoch DINOv2-LoRA 10-Seed Extension (lr_scheduler={sched})")
        sync_logs_to_drive()

    if run_bn:
        run_cmd([
            sys.executable, "src/training/ablate_source_unet.py",
            "--bn-reest", "--device", actual_device, "--batch-size", "16", "--n-boot", "1000",
        ], "Running 0-Step Source U-Net MENA BatchNorm Re-Estimation Control")
        run_cmd([
            sys.executable, "src/training/ablate_source_unet.py",
            "--eval-val", "--device", actual_device, "--batch-size", "16", "--n-boot", "1000",
        ], "Evaluating All 8 Zero-Step Source U-Net Conditions on Morocco Val & Held-Out Test")
        sync_logs_to_drive()

    if run_bn_ft:
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_source_ft.yaml",
            "--init-checkpoint", "experiments/checkpoints/unet_source/best_model.pt",
            "--bn-reest-init",
            "--site-counts", "5,20", "--seeds", "42,7,2024",
            "--epochs", "50", "--device", actual_device, "--resume",
            "--output-file", "experiments/logs/unet_source_ft_bn_init.json",
            "--preds-dir", "experiments/logs/bn_init_preds",
            *prob_flag,
        ], "Running Optional Source-FT U-Net from BN-Re-Estimated Checkpoint (5/20 sites, 3 seeds)")
        sync_logs_to_drive()

    if run_rev:
        ten_seeds = "42,7,2024,101,202,303,404,505,606,707"
        rev_prob = ["--save-probs"]
        # Suite R1: Frozen-BN Source-FT control (locks BN stats & affine to test BN drift confound)
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_source_ft.yaml",
            "--freeze-bn", "--freeze-bn-affine",
            "--site-counts", "5,20", "--seeds", "42,7,2024",
            "--epochs", "50", "--device", actual_device, "--resume",
            *rev_prob,
            "--output-file", "experiments/logs/unet_source_ft_frozen_bn.json",
            "--preds-dir", "experiments/logs/revision_preds/frozen_bn",
        ], "Revision Suite R1: Frozen-BN Source-FT U-Net (5/20 sites, 3 seeds)")
        # Suite R2: 5-site negative-balanced control (augment up to 10 desert negatives)
        for script, cfg, ep, out_f in [
            ("src/training/train.py", "configs/unet_target.yaml", "50", "experiments/logs/ablation_balanced5_unet_target.json"),
            ("src/training/train.py", "configs/unet_source_ft.yaml", "50", "experiments/logs/ablation_balanced5_unet_source_ft.json"),
            ("src/training/adapt.py", "configs/dinov2_lora.yaml", "30", "experiments/logs/ablation_balanced5_dinov2_lora.json"),
        ]:
            run_cmd([
                sys.executable, script, "--config", cfg,
                "--site-counts", "5", "--seeds", "42,7,2024", "--epochs", ep,
                "--balanced-negatives", "10", "--device", actual_device, "--resume",
                *rev_prob,
                "--output-file", out_f,
                "--preds-dir", "experiments/logs/revision_preds/balanced5",
            ], f"Revision Suite R2: Balanced-Negative 5-Site Control ({cfg})")
        sync_logs_to_drive()
        # Suite R3: Radiometric brightness/contrast jitter augmentation on U-Nets
        for cfg, out_f in [
            ("configs/unet_target.yaml", "experiments/logs/ablation_brightaug_unet_target.json"),
            ("configs/unet_source_ft.yaml", "experiments/logs/ablation_brightaug_unet_source_ft.json"),
        ]:
            run_cmd([
                sys.executable, "src/training/train.py",
                "--config", cfg, "--bright-aug",
                "--site-counts", "5,20", "--seeds", "42,7,2024",
                "--epochs", "50", "--device", actual_device, "--resume",
                *rev_prob,
                "--output-file", out_f,
                "--preds-dir", "experiments/logs/revision_preds/brightaug",
            ], f"Revision Suite R3: Brightness-Aug U-Net ({cfg}, 5/20 sites)")
        # Suite R4: Schedule-matched 10-seed parity (Source-FT const LR & DINOv2-LoRA 80 ep) + ConvProbe LR sweep
        run_cmd([
            sys.executable, "src/training/train.py",
            "--config", "configs/unet_source_ft.yaml",
            "--lr-scheduler", "none",
            "--site-counts", "20", "--seeds", ten_seeds, "--epochs", "50",
            "--device", actual_device, "--resume", *rev_prob,
            "--output-file", "experiments/logs/ablation_source_ft_20_const.json",
            "--preds-dir", "experiments/logs/revision_preds/source_ft_const",
        ], "Revision Suite R4a: Constant-LR Source-FT U-Net (20 sites, 10 seeds, 50 ep)")
        run_cmd([
            sys.executable, "src/training/adapt.py",
            "--config", "configs/dinov2_lora.yaml",
            "--lr-scheduler", "none",
            "--site-counts", "20", "--seeds", ten_seeds, "--epochs", "80",
            "--device", actual_device, "--resume", *rev_prob,
            "--output-file", "experiments/logs/ablation_dinov2_20_ep80_const.json",
            "--preds-dir", "experiments/logs/revision_preds/dinov2_ep80",
        ], "Revision Suite R4b: Step/Epoch-Matched DINOv2-LoRA (20 sites, 10 seeds, 80 ep)")
        for cfg, out_f in [
            ("configs/dinov2_probe.yaml", "experiments/logs/ablation_dinov2_probe_lr1e3.json"),
            ("configs/prithvi_probe.yaml", "experiments/logs/ablation_prithvi_probe_lr1e3.json"),
        ]:
            run_cmd([
                sys.executable, "src/training/adapt.py",
                "--config", cfg, "--lr", "0.001",
                "--site-counts", "20", "--seeds", "42,7,2024", "--epochs", "30",
                "--device", actual_device, "--resume", *rev_prob,
                "--output-file", out_f,
                "--preds-dir", "experiments/logs/revision_preds/probe_lr1e3",
            ], f"Revision Suite R4c: ConvProbe LR=1e-3 Control ({cfg}, 20 sites)")
        sync_logs_to_drive()
        # Suite R5: Prithvi-4B (no-SWIR) LoRA & DINOv2 Full Fine-Tuning
        for cfg, out_f in [
            ("configs/prithvi_noswir_lora.yaml", "experiments/logs/ablation_prithvi_noswir_lora.json"),
            ("configs/dinov2_full_ft.yaml", "experiments/logs/ablation_dinov2_full_ft.json"),
        ]:
            run_cmd([
                sys.executable, "src/training/adapt.py",
                "--config", cfg,
                "--site-counts", "5,20,all", "--seeds", "42,7,2024", "--epochs", "30",
                "--device", actual_device, "--resume", *rev_prob,
                "--output-file", out_f,
                "--preds-dir", "experiments/logs/revision_preds/models",
            ], f"Revision Suite R5: Model & Spectral Extension ({cfg}, 3 budgets x 3 seeds)")
        # Suite R6: Unsupervised AdaBN vs TENT & Validation Threshold Calibration
        run_cmd([
            sys.executable, "src/training/ablate_source_unet.py",
            "--tent", "--device", actual_device, "--batch-size", "16", "--n-boot", "1000",
            "--tent-epochs", "3", "--tent-lr", "0.0001",
            "--output-file", "experiments/logs/source_unet_tta.json",
        ], "Revision Suite R6: AdaBN vs TENT Unsupervised TTA & Val-Threshold Calibration")
        sync_logs_to_drive()

    if run_aud:
        run_cmd([
            sys.executable, "src/training/evaluate.py",
            "--paired-report", "--control-report",
            "--site-preds-dir", "experiments/logs/control_site_preds",
            "--output", "experiments/logs/paired_comparisons_controls.json",
            "--control-output", "experiments/logs/control_mcnemar_comparisons.json",
        ], "Computing Control-Cohort Paired & McNemar Reports")
        run_cmd([
            sys.executable, "src/training/evaluate.py", "--auc-report",
            "--site-preds-dir", "experiments/logs/control_site_preds",
        ], "Computing Final-Epoch & Chip-Bootstrap AUC Reports")
        run_cmd([
            sys.executable, "src/visualization/inspect_flagged_controls.py",
            "--device", actual_device, "--min-fp-pixels", "5", "--pure-neg-sample", "6",
        ], "Generating Flagged Desert Control Audit Sheet & Details")
        run_cmd([
            sys.executable, "src/visualization/inspect_flagged_controls.py",
            "--offline-audit", "--site-preds-dir", "experiments/logs/control_site_preds",
            "--min-fp-pixels", "5",
        ], "Generating Pure-Negative & Recurring 20-Site Contact Sheets")
        sync_logs_to_drive()

    # Part 5: Re-generate Publication Figures
    run_cmd([sys.executable, "reproduce.py", "--figures"], "Regenerating All 300 DPI Publication Figures")

    # Part 6: Run Full Verification Suite
    run_cmd([sys.executable, "reproduce.py"], "Running Full Benchmark Verification Suite")

    print("\n" + "="*70)
    print("ALL EXPERIMENTS, LOGS, AND FIGURES SUCCESSFULLY RETRAINED & VERIFIED!")
    print("="*70)


if __name__ == "__main__":
    main()

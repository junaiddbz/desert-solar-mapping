"""
src/training/adapt.py
=====================
LoRA adaptation and evaluation script for foundation models (DINOv2, Prithvi-EO)
on MENA desert solar farm mapping.

Experimental design:
- Adaptation Protocol A (primary: from pretrained foundation model).
- Adaptation Protocol B (secondary: from source-trained checkpoint).
- Absolute site count label fraction sweep [5, 20, all] with nested subsets per seed.
- Multi-seed evaluation with site-level bootstrap confidence intervals (95% BCa).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Union, List, Optional, Tuple, Dict

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.dinov2 import build_dinov2_model, DINOv2Segmentor
from src.models.prithvi import build_prithvi_model, PrithviSegmentor
from src.models.unet import SolarUNet
from src.training.losses import DiceBCELoss
from src.training.evaluate import (
    calibrate_best_threshold,
    compute_metrics,
    evaluate_at_threshold,
    site_bootstrap_iou,
    evaluate_test_suite,
    extract_final_epoch_metrics,
    save_site_predictions_npz,
    report_results,
)
from src.data.chips import ChipDataset
from src.data.normalization import load_stats, resolve_norm_stats
from src.utils.seed_utils import (
    set_seed,
    build_nested_subsets,
    filter_manifest_by_sites,
    select_balanced_negative_chips,
    seed_worker,
    make_dataloader_generator,
)
from src.utils.logging_utils import ExperimentLogger, sha256_file


def get_model(config: dict, device: torch.device):
    model_name = config.get("model", {}).get("name", "dinov2").lower()
    if "dinov2" in model_name:
        model = build_dinov2_model(config)
    elif "prithvi" in model_name:
        model = build_prithvi_model(config)
    elif "unet" in model_name:
        in_ch = config.get("model", {}).get("in_channels", 6)
        model = SolarUNet(in_channels=in_ch, classes=1)
    else:
        raise ValueError(f"Unknown model name in config: {model_name}")
    return model.to(device)


def assert_lora_gradient_isolation(model: nn.Module, model_name: str, config: dict):
    """
    Verify parameter isolation for both LoRA adaptation and frozen-backbone linear probing:
    - LoRA mode: LoRA target modules wrapped, base backbone frozen, head trainable.
    - Probe mode (probe_only=True): 0 backbone/LoRA trainable params, head trainable.
    """
    is_full_ft = bool(config.get("adaptation", {}).get("full_finetune", False))
    is_probe = bool(config.get("adaptation", {}).get("probe_only", False)) and not is_full_ft
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable_params) > 0, "FATAL: No trainable parameters found in model!"

    if is_full_ft:
        backbone_trainable = [n for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
        assert len(backbone_trainable) > 0, "FATAL: Full fine-tuning enabled, but backbone parameters are frozen!"
        mode_tag = "Full Fine-Tune"
    elif is_probe:
        unintended = [n for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
        assert not unintended, f"FATAL: Probe mode enabled, but non-head parameters remain trainable: {unintended[:5]}"
        mode_tag = "Linear Probe"
    else:
        lora_params = [(n, p) for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
        assert len(lora_params) > 0, f"FATAL: LoRA enabled, but no trainable LoRA parameters ('lora_') found in {model_name}!"

        if "dinov2" in model_name:
            has_target = any(t in n for n, _ in lora_params for t in ("query", "value", "q_proj", "v_proj"))
            assert has_target, "FATAL: DINOv2 LoRA target modules ('query'/'value' or 'q_proj'/'v_proj') were not wrapped!"
        elif "prithvi" in model_name:
            has_target = any("qkv" in n for n, _ in lora_params)
            assert has_target, "FATAL: Prithvi LoRA target modules ('qkv') were not wrapped!"

        unintended = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n and not n.startswith("head")]
        assert not unintended, f"FATAL: Unintended base backbone parameters remain trainable: {unintended[:5]}"
        mode_tag = "LoRA"

    head_trainable = [n for n, p in model.named_parameters() if n.startswith("head") and p.requires_grad]
    assert len(head_trainable) > 0, "FATAL: Segmentation head parameters are not trainable!"

    trainable_count = sum(p.numel() for p in trainable_params)
    pct_trainable = 100.0 * trainable_count / max(1, total_params)
    print(f"[{mode_tag} Gradient Audit] {model_name}: {trainable_count:,} / {total_params:,} parameters trainable ({pct_trainable:.2f}%).")


def run_smoke_check(config: dict, device: torch.device):
    """Run production-batch forward, backward, AMP scaling, real-data I/O, and gradient isolation smoke check."""
    model_name = config.get("model", {}).get("name", "dinov2").lower()
    batch_size = int(config.get("training", {}).get("batch_size", 16))
    seed = int(config.get("seed", 42))
    set_seed(seed)
    print(f"\n{'='*70}\n[SMOKE CHECK] Starting pre-flight verification for {model_name} on {device} (batch_size={batch_size})...\n{'='*70}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = get_model(config, device)
    assert_lora_gradient_isolation(model, model_name, config)

    ckpt_meta = getattr(model, "checkpoint_metadata", {})
    print(f"[Checkpoint Provenance] backbone={ckpt_meta.get('backbone', 'unknown')} | "
          f"resolved_commit={ckpt_meta.get('resolved_commit', 'unknown')} | "
          f"sha256={ckpt_meta.get('checkpoint_sha256', 'unknown')}")

    bands = config.get("data", {}).get("bands_s2", ["B2", "B3", "B4", "B8A", "B11", "B12"])
    in_mode = config.get("model", {}).get("input_bands", "rgb" if "dinov2" in model_name else "6b")
    if "dinov2" in model_name or in_mode == "rgb":
        data_bands = ["B4", "B3", "B2"]
    elif in_mode == "no_swir":
        data_bands = ["B2", "B3", "B4", "B8A"]
    else:
        data_bands = bands
    in_ch = len(data_bands)

    manifest_path = Path("data/processed/chips/manifest.json")
    if manifest_path.exists():
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        train_manifest = [c for c in manifest if c.get("split") == "train"]
        norm_stats_path = Path("data/splits/norm_stats.json")
        if not norm_stats_path.exists():
            norm_stats_path = Path("data/processed/norm_stats.json")
        norm_stats = load_stats(str(norm_stats_path)) if norm_stats_path.exists() else {}
        smoke_ds = ChipDataset(train_manifest, norm_stats=norm_stats, band_names=data_bands, augment=True)
        smoke_loader = DataLoader(
            smoke_ds,
            batch_size=batch_size,
            shuffle=True,
            worker_init_fn=seed_worker,
            generator=make_dataloader_generator(seed),
        )
        batch_x, batch_y = next(iter(smoke_loader))
        assert torch.isfinite(batch_x).all(), "Non-finite pixel values in normalized ChipDataset batch!"
        assert torch.isin(batch_y, torch.tensor([0.0, 1.0])).all(), "Non-binary mask labels in ChipDataset batch!"
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        batch_source = f"real ChipDataset ({len(train_manifest)} train chips, bands={data_bands})"
    else:
        batch_x = torch.randn(batch_size, in_ch, 256, 256, device=device)
        batch_y = torch.zeros(batch_size, 1, 256, 256, device=device)
        batch_y[:, :, 64:192, 64:192] = 1.0
        batch_source = "synthetic fallback (manifest missing)"

    actual_bs = batch_x.shape[0]
    use_amp = (device.type == "cuda") and bool(config.get("training", {}).get("mixed_precision", True))
    amp_mod = getattr(torch, "amp", None)
    if amp_mod is not None and hasattr(amp_mod, "GradScaler"):
        scaler = amp_mod.GradScaler("cuda", enabled=use_amp)
        autocast_ctx = lambda: amp_mod.autocast("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=use_amp)
    criterion = DiceBCELoss()

    model.train()
    with autocast_ctx():
        out = model(batch_x)
        loss = criterion(out, batch_y)

    assert out.shape == (actual_bs, 1, 256, 256), f"Output shape mismatch: expected ({actual_bs}, 1, 256, 256), got {out.shape}"
    assert torch.isfinite(loss).item(), f"Loss is not finite: {loss.item()}"

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    optimizer.zero_grad()
    if use_amp:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    # Check gradients on trainable parameters
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Gradient missing for trainable parameter: {n}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient detected in: {n}"

    if device.type == "cuda":
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"Peak GPU VRAM allocated during production batch size {actual_bs}: {peak_vram:.1f} MB")

    print(f"[SMOKE CHECK PASS] {model_name} verified ({batch_source}): batch_size={actual_bs}, output shape {out.shape}, loss {loss.item():.4f}, AMP={use_amp}, all gradients finite.")
    print("=" * 70)


# Filter helper re-exported from src.utils.seed_utils for shared reuse across adapt.py and train.py


def run_adaptation(
    config: dict,
    site_count: Union[int, str],
    seed: int,
    manifest: list,
    norm_stats: dict,
    device: torch.device,
    logger: ExperimentLogger = None,
    norm_mode: str = "target_welford",
    norm_stats_hash: str = "",
    save_checkpoint: bool = False,
    preds_dir: str = "experiments/logs/site_preds",
    lr_scheduler: str = "none",
    lr_override: Optional[float] = None,
    bright_aug: bool = False,
    balanced_negatives: int = 0,
    save_probs: bool = False,
    domain: str = "train",
    init_checkpoint: Optional[str] = None,
) -> dict:
    set_seed(seed)
    bands = config.get("data", {}).get("bands_s2", ["B2", "B3", "B4", "B8A", "B11", "B12"])
    model_name = config.get("model", {}).get("name", "dinov2").lower()

    # Determine input channels for dataset
    in_mode = config.get("model", {}).get("input_bands", "rgb" if "dinov2" in model_name else "6b")
    if "dinov2" in model_name or in_mode == "rgb":
        # RGB only: B4(red), B3(green), B2(blue)
        data_bands = ["B4", "B3", "B2"]
    elif in_mode == "no_swir":
        data_bands = ["B2", "B3", "B4", "B8A"]
    else:
        data_bands = bands

    test_manifest = [c for c in manifest if c.get("split") == "test"]
    if domain == "source":
        all_source_chips = [c for c in manifest if c.get("split") == "source"]
        source_sites = sorted(list({c["site_id"] for c in all_source_chips}))
        rng = np.random.default_rng(seed)
        shuffled_sites = rng.permutation(source_sites)
        n_val_sites = max(1, int(len(source_sites) * 0.20))
        val_sites_set = set(shuffled_sites[:n_val_sites])
        train_sites_set = set(shuffled_sites[n_val_sites:])
        train_manifest_all = [c for c in all_source_chips if c["site_id"] in train_sites_set]
        val_manifest = [c for c in all_source_chips if c["site_id"] in val_sites_set]
    else:
        train_manifest_all = [c for c in manifest if c.get("split") == "train"]
        val_manifest = [c for c in manifest if c.get("split") == "val"]

    n_boot = int(config.get("evaluation", {}).get("bootstrap_n", config.get("bootstrap_n", 1000)))
    ci_level = float(config.get("evaluation", {}).get("bootstrap_ci", config.get("bootstrap_ci", 95.0)))

    import hashlib
    manifest_p = Path("data/processed/chips/manifest.json")
    manifest_hash = hashlib.sha256(manifest_p.read_bytes()).hexdigest() if manifest_p.exists() else "unknown"
    cfg_for_hash = dict(config)
    if norm_mode != "target_welford":
        cfg_for_hash["norm_mode"] = norm_mode
    if lr_scheduler != "none":
        cfg_for_hash["lr_scheduler"] = lr_scheduler
    if lr_override is not None:
        cfg_for_hash["lr"] = float(lr_override)
    if bright_aug:
        cfg_for_hash["bright_aug"] = True
    if balanced_negatives > 0:
        cfg_for_hash["balanced_negatives"] = int(balanced_negatives)
    if domain != "train":
        cfg_for_hash["domain"] = domain
    if init_checkpoint:
        cfg_for_hash["init_checkpoint"] = str(init_checkpoint)
    config_hash = hashlib.sha256(json.dumps(cfg_for_hash, sort_keys=True, default=str).encode()).hexdigest()

    # Extract unique positive site IDs in train (so every budgeted site carries PV labels)
    all_train_site_ids = sorted(list({
        c["site_id"].split("_")[-1] if "_" in c["site_id"] else c["site_id"]
        for c in train_manifest_all
        if c.get("is_positive", True)
    }))

    selected_sites = None
    if domain != "source" and site_count != "all" and isinstance(site_count, int):
        subsets = build_nested_subsets(all_train_site_ids, [site_count], seed=seed)
        selected_sites = set(subsets.get(site_count, list(subsets.values())[-1]))
        train_manifest = select_balanced_negative_chips(
            train_manifest_all, selected_sites, n_neg_target=int(balanced_negatives), seed=seed
        )
    else:
        train_manifest = train_manifest_all

    print(f"\n--- Running Adaptation: Model={model_name}, Domain={domain}, SiteCount={site_count}, Seed={seed} ---")
    print(f"Train chips: {len(train_manifest)}, Val chips: {len(val_manifest)}, Test chips: {len(test_manifest)}")

    train_ds = ChipDataset(train_manifest, norm_stats=norm_stats, band_names=data_bands, augment=True, bright_aug=bright_aug)
    val_ds = ChipDataset(val_manifest, norm_stats=norm_stats, band_names=data_bands, augment=False)
    test_ds = ChipDataset(test_manifest, norm_stats=norm_stats, band_names=data_bands, augment=False)

    batch_size = config.get("training", {}).get("batch_size", 16)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_ds) > batch_size and len(train_ds) % batch_size == 1),
        worker_init_fn=seed_worker,
        generator=make_dataloader_generator(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = get_model(config, device)
    init_ckpt_sha256 = None
    if init_checkpoint:
        ckpt_p = Path(init_checkpoint)
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Initialization checkpoint not found: {init_checkpoint}")
        try:
            payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(ckpt_p, map_location="cpu")
        sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        model.load_state_dict(sd, strict=True)
        init_ckpt_sha256 = sha256_file(str(ckpt_p))
        print(f"Initialized {model_name} weights from {ckpt_p} (sha256={init_ckpt_sha256[:12]}...)")
    assert_lora_gradient_isolation(model, model_name, config)

    # Mixed Precision (AMP) configuration
    use_amp = (device.type == "cuda") and bool(config.get("training", {}).get("mixed_precision", True))
    amp_mod = getattr(torch, "amp", None)
    if amp_mod is not None and hasattr(amp_mod, "GradScaler"):
        scaler = amp_mod.GradScaler("cuda", enabled=use_amp)
        autocast_ctx = lambda: amp_mod.autocast("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=use_amp)
    print(f"Mixed Precision (AMP): {'ENABLED (GradScaler)' if use_amp else 'DISABLED (FP32)'}")

    criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)

    lr = float(lr_override if lr_override is not None else config.get("training", {}).get("lr", 3e-4))
    wd = float(config.get("training", {}).get("weight_decay", 1e-4))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)

    epochs = config.get("training", {}).get("epochs", 30)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        if lr_scheduler == "cosine"
        else None
    )
    best_val_iou = -1.0
    best_epoch = 0
    val_iou_history = []
    best_state_dict = None
    last_state_dict = None
    best_val_by_site_true = {}
    best_val_by_site_pred = {}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            with autocast_ctx():
                logits = model(imgs)
                loss = criterion(logits, masks)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        # Validation — collect per-site predictions for consistent
        # site-level IoU (same aggregation method as the test metric).
        model.eval()
        val_y_true_by_site = {}
        val_y_pred_by_site = {}
        with torch.no_grad():
            with autocast_ctx():
                for i, (imgs, masks) in enumerate(val_loader):
                    imgs = imgs.to(device)
                    logits = model(imgs)
                    preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(bool)
                    targets = masks.numpy().astype(bool)

                    for b_idx in range(imgs.size(0)):
                        chip_idx = i * batch_size + b_idx
                        if chip_idx < len(val_manifest):
                            sid = val_manifest[chip_idx]["site_id"]
                            val_y_true_by_site.setdefault(sid, []).append(targets[b_idx])
                            val_y_pred_by_site.setdefault(sid, []).append(preds[b_idx])

        if len(val_y_true_by_site) > 0:
            # Micro-averaged IoU (used for model selection — standard)
            y_p = np.concatenate([p.flatten() for arrs in val_y_pred_by_site.values() for p in arrs])
            y_t = np.concatenate([t.flatten() for arrs in val_y_true_by_site.values() for t in arrs])
            val_metrics = compute_metrics(y_t, y_p)
            val_iou = val_metrics["iou"]
        else:
            val_iou = 0.0

        val_iou_history.append(float(val_iou))
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # Snapshot per-site val data at best epoch for bootstrap CI
            best_val_by_site_true = {s: np.concatenate(arrs) for s, arrs in val_y_true_by_site.items()}
            best_val_by_site_pred = {s: np.concatenate(arrs) for s, arrs in val_y_pred_by_site.items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            avg_tl = train_loss / max(1, len(train_ds))
            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | Train Loss: {avg_tl:.4f} | "
                f"Val IoU (micro): {val_iou:.4f} | Best: {best_val_iou:.4f}",
                flush=True,
            )

        if epoch == epochs:
            last_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if scheduler is not None:
            scheduler.step()

    # Compute site-level bootstrap CI on val at best epoch (consistent with test)
    if best_val_iou > 0 and len(best_val_by_site_true) > 0:
        val_boot_mean, val_boot_lo, val_boot_hi = site_bootstrap_iou(
            best_val_by_site_true, best_val_by_site_pred, n_boot=n_boot, ci=ci_level, seed=seed)
    else:
        val_boot_mean, val_boot_lo, val_boot_hi = 0.0, 0.0, 0.0

    def _run_eval_pass(loader=None, manifest_entries=None):
        loader = loader or test_loader
        manifest_entries = manifest_entries or test_manifest
        model.eval()
        recs = []
        with torch.no_grad():
            with autocast_ctx():
                for i, (imgs, masks) in enumerate(loader):
                    imgs = imgs.to(device)
                    logits = model(imgs)
                    probs = torch.sigmoid(logits).cpu().numpy()
                    preds = (probs > 0.5).astype(bool)
                    targets = masks.numpy().astype(bool)

                    for b in range(imgs.size(0)):
                        idx = i * batch_size + b
                        if idx < len(manifest_entries):
                            entry = manifest_entries[idx]
                            recs.append({
                                "chip_id": entry.get("chip_id", f"chip_{idx}"),
                                "site_id": entry["site_id"],
                                "region": entry.get("region", "unknown"),
                                "stratum": entry.get("stratum", "positive_site" if entry.get("is_positive", True) else "negative"),
                                "is_positive": bool(entry.get("is_positive", True)),
                                "y_true": targets[b].squeeze(),
                                "y_pred": preds[b].squeeze(),
                                "y_prob": probs[b].squeeze(),
                            })
        return recs

    # Evaluate best model on test set (separating positive sites & negative controls)
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    chip_records = _run_eval_pass()
    test_eval = evaluate_test_suite(chip_records, n_boot=n_boot, ci=ci_level, seed=seed)
    val_recs_best = _run_eval_pass(val_loader, val_manifest)
    best_cal_th, best_cal_val_iou = calibrate_best_threshold(val_recs_best)
    best_cal_test = evaluate_at_threshold(chip_records, threshold=best_cal_th)
    test_eval["best_val_threshold"] = best_cal_th
    test_eval["best_val_calibrated_iou"] = best_cal_val_iou
    test_eval["test_iou_at_val_threshold"] = best_cal_test["test_point_iou"]
    test_eval["neg_fpr5_at_val_threshold"] = best_cal_test["neg_chip_fp_rate"]

    final_epoch_metrics = None
    last_recs = None
    if last_state_dict is not None:
        model.load_state_dict(last_state_dict)
        last_recs = _run_eval_pass()
        last_eval = evaluate_test_suite(last_recs, n_boot=n_boot, ci=ci_level, seed=seed)
        val_recs_fin = _run_eval_pass(val_loader, val_manifest)
        fin_cal_th, _ = calibrate_best_threshold(val_recs_fin)
        fin_cal_test = evaluate_at_threshold(last_recs, threshold=fin_cal_th)
        final_epoch_metrics = extract_final_epoch_metrics(
            last_eval,
            epoch=int(epochs),
            val_iou=float(val_iou_history[-1]) if val_iou_history else 0.0,
            val_iou_key="val_iou_micro",
            fin_cal_th=fin_cal_th,
            fin_cal_test=fin_cal_test,
        )
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
    point_iou = test_eval["test_point_iou"]
    mean_iou = test_eval["test_boot_mean_iou"]
    ci_low = test_eval["test_ci_lower"]
    ci_high = test_eval["test_ci_upper"]

    try:
        import transformers
        transformers_ver = getattr(transformers, "__version__", "unknown")
    except ImportError:
        transformers_ver = "unknown"
    try:
        import peft
        peft_ver = getattr(peft, "__version__", "unknown")
    except ImportError:
        peft_ver = "unknown"

    is_full_ft = bool(config.get("adaptation", {}).get("full_finetune", False))
    is_probe = bool(config.get("adaptation", {}).get("probe_only", False)) and not is_full_ft
    input_bands = config.get("model", {}).get("input_bands", "rgb" if "dinov2" in model_name else "6b")
    mode_lbl = "full_ft" if is_full_ft else ("probe" if is_probe else "lora")
    default_variant = f"{model_name}_{input_bands}_{mode_lbl}" if "prithvi" in model_name else f"{model_name}_{mode_lbl}"
    model_variant = config.get("model", {}).get("variant", default_variant)
    tag_suffix = ("_source" if domain == "source" else "") + ("_src_init" if init_checkpoint else "")
    run_variant = f"{model_variant}{tag_suffix}"

    if chip_records:
        sc_tag = str(site_count).lower()
        norm_suffix = f"_{norm_mode}" if norm_mode != "target_welford" else ""
        lr_suffix = f"_lr{float(lr):g}" if lr_override is not None else ""
        save_site_predictions_npz(
            chip_records,
            str(Path(preds_dir) / f"{run_variant}{norm_suffix}{lr_suffix}_{sc_tag}_seed{seed}.npz"),
            save_probs=save_probs,
        )
        if last_recs:
            save_site_predictions_npz(
                last_recs,
                str(Path(preds_dir) / "final_epoch" / f"{run_variant}{norm_suffix}{lr_suffix}_{sc_tag}_seed{seed}.npz"),
                save_probs=save_probs,
            )
        if save_checkpoint and best_state_dict is not None:
            ckpt_dir = Path(f"experiments/checkpoints/{run_variant}{norm_suffix}{lr_suffix}_{sc_tag}_seed{seed}")
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state_dict,
                    "epoch": best_epoch,
                    "best_val_iou_micro": float(best_val_iou),
                    "variant": run_variant,
                    "domain": domain,
                    "norm_mode": norm_mode,
                    "site_count": site_count,
                    "seed": seed,
                    "config": config,
                },
                ckpt_dir / "best_model.pt",
            )
            if last_state_dict is not None:
                torch.save(
                    {
                        "model_state_dict": last_state_dict,
                        "epoch": int(epochs),
                        "variant": run_variant,
                        "domain": domain,
                        "norm_mode": norm_mode,
                        "site_count": site_count,
                        "seed": seed,
                        "config": config,
                    },
                    ckpt_dir / "final_model.pt",
                )
            print(f"Saved model checkpoint to {ckpt_dir / 'best_model.pt'}")

    backbone_name = config.get("model", {}).get("backbone", "unknown")
    model_revision = config.get("model", {}).get("revision", "main")
    ckpt_meta = getattr(model, "checkpoint_metadata", {})

    result = {
        "model": model_name,
        "variant": run_variant,
        "domain": domain,
        "init_checkpoint_path": str(init_checkpoint) if init_checkpoint else None,
        "init_checkpoint_sha256": init_ckpt_sha256,
        "adaptation_mode": "full_finetune" if is_full_ft else ("linear_probe" if is_probe else "lora"),
        "input_bands": input_bands,
        "lr": float(lr),
        "bright_aug": bool(bright_aug),
        "balanced_negatives": int(balanced_negatives),
        "norm_mode": norm_mode,
        "norm_stats_hash": norm_stats_hash,
        "backbone": backbone_name,
        "model_revision": model_revision,
        "checkpoint_provenance": {
            "backbone": backbone_name,
            "revision": model_revision,
            "resolved_commit": ckpt_meta.get("resolved_commit", "unknown"),
            "checkpoint_file": ckpt_meta.get("checkpoint_file", "unknown"),
            "checkpoint_sha256": ckpt_meta.get("checkpoint_sha256", "unknown"),
            "torch_version": torch.__version__,
            "transformers_version": transformers_ver,
            "peft_version": peft_ver,
            "precision_mode": "fp16_amp" if use_amp else "fp32",
        },
        "site_count": site_count,
        "seed": seed,
        "dataset_manifest_hash": manifest_hash,
        "config_hash": config_hash,
        "selected_site_ids": sorted(list(selected_sites)) if selected_sites is not None else "all",
        "batch_size": int(batch_size),
        "steps_per_epoch": int(len(train_loader)),
        "optimizer_steps_total": int(epochs * len(train_loader)),
        "epochs": int(epochs),
        "lr_scheduler": lr_scheduler,
        "best_val_iou_micro": float(best_val_iou),
        "best_epoch": int(best_epoch),
        "val_iou_history": val_iou_history,
        "best_val_iou_boot": float(val_boot_mean),
        "best_val_ci_lower": float(val_boot_lo),
        "best_val_ci_upper": float(val_boot_hi),
        **test_eval,
        "final_epoch_metrics": final_epoch_metrics,
        "ci_method": "site_bootstrap_bca",
        "n_boot": n_boot,
        "ci_level": ci_level,
        "formatted_result": f"{point_iou:.4f} [95% BCa CI: {ci_low:.4f}, {ci_high:.4f}]",
    }
    print(f"Result [{model_variant}]: Val IoU (micro)={best_val_iou:.4f} | Test IoU={result['formatted_result']} | IoU@1px={test_eval['test_iou_1px']:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(description="LoRA Adaptation and Evaluation")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--site-counts", type=str, default="5,20,all")
    parser.add_argument("--seeds", type=str, default="42,7,2024")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--epochs", type=int, default=None, help="Override adaptation epochs")
    parser.add_argument("--output-file", type=str, default="experiments/logs/adaptation_results.json",
                        help="Path to output JSON file")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="Dedicated directory for complete run isolation (overrides output-file)")
    parser.add_argument("--clean", action="store_true",
                        help="Start fresh without merging legacy results from existing file")
    parser.add_argument("--resume", action="store_true",
                        help="Skip (variant, site_count, seed) runs already present with matching manifest & config hash")
    parser.add_argument("--archive-existing", action="store_true", default=True,
                        help="Automatically archive existing file to .bak when running with --clean")
    parser.add_argument("--smoke-check", action="store_true",
                        help="Run single-batch forward/backward/AMP gradient-isolation smoke check and exit")
    parser.add_argument("--norm-mode", type=str, default="target_welford", choices=["target_welford", "source_welford", "pretrain_hls"],
                        help="Channel normalization statistics: target_welford (default), source_welford, or official Prithvi HLS stats")
    parser.add_argument("--domain", type=str, default="auto", choices=["auto", "source", "train"],
                        help="Dataset split domain: auto (reads config, defaults to train), source (687 temperate chips), or train (267 MENA chips)")
    parser.add_argument("--init-checkpoint", type=str, default=None,
                        help="Optional pretrained adaptation checkpoint (.pt) for source-to-target LoRA initialization")
    parser.add_argument("--save-checkpoint", action="store_true",
                        help="Persist best and final model_state_dict under experiments/checkpoints/ for qualitative overlays and sensitivity inference")
    parser.add_argument("--preds-dir", type=str, default="experiments/logs/site_preds",
                        help="Directory to write per-site .npz prediction masks (prevents overwriting primary archives during isolated checks)")
    parser.add_argument("--lr-scheduler", type=str, default="none", choices=["none", "cosine"],
                        help="Optional learning-rate scheduler: none (default constant lr) or cosine annealing")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning-rate override")
    parser.add_argument("--bright-aug", action="store_true", help="Enable radiometric brightness/contrast jitter augmentation")
    parser.add_argument("--balanced-negatives", type=int, default=0, help="Augment low-shot subset up to K negative desert training chips")
    parser.add_argument("--save-probs", action="store_true", help="Save float16 pixel probability maps inside .npz archives")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Merge base config if 'defaults' directive is present (Hydra-style)
    defaults = config.pop("defaults", [])
    if defaults:
        config_dir = Path(args.config).resolve().parent
        for base_name in defaults:
            base_path = config_dir / f"{base_name}.yaml"
            if base_path.exists():
                with open(base_path, "r") as fb:
                    base_cfg = yaml.safe_load(fb) or {}
                # Deep-merge: base is the default, config overrides
                for key, val in base_cfg.items():
                    if key == "defaults":
                        continue
                    if key not in config:
                        config[key] = val
                    elif isinstance(val, dict) and isinstance(config[key], dict):
                        # Merge nested dicts (base provides defaults, config overrides)
                        merged = {**val, **config[key]}
                        config[key] = merged

    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
        print(f"Overriding adaptation epochs to: {args.epochs}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    if args.smoke_check:
        run_smoke_check(config, device)
        return

    manifest_path = Path("data/processed/chips/manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest {manifest_path} not found. Run download_chips_batch.py first.")

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    norm_stats, norm_stats_hash = resolve_norm_stats(args.norm_mode)
    if args.norm_mode != "target_welford":
        print(f"Using norm_mode={args.norm_mode} (sha256={norm_stats_hash[:12]}...)")

    site_counts = []
    for sc in args.site_counts.split(","):
        sc = sc.strip()
        site_counts.append(int(sc) if sc.isdigit() else sc)

    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    if args.run_dir is not None:
        out_file = Path(args.run_dir) / "adaptation_results.json"
    else:
        out_file = Path(args.output_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    import hashlib
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    cfg_for_hash = dict(config)
    if args.norm_mode != "target_welford":
        cfg_for_hash["norm_mode"] = args.norm_mode
    if args.lr_scheduler != "none":
        cfg_for_hash["lr_scheduler"] = args.lr_scheduler
    if args.lr is not None:
        cfg_for_hash["lr"] = float(args.lr)
    eff_domain = config.get("training", {}).get("domain", "train") if args.domain == "auto" else args.domain
    if args.bright_aug:
        cfg_for_hash["bright_aug"] = True
    if args.balanced_negatives > 0:
        cfg_for_hash["balanced_negatives"] = int(args.balanced_negatives)
    if eff_domain != "train":
        cfg_for_hash["domain"] = eff_domain
    if args.init_checkpoint:
        cfg_for_hash["init_checkpoint"] = str(args.init_checkpoint)
    config_hash = hashlib.sha256(json.dumps(cfg_for_hash, sort_keys=True, default=str).encode()).hexdigest()
    model_name = config.get("model", {}).get("name", "dinov2").lower()
    is_full_ft = bool(config.get("adaptation", {}).get("full_finetune", False))
    is_probe = bool(config.get("adaptation", {}).get("probe_only", False)) and not is_full_ft
    input_bands = config.get("model", {}).get("input_bands", "rgb" if "dinov2" in model_name else "6b")
    mode_lbl = "full_ft" if is_full_ft else ("probe" if is_probe else "lora")
    default_variant = f"{model_name}_{input_bands}_{mode_lbl}" if "prithvi" in model_name else f"{model_name}_{mode_lbl}"
    base_variant = config.get("model", {}).get("variant", default_variant)
    tag_suffix = ("_source" if eff_domain == "source" else "") + ("_src_init" if args.init_checkpoint else "")
    model_variant = f"{base_variant}{tag_suffix}"

    def _key(r):
        return (r.get("variant", r.get("model")), str(r.get("site_count")), str(r.get("seed")))

    if args.clean and not args.resume:
        if out_file.exists() and args.archive_existing:
            import time
            import shutil
            ts = time.strftime("%Y%m%d_%H%M%S")
            archive_p = out_file.with_name(f"{out_file.stem}_archive_{ts}.json")
            shutil.copy2(out_file, archive_p)
            print(f"Clean run requested: archived existing results to {archive_p.name}")
        merged = []
    elif out_file.exists():
        with open(out_file, "r") as f:
            try:
                merged = json.load(f)
            except json.JSONDecodeError:
                merged = []
    else:
        merged = []

    plain_cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    completed_keys = {
        _key(r) for r in merged
        if r.get("dataset_manifest_hash") == manifest_hash
        and r.get("norm_mode", "target_welford") == args.norm_mode
        and r.get("lr_scheduler", "none") == args.lr_scheduler
        and (
            r.get("config_hash") == config_hash
            or (
                eff_domain == "train"
                and not args.init_checkpoint
                and args.norm_mode != "target_welford"
                and args.lr_scheduler == "none"
                and r.get("config_hash") == plain_cfg_hash
            )
        )
    }

    for sc in site_counts:
        for s in seeds:
            run_key = (model_variant, str(sc), str(s))
            if args.resume and run_key in completed_keys:
                print(f"[Resume Skip] {model_variant} | site_count={sc} | seed={s} already completed with matching hashes.")
                continue
            res = run_adaptation(
                config=config,
                site_count=sc,
                seed=s,
                manifest=manifest,
                norm_stats=norm_stats,
                device=device,
                norm_mode=args.norm_mode,
                norm_stats_hash=norm_stats_hash,
                save_checkpoint=args.save_checkpoint,
                preds_dir=args.preds_dir,
                lr_scheduler=args.lr_scheduler,
                lr_override=args.lr,
                bright_aug=args.bright_aug,
                balanced_negatives=args.balanced_negatives,
                save_probs=args.save_probs,
                domain=eff_domain,
                init_checkpoint=args.init_checkpoint,
            )
            merged = [r for r in merged if _key(r) != _key(res)] + [res]
            tmp_out = out_file.with_name(f".{out_file.name}.tmp")
            with open(tmp_out, "w") as f:
                json.dump(merged, f, indent=2)
            os.replace(tmp_out, out_file)
            print(f"Checkpoint saved to {out_file} ({len(merged)} total entries)")

    print(f"\nAll adaptation runs finished. Results atomically saved to {out_file} ({len(merged)} total entries)")


if __name__ == "__main__":
    main()


"""Zero-train inference ablation for Source U-Net collapse mechanisms.

Evaluates the frozen temperate Source U-Net checkpoint on the held-out test
chips across four preprocessing regimes to separate global normalization shift
from per-chip contrast inversion and blue-band reliance:
  1. ``source_welford``: baseline temperate source train z-score (control)
  2. ``target_welford``: MENA target train z-score (removes global band shift)
  3. ``per_chip_zscore``: independent per-chip band z-scoring
  4. ``source_welford_blue_zeroed``: baseline source z-score with Band 2 (Blue) zeroed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.data.normalization import (
    CANONICAL_S2_BANDS,
    compute_exact_source_train_stats,
    resolve_norm_stats,
    sync_source_train_norm_stats,
)
from src.training.evaluate import calibrate_best_threshold, evaluate_at_threshold, evaluate_test_suite, save_site_predictions_npz
from src.utils.logging_utils import sha256_file


def _stats_to_arrays(stats: dict, bands: List[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Convert per-band normalization statistics mapping to (means, safe_stds) float32 vectors."""
    band_list = list(bands or CANONICAL_S2_BANDS)
    means = np.array([stats[b]["mean"] for b in band_list], dtype=np.float32)
    raw_stds = np.array([stats[b]["std"] for b in band_list], dtype=np.float32)
    stds = np.where(raw_stds == 0.0, np.float32(1.0), raw_stds).astype(np.float32)
    return means, stds


def _load_source_checkpoint(checkpoint_path: Path, device_str: str):
    """Instantiate SolarUNet and load Source checkpoint weights onto target device."""
    import torch
    from src.models.unet import SolarUNet

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    model = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=6, classes=1).to(device)
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device


def _extract_val_summary(val_eval: dict) -> dict:
    """Extract Morocco validation selection metrics matching training validate() micro-IoU."""
    floors = val_eval.get("neg_fp_by_floor", {})
    n_pos = int(val_eval.get("n_test_positive_chips", 0))
    n_neg = int(val_eval.get("n_test_negative_chips", 0))
    return {
        "n_val_chips": n_pos + n_neg,
        "n_val_positive_chips": n_pos,
        "n_val_negative_chips": n_neg,
        "val_all_pooled_iou": float(val_eval.get("test_all_pooled_iou", 0.0)),
        "val_pos_pooled_iou": float(val_eval.get("test_point_iou", 0.0)),
        "val_pos_ci_lower": float(val_eval.get("test_ci_lower", 0.0)),
        "val_pos_ci_upper": float(val_eval.get("test_ci_upper", 0.0)),
        "val_iou_1px": float(val_eval.get("test_iou_1px", 0.0)),
        "val_neg_fpr_5px": val_eval.get("neg_chip_fp_rate"),
        "val_neg_fpr_50px": floors.get("50", {}).get("neg_chip_fp_rate"),
        "val_neg_fpr_500px": floors.get("500", {}).get("neg_chip_fp_rate"),
        "val_neg_fp_per_100km2": val_eval.get("neg_fp_per_100km2"),
    }


ABLATION_CONDITIONS: List[dict] = [
    {"name": "source_welford", "norm_mode": "source_welford", "per_chip": False, "zero_blue": False},
    {"name": "target_welford", "norm_mode": "target_welford", "per_chip": False, "zero_blue": False},
    {"name": "per_chip_zscore", "norm_mode": None, "per_chip": True, "zero_blue": False},
    {"name": "source_welford_blue_zeroed", "norm_mode": "source_welford", "per_chip": False, "zero_blue": True},
]


def _normalize_chip(
    raw: np.ndarray,
    means: np.ndarray | None,
    stds: np.ndarray | None,
    per_chip: bool,
    zero_blue: bool,
) -> np.ndarray:
    """Apply exact condition preprocessing to a (6, H, W) chip tensor."""
    if per_chip:
        c_mean = raw.mean(axis=(1, 2), keepdims=True)
        c_std = np.where(raw.std(axis=(1, 2), keepdims=True) < 1e-6, 1.0, raw.std(axis=(1, 2), keepdims=True))
        out = (raw - c_mean) / c_std
    else:
        assert means is not None and stds is not None
        out = (raw - means[:, None, None]) / stds[:, None, None]
    if zero_blue:
        out[0] = 0.0  # Channel 0 corresponds to B2 (Blue) in CHIP_BAND_ORDER
    return out.astype(np.float32)


def _eval_ablation_condition(
    model,
    device,
    test_entries: list,
    raw_imgs: list,
    raw_masks: list,
    means: np.ndarray | None,
    stds: np.ndarray | None,
    per_chip: bool,
    zero_blue: bool,
    batch_size: int,
    seed: int,
    n_boot: int,
    return_records: bool = False,
):
    """Evaluate a frozen model under one deterministic preprocessing condition."""
    import torch

    chip_records = []
    with torch.no_grad():
        for start in range(0, len(test_entries), batch_size):
            end = min(start + batch_size, len(test_entries))
            batch = np.stack([
                _normalize_chip(raw_imgs[i], means, stds, per_chip, zero_blue)
                for i in range(start, end)
            ], axis=0)
            logits = model(torch.from_numpy(batch).to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = probs > 0.5
            for b_i, idx in enumerate(range(start, end)):
                entry = test_entries[idx]
                chip_records.append({
                    "chip_id": entry.get("chip_id", f"chip_{idx}"),
                    "site_id": entry["site_id"],
                    "region": entry.get("region", "unknown"),
                    "stratum": entry.get("stratum", "positive_site" if entry.get("is_positive", True) else "negative"),
                    "is_positive": bool(entry.get("is_positive", True)),
                    "y_true": raw_masks[idx],
                    "y_pred": preds[b_i].squeeze(),
                    "y_prob": probs[b_i].squeeze(),
                })
    suite = evaluate_test_suite(chip_records, n_boot=n_boot, ci=95.0, seed=seed)
    return (suite, chip_records) if return_records else suite


def _resolve_source_norm_for_checkpoint(checkpoint_path: Path, norm_mode: str, bands: List[str]) -> dict:
    """Use checkpoint-local norm_stats_source.json when present for source_welford; else resolve globally."""
    if norm_mode == "source_welford":
        local_p = checkpoint_path.parent / "norm_stats_source.json"
        if local_p.is_file():
            try:
                cand = json.loads(local_p.read_text(encoding="utf-8"))
                if all(b in cand for b in bands):
                    return cand
            except Exception:
                pass
    stats, _ = resolve_norm_stats(norm_mode)
    return stats


def run_ablation(
    checkpoint_path: Path,
    manifest_path: Path,
    output_path: Path,
    device_str: str = "cuda",
    batch_size: int = 16,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict:
    """Evaluate Source U-Net checkpoint uniformly across all normalization ablations."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    sync_source_train_norm_stats(manifest_path=manifest_path)
    model, device = _load_source_checkpoint(checkpoint_path, device_str)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ckpt_hash = sha256_file(str(checkpoint_path))
    test_entries = [c for c in manifest if c.get("split") == "test"]
    bands = list(CANONICAL_S2_BANDS)

    raw_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in test_entries]
    raw_masks = [(np.load(c["mask_path"].replace("\\", "/")).squeeze() > 0.5) for c in test_entries]

    results: Dict[str, dict] = {}
    for cond in ABLATION_CONDITIONS:
        means = stds = None
        if cond["norm_mode"] is not None:
            stats = _resolve_source_norm_for_checkpoint(checkpoint_path, cond["norm_mode"], bands)
            means, stds = _stats_to_arrays(stats, bands)

        metrics = _eval_ablation_condition(
            model, device, test_entries, raw_imgs, raw_masks,
            means, stds, cond["per_chip"], cond["zero_blue"],
            batch_size, seed, n_boot,
        )
        results[cond["name"]] = metrics
        fpr_pct = (metrics["neg_chip_fp_rate"] or 0.0) * 100.0
        print(
            f"[Ablation {cond['name']:<26s}] Test IoU={metrics['test_point_iou']:.4f} "
            f"[{metrics['test_ci_lower']:.4f}, {metrics['test_ci_upper']:.4f}] | "
            f"IoU@1px={metrics['test_iou_1px']:.4f} | Chip FPR={fpr_pct:.2f}% ({metrics['neg_fp_per_100km2']:.2f}/100km2)"
        )

    exact_66_diag = None
    src_log_p = Path("experiments/logs/unet_source_results.json")
    if src_log_p.exists():
        exact_stats = compute_exact_source_train_stats(manifest, json.loads(src_log_p.read_text(encoding="utf-8")))
        if exact_stats is not None:
            e_means, e_stds = _stats_to_arrays(exact_stats, bands)
            e_metrics = _eval_ablation_condition(
                model, device, test_entries, raw_imgs, raw_masks,
                e_means, e_stds, False, False, batch_size, seed, n_boot,
            )
            exact_66_diag = {"norm_stats": exact_stats, **e_metrics}
            print(f"[Diagnostic exact_66train_source_welford] Test IoU={e_metrics['test_point_iou']:.4f} | Chip FPR={(e_metrics['neg_chip_fp_rate'] or 0.0)*100:.2f}%")

    payload = {
        "checkpoint_path": str(checkpoint_path).replace("\\", "/"),
        "checkpoint_sha256": ckpt_hash,
        "dataset_manifest_hash": manifest_hash,
        "n_test_chips": len(test_entries),
        "conditions": results,
    }
    if exact_66_diag is not None:
        payload["exact_66train_source_welford"] = exact_66_diag
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = output_path.with_name(f".{output_path.name}.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, output_path)
    print(f"Saved Source U-Net normalization ablation report to {output_path}")
    return payload


def _reestimate_bn_stats(
    base_model,
    device,
    unlabeled_imgs: list,
    means: np.ndarray | None,
    stds: np.ndarray | None,
    per_chip: bool,
    batch_size: int,
):
    """Deep-copy base_model and recompute BatchNorm2d running stats with zero weight updates."""
    import copy
    import torch

    cloned = copy.deepcopy(base_model).to(device)
    for mod in cloned.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None  # Exact cumulative moving average across all batches

    cloned.train()
    with torch.no_grad():
        for start in range(0, len(unlabeled_imgs), batch_size):
            end = min(start + batch_size, len(unlabeled_imgs))
            batch = np.stack([
                _normalize_chip(unlabeled_imgs[i], means, stds, per_chip, False)
                for i in range(start, end)
            ], axis=0)
            _ = cloned(torch.from_numpy(batch).to(device))
    cloned.eval()
    return cloned


def _run_tent_adaptation(
    base_model,
    device,
    target_imgs: list,
    means: np.ndarray | None,
    stds: np.ndarray | None,
    per_chip: bool,
    batch_size: int,
    epochs: int = 1,
    lr: float = 1e-4,
):
    """Test-Time Entropy Minimization (TENT) updating only BatchNorm affine params + BN stats."""
    import copy
    import torch

    cloned = copy.deepcopy(base_model).to(device)
    bn_params = []
    for p in cloned.parameters():
        p.requires_grad = False
    for mod in cloned.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.requires_grad_(True)
            for p in mod.parameters():
                if p.requires_grad:
                    bn_params.append(p)
    cloned.train()
    if not bn_params:
        cloned.eval()
        return cloned

    opt = torch.optim.Adam(bn_params, lr=lr)
    eps = 1e-6
    for _ in range(max(1, epochs)):
        for start in range(0, len(target_imgs), batch_size):
            end = min(start + batch_size, len(target_imgs))
            batch = np.stack([
                _normalize_chip(target_imgs[i], means, stds, per_chip, False)
                for i in range(start, end)
            ], axis=0)
            x = torch.from_numpy(batch).to(device)
            opt.zero_grad()
            probs = torch.sigmoid(cloned(x)).clamp(eps, 1.0 - eps)
            entropy = -(probs * torch.log(probs) + (1.0 - probs) * torch.log(1.0 - probs)).mean()
            entropy.backward()
            opt.step()
    cloned.eval()
    return cloned


def run_tta_ablation(
    checkpoint_path: Path,
    manifest_path: Path,
    output_path: Path,
    device_str: str = "cuda",
    batch_size: int = 16,
    seed: int = 42,
    n_boot: int = 1000,
    tent_epochs: int = 3,
    tent_lr: float = 1e-4,
    save_preds_dir: str = "experiments/logs/tta_preds",
) -> dict:
    """Compare Target Welford baseline, AdaBN (MENA BN), TENT, and Morocco-calibrated thresholds."""
    sync_source_train_norm_stats(manifest_path=manifest_path)
    base_model, device = _load_source_checkpoint(checkpoint_path, device_str)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ckpt_hash = sha256_file(str(checkpoint_path))
    train_entries = sorted([c for c in manifest if c.get("split") == "train"], key=lambda c: c["chip_id"])
    val_entries = [c for c in manifest if c.get("split") == "val"]
    test_entries = [c for c in manifest if c.get("split") == "test"]
    bands = list(CANONICAL_S2_BANDS)

    unlabeled_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in train_entries]
    val_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in val_entries]
    val_masks = [(np.load(c["mask_path"].replace("\\", "/")).squeeze() > 0.5) for c in val_entries]
    test_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in test_entries]
    test_masks = [(np.load(c["mask_path"].replace("\\", "/")).squeeze() > 0.5) for c in test_entries]

    results: Dict[str, dict] = {}
    for norm_mode, per_chip in (("source_welford", False), ("target_welford", False), ("per_chip_zscore", True)):
        means = stds = None
        if not per_chip:
            stats = _resolve_source_norm_for_checkpoint(checkpoint_path, norm_mode, bands)
            means, stds = _stats_to_arrays(stats, bands)
        bn_model = _reestimate_bn_stats(base_model, device, unlabeled_imgs, means, stds, per_chip, batch_size)
        tent_model = _run_tent_adaptation(
            bn_model, device, unlabeled_imgs, means, stds, per_chip, batch_size, epochs=tent_epochs, lr=tent_lr
        )
        for tag, mdl in (("base", base_model), ("adabn", bn_model), ("tent", tent_model)):
            val_eval, val_recs = _eval_ablation_condition(
                mdl, device, val_entries, val_imgs, val_masks, means, stds, per_chip, False, batch_size, seed, n_boot, return_records=True
            )
            test_eval, test_recs = _eval_ablation_condition(
                mdl, device, test_entries, test_imgs, test_masks, means, stds, per_chip, False, batch_size, seed, n_boot, return_records=True
            )
            cal_th, cal_val_iou = calibrate_best_threshold(val_recs)
            cal_test = evaluate_at_threshold(test_recs, threshold=cal_th)
            key = f"{norm_mode}_{tag}"
            if save_preds_dir:
                npz_p = Path(save_preds_dir) / f"{key}.npz"
                npz_p.parent.mkdir(parents=True, exist_ok=True)
                save_site_predictions_npz(test_recs, str(npz_p), save_probs=True)
            results[key] = {
                **test_eval,
                "best_val_threshold": cal_th,
                "val_calibrated_iou": cal_val_iou,
                "test_iou_at_val_threshold": cal_test["test_point_iou"],
                "neg_fpr5_at_val_threshold": cal_test["neg_chip_fp_rate"],
            }
            print(
                f"[TTA {key:<22s}] IoU@0.5={test_eval['test_point_iou']:.4f} | "
                f"PixAP={test_eval.get('test_pixel_ap') or 0.0:.4f} | "
                f"IoU@Cal({cal_th:.2f})={cal_test['test_point_iou'] or 0.0:.4f} | "
                f"FPR5={(test_eval['neg_chip_fp_rate'] or 0.0)*100:.2f}%"
            )

    payload = {
        "checkpoint_path": str(checkpoint_path).replace("\\", "/"),
        "checkpoint_sha256": ckpt_hash,
        "dataset_manifest_hash": manifest_hash,
        "n_unlabeled_mena_train_chips": len(train_entries),
        "tent_epochs": int(tent_epochs),
        "tent_lr": float(tent_lr),
        "conditions": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = output_path.with_name(f".{output_path.name}.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, output_path)
    print(f"Saved TTA/AdaBN/calibration report to {output_path}")
    return payload


def run_bn_reestimation_ablation(
    checkpoint_path: Path,
    manifest_path: Path,
    output_path: Path,
    device_str: str = "cuda",
    batch_size: int = 16,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict:
    """Evaluate Source U-Net before and after unlabeled MENA BatchNorm stats re-estimation."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    sync_source_train_norm_stats(manifest_path=manifest_path)
    base_model, device = _load_source_checkpoint(checkpoint_path, device_str)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ckpt_hash = sha256_file(str(checkpoint_path))
    train_entries = sorted([c for c in manifest if c.get("split") == "train"], key=lambda c: c["chip_id"])
    test_entries = [c for c in manifest if c.get("split") == "test"]
    bands = list(CANONICAL_S2_BANDS)

    unlabeled_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in train_entries]
    raw_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in test_entries]
    raw_masks = [(np.load(c["mask_path"].replace("\\", "/")).squeeze() > 0.5) for c in test_entries]

    regimes = [
        ("source_welford", False),
        ("target_welford", False),
        ("per_chip_zscore", True),
    ]
    results: Dict[str, dict] = {}
    for norm_mode, per_chip in regimes:
        means = stds = None
        if not per_chip:
            stats = _resolve_source_norm_for_checkpoint(checkpoint_path, norm_mode, bands)
            means, stds = _stats_to_arrays(stats, bands)

        m_base = _eval_ablation_condition(
            base_model, device, test_entries, raw_imgs, raw_masks,
            means, stds, per_chip, False, batch_size, seed, n_boot,
        )
        results[f"{norm_mode}_baseline"] = m_base

        bn_model = _reestimate_bn_stats(base_model, device, unlabeled_imgs, means, stds, per_chip, batch_size)
        m_bn = _eval_ablation_condition(
            bn_model, device, test_entries, raw_imgs, raw_masks,
            means, stds, per_chip, False, batch_size, seed, n_boot,
        )
        results[f"{norm_mode}_mena_bn"] = m_bn

        for tag, met in (("baseline", m_base), ("mena_bn", m_bn)):
            eg = met.get("test_by_region", {}).get("EG", {}).get("point_iou", 0.0)
            dz = met.get("test_by_region", {}).get("DZ", {}).get("point_iou", 0.0)
            print(
                f"[BN-Reest {norm_mode:<15s} | {tag:<8s}] IoU={met['test_point_iou']:.4f} "
                f"(EG={eg:.4f}, DZ={dz:.4f}) | FPR5={(met['neg_chip_fp_rate'] or 0.0)*100:.2f}%"
            )

    payload = {
        "checkpoint_path": str(checkpoint_path).replace("\\", "/"),
        "checkpoint_sha256": ckpt_hash,
        "dataset_manifest_hash": manifest_hash,
        "n_unlabeled_mena_train_chips": len(train_entries),
        "n_test_chips": len(test_entries),
        "conditions": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = output_path.with_name(f".{output_path.name}.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, output_path)
    print(f"Saved Source U-Net MENA BatchNorm re-estimation report to {output_path}")
    return payload


def run_morocco_val_selection(
    checkpoint_path: Path,
    manifest_path: Path,
    output_path: Path,
    device_str: str = "cuda",
    batch_size: int = 16,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict:
    """Evaluate all 8 zero-step Source U-Net conditions on Morocco val (for baseline selection) and held-out test."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    sync_source_train_norm_stats(manifest_path=manifest_path)
    base_model, device = _load_source_checkpoint(checkpoint_path, device_str)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ckpt_hash = sha256_file(str(checkpoint_path))
    train_entries = sorted([c for c in manifest if c.get("split") == "train"], key=lambda c: c["chip_id"])
    val_entries = [c for c in manifest if c.get("split") == "val"]
    test_entries = [c for c in manifest if c.get("split") == "test"]
    bands = list(CANONICAL_S2_BANDS)

    unlabeled_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in train_entries]
    val_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in val_entries]
    val_masks = [(np.load(c["mask_path"].replace("\\", "/")).squeeze() > 0.5) for c in val_entries]
    test_imgs = [np.load(c["img_path"].replace("\\", "/")).astype(np.float32) for c in test_entries]
    test_masks = [(np.load(c["mask_path"].replace("\\", "/")).squeeze() > 0.5) for c in test_entries]

    zero_step_specs = [
        {"name": "source_welford_baseline", "norm_mode": "source_welford", "per_chip": False, "zero_blue": False, "mena_bn": False},
        {"name": "exact_66train_source_welford", "norm_mode": "exact_66train_source_welford", "per_chip": False, "zero_blue": False, "mena_bn": False},
        {"name": "source_welford_blue_zeroed", "norm_mode": "source_welford", "per_chip": False, "zero_blue": True, "mena_bn": False},
        {"name": "target_welford_baseline", "norm_mode": "target_welford", "per_chip": False, "zero_blue": False, "mena_bn": False},
        {"name": "per_chip_zscore_baseline", "norm_mode": None, "per_chip": True, "zero_blue": False, "mena_bn": False},
        {"name": "source_welford_mena_bn", "norm_mode": "source_welford", "per_chip": False, "zero_blue": False, "mena_bn": True},
        {"name": "target_welford_mena_bn", "norm_mode": "target_welford", "per_chip": False, "zero_blue": False, "mena_bn": True},
        {"name": "per_chip_zscore_mena_bn", "norm_mode": None, "per_chip": True, "zero_blue": False, "mena_bn": True},
    ]

    exact_stats = None
    src_log_p = Path("experiments/logs/unet_source_results.json")
    if src_log_p.exists():
        exact_stats = compute_exact_source_train_stats(manifest, json.loads(src_log_p.read_text(encoding="utf-8")))

    bn_models: Dict[tuple[str | None, bool], object] = {}
    conditions: Dict[str, dict] = {}
    for spec in zero_step_specs:
        means = stds = None
        if spec["norm_mode"] == "exact_66train_source_welford":
            if exact_stats is None:
                continue
            means, stds = _stats_to_arrays(exact_stats, bands)
        elif spec["norm_mode"] is not None:
            stats, _ = resolve_norm_stats(spec["norm_mode"])
            means, stds = _stats_to_arrays(stats, bands)

        if spec["mena_bn"]:
            bn_key = (spec["norm_mode"], spec["per_chip"])
            if bn_key not in bn_models:
                bn_models[bn_key] = _reestimate_bn_stats(
                    base_model, device, unlabeled_imgs, means, stds, spec["per_chip"], batch_size
                )
            eval_model = bn_models[bn_key]
        else:
            eval_model = base_model

        val_raw, val_recs = _eval_ablation_condition(
            eval_model, device, val_entries, val_imgs, val_masks,
            means, stds, spec["per_chip"], spec["zero_blue"], batch_size, seed, n_boot, return_records=True,
        )
        val_summary = _extract_val_summary(val_raw)
        cal_th, cal_val_iou = calibrate_best_threshold(val_recs)
        test_eval, test_recs = _eval_ablation_condition(
            eval_model, device, test_entries, test_imgs, test_masks,
            means, stds, spec["per_chip"], spec["zero_blue"], batch_size, seed, n_boot, return_records=True,
        )
        cal_test = evaluate_at_threshold(test_recs, threshold=cal_th)
        conditions[spec["name"]] = {
            "norm_mode": spec["norm_mode"] or "per_chip_zscore",
            "mena_bn_reest": spec["mena_bn"],
            "zero_blue": spec["zero_blue"],
            "val": val_summary,
            "best_val_threshold": cal_th,
            "val_calibrated_iou": cal_val_iou,
            "test_iou_at_val_threshold": cal_test["test_point_iou"],
            "neg_fpr5_at_val_threshold": cal_test["neg_chip_fp_rate"],
            "test": test_eval,
        }
        print(
            f"[ValSelect {spec['name']:<28s}] "
            f"MA Val All-IoU={val_summary['val_all_pooled_iou']:.4f} "
            f"(Pos-IoU={val_summary['val_pos_pooled_iou']:.4f}, FPR5={(val_summary['val_neg_fpr_5px'] or 0.0)*100:.2f}%) | "
            f"Test IoU={test_eval['test_point_iou']:.4f}"
        )

    rank_all = sorted(
        conditions.keys(),
        key=lambda k: (conditions[k]["val"]["val_all_pooled_iou"], conditions[k]["val"]["val_pos_pooled_iou"]),
        reverse=True,
    )
    rank_pos = sorted(
        conditions.keys(),
        key=lambda k: (conditions[k]["val"]["val_pos_pooled_iou"], conditions[k]["val"]["val_all_pooled_iou"]),
        reverse=True,
    )
    winner = rank_all[0] if rank_all else None
    test_ious = [float(conditions[k]["test"]["test_point_iou"]) for k in conditions]

    payload = {
        "checkpoint_path": str(checkpoint_path).replace("\\", "/"),
        "checkpoint_sha256": ckpt_hash,
        "dataset_manifest_hash": manifest_hash,
        "selection_protocol": "morocco_val_all_pooled_iou (matching validate() stopping criterion)",
        "n_unlabeled_mena_train_chips": len(train_entries),
        "n_val_chips": len(val_entries),
        "n_test_chips": len(test_entries),
        "ranking_by_val_all_pooled_iou": rank_all,
        "ranking_by_val_pos_pooled_iou": rank_pos,
        "selected_by_morocco_val": (
            {
                "condition": winner,
                "val_all_pooled_iou": conditions[winner]["val"]["val_all_pooled_iou"],
                "val_pos_pooled_iou": conditions[winner]["val"]["val_pos_pooled_iou"],
                "val_neg_fpr_5px": conditions[winner]["val"]["val_neg_fpr_5px"],
                "test_point_iou": conditions[winner]["test"]["test_point_iou"],
                "test_ci_lower": conditions[winner]["test"]["test_ci_lower"],
                "test_ci_upper": conditions[winner]["test"]["test_ci_upper"],
                "test_neg_fpr_5px": conditions[winner]["test"]["neg_chip_fp_rate"],
                "top_by_val_pos_pooled_iou": rank_pos[0] if rank_pos else None,
            }
            if winner is not None
            else None
        ),
        "test_iou_range": (
            {"min": float(min(test_ious)), "max": float(max(test_ious)), "n_conditions": len(test_ious)}
            if test_ious
            else None
        ),
        "conditions": conditions,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = output_path.with_name(f".{output_path.name}.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, output_path)
    print(f"Saved Morocco-val zero-step selection report to {output_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-train Source U-Net collapse ablation")
    parser.add_argument("--checkpoint", type=str, default="experiments/checkpoints/unet_source/best_model.pt")
    parser.add_argument("--manifest", type=str, default="data/processed/chips/manifest.json")
    parser.add_argument("--output-file", type=str, default=None,
                        help="Output JSON path (default depends on --eval-val / --bn-reest mode)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--bn-reest", action="store_true",
                        help="Evaluate unlabeled MENA BatchNorm running-stats re-estimation across source_welford, target_welford, and per_chip_zscore")
    parser.add_argument("--eval-val", action="store_true",
                        help="Evaluate all 8 zero-step Source U-Net conditions on Morocco validation and test splits for non-peeking baseline selection")
    parser.add_argument("--tent", action="store_true",
                        help="Run AdaBN vs TENT unsupervised test-time adaptation and threshold calibration benchmark")
    parser.add_argument("--tent-epochs", type=int, default=3, help="Number of unlabeled passes for TENT adaptation")
    parser.add_argument("--tent-lr", type=float, default=1e-4, help="Adam learning rate for TENT BN affine parameters")
    parser.add_argument("--save-preds-dir", type=str, default="experiments/logs/tta_preds",
                        help="Optional directory to store per-site .npz prob maps for zero-step/TTA breakdowns")
    parser.add_argument("--smoke-check", action="store_true", help="Verify preprocessing shapes/stats locally without PyTorch")
    args = parser.parse_args()

    default_out = (
        "experiments/logs/source_unet_tta.json"
        if args.tent
        else (
            "experiments/logs/source_unet_val_selection.json"
            if args.eval_val
            else ("experiments/logs/source_unet_bn_reest.json" if args.bn_reest else "experiments/logs/source_unet_norm_ablation.json")
        )
    )
    out_path = Path(args.output_file if args.output_file is not None else default_out)

    if args.smoke_check:
        dummy = np.ones((6, 256, 256), dtype=np.float32) * 0.25
        for cond in ABLATION_CONDITIONS:
            means = stds = None
            if cond["norm_mode"] is not None:
                stats, digest = resolve_norm_stats(cond["norm_mode"])
                means, stds = _stats_to_arrays(stats, CANONICAL_S2_BANDS)
            out = _normalize_chip(dummy, means, stds, cond["per_chip"], cond["zero_blue"])
            assert out.shape == (6, 256, 256) and np.all(np.isfinite(out))
            if cond["zero_blue"]:
                assert np.all(out[0] == 0.0)
        mp = Path(args.manifest)
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            n_tr = sum(1 for c in m if c.get("split") == "train")
            n_val = sum(1 for c in m if c.get("split") == "val")
            n_val_pos = sum(1 for c in m if c.get("split") == "val" and c.get("is_positive", True))
            n_val_neg = sum(1 for c in m if c.get("split") == "val" and not c.get("is_positive", True))
            assert n_tr > 0, f"Expected positive number of MENA train chips for BN re-estimation, got {n_tr}"
            assert n_val > 0 and n_val_pos > 0 and n_val_neg > 0, (
                f"Expected non-empty Morocco val positive & hard-negative chips, got {n_val} ({n_val_pos} pos, {n_val_neg} neg)"
            )
        print("[SMOKE CHECK PASS] Source U-Net ablation preprocessing, BN manifest, and Morocco val split verified.")
        return

    if args.tent:
        run_tta_ablation(
            checkpoint_path=Path(args.checkpoint),
            manifest_path=Path(args.manifest),
            output_path=out_path,
            device_str=args.device,
            batch_size=args.batch_size,
            seed=args.seed,
            n_boot=args.n_boot,
            tent_epochs=args.tent_epochs,
            tent_lr=args.tent_lr,
            save_preds_dir=args.save_preds_dir,
        )
        return

    if args.eval_val:
        run_morocco_val_selection(
            checkpoint_path=Path(args.checkpoint),
            manifest_path=Path(args.manifest),
            output_path=out_path,
            device_str=args.device,
            batch_size=args.batch_size,
            seed=args.seed,
            n_boot=args.n_boot,
        )
        return

    if args.bn_reest:
        run_bn_reestimation_ablation(
            checkpoint_path=Path(args.checkpoint),
            manifest_path=Path(args.manifest),
            output_path=out_path,
            device_str=args.device,
            batch_size=args.batch_size,
            seed=args.seed,
            n_boot=args.n_boot,
        )
        return

    run_ablation(
        checkpoint_path=Path(args.checkpoint),
        manifest_path=Path(args.manifest),
        output_path=out_path,
        device_str=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()

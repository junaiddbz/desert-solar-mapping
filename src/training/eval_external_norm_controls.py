"""Inference-only external normalization & TTA controls over the 73 locked external chips.

Directly tests the paper's normalization / BatchNorm thesis outside MENA without
any target-label retraining by evaluating locked checkpoints under:
  1. ``ext_welford`` (``ExtW``): channel-wise Welford mean/SD across all 73 unlabeled external chips.
  2. ``per_chip_zscore`` (``PerChipZ``): per-chip per-channel z-scoring.
  3. ``ext_welford_adabn`` (``ExtW + AdaBN``): exact cumulative BN running-stat update over the 73
     unlabeled external chips under ``ExtW`` (BN U-Nets only, zero weight updates).
  4. ``ext_welford_tent`` (``ExtW + TENT``): 3-epoch test-time entropy minimization (lr=1e-4) on
     BN affine parameters + stats over the 73 unlabeled external chips under ``ExtW`` (BN U-Nets only).
  5. ``gulfw_adabn`` (``GulfW + AdaBN``): exact cumulative BN running-stat update under locked
     Gulf/Jordan ``target_welford`` standardization (isolates BN moment shift from input offset).

Outputs exact 14-complex Ex-Glasshouse (excluding ``external_test_tzsam_57011``) pooled Pos-IoU,
14-complex x N-seed 95% CIs, leave-one-complex-out (LOCO) threshold Pos-IoU, Pos-AP + 95% CIs,
Israel-only Pos-AP, M6/M5 macros, and 35-control / 32-ex-OMN FPR@5 to
``experiments/logs/external_norm_controls.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.ablate_source_unet import _reestimate_bn_stats, _run_tent_adaptation
from src.training.checkpointed_and_external_audits import (
    EXCLUDED_GLASSHOUSE_SITE,
    _bootstrap_external_pos_ap_ci,
    _build_complex_matrices,
    _cluster_sign_and_bootstrap_stats,
    _load_external_npz_arrays,
)
from src.training.colab_drive_audits import hierarchical_site_seed_bootstrap
from src.training.cpu_statistical_audits import holm_adjust_pure
from src.training.eval_external_partition import (
    _build_model_from_entry,
    _select_checkpoint_entries,
    discover_checkpoint_entries,
    verify_external_lock,
)
from src.training.evaluate import save_site_predictions_npz
from src.data.normalization import CANONICAL_S2_BANDS, resolve_norm_stats


# Cohort definitions matching key Table XII rows (exact dir_name prefixes)
TARGET_COHORT_SPECS: List[Tuple[str, str, str]] = [
    ("unet_source", "unet_source", "best"),
    ("unet_source_rgb", "unet_source_rgb", "best"),
    ("unet_target_all", "unet_target_all_seed", "final"),
    ("unet_source_ft_all", "unet_source_ft_all_seed", "final"),
    ("unet_source_ft_rgb_all", "unet_source_ft_rgb_all_seed", "final"),
    ("unet_source_ft_20_lr5e-05", "unet_source_ft_20_lr5e-05_seed", "final"),
    ("unet_source_ft_20_default", "unet_source_ft_20_seed", "best"),
    ("dinov2_lora_source", "dinov2_lora_source_source_welford_all_seed42", "final"),
    ("dinov2_lora_all", "dinov2_lora_all_seed", "final"),
    ("dinov2_lora_src_init_all", "dinov2_lora_src_init_all_seed", "final"),
]


def compute_external_pool_welford_stats(raw_imgs: Sequence[np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Compute exact global channel-wise mean and population std across all unlabeled external chips."""
    if not raw_imgs:
        raise ValueError("raw_imgs must be non-empty")
    stacked = np.stack([np.asarray(im, dtype=np.float64) for im in raw_imgs], axis=0)  # (N, 6, H, W)
    if stacked.ndim != 4 or stacked.shape[1] != len(CANONICAL_S2_BANDS):
        raise ValueError(f"Expected (N, 6, H, W) external chips, got {stacked.shape}")
    out: Dict[str, Dict[str, float]] = {}
    for bi, bname in enumerate(CANONICAL_S2_BANDS):
        vals = stacked[:, bi, :, :]
        finite = vals[np.isfinite(vals)]
        mu = float(np.mean(finite)) if finite.size else 0.0
        sd = float(np.std(finite)) if finite.size else 1.0
        out[bname] = {"mean": mu, "std": max(1e-6, sd)}
    return out


def normalize_external_chips(
    raw_imgs: Sequence[np.ndarray],
    band_indices: Sequence[int],
    mode: str,
    stats: Optional[Dict[str, Dict[str, float]]] = None,
    bands: Sequence[str] = CANONICAL_S2_BANDS,
) -> np.ndarray:
    """Normalize a list of (6, H, W) external chips under 'global' (stats) or 'per_chip_zscore'."""
    idxs = list(band_indices)
    if mode == "per_chip_zscore":
        normed = []
        for arr in raw_imgs:
            sub = np.asarray(arr, dtype=np.float32)[idxs]
            mu = np.mean(sub, axis=(1, 2), keepdims=True)
            sd = np.maximum(1e-6, np.std(sub, axis=(1, 2), keepdims=True))
            normed.append((sub - mu) / sd)
        return np.stack(normed, axis=0)
    if stats is None:
        raise ValueError(f"stats required for normalization mode={mode!r}")
    means = np.array([stats[b]["mean"] for b in bands], dtype=np.float32)[:, None, None]
    stds = np.array([max(1e-6, stats[b]["std"]) for b in bands], dtype=np.float32)[:, None, None]
    return np.stack([(np.asarray(arr, dtype=np.float32)[idxs] - means) / stds for arr in raw_imgs], axis=0)


def _match_cohort_for_entry(entry: dict) -> Optional[str]:
    dname = str(entry.get("dir_name", ""))
    ck = str(entry.get("ckpt_kind", ""))
    # Group legacy seed=42 unet_source with unet_source_seed7 and unet_source_seed2024
    if ck == "best" and (dname == "unet_source" or dname.startswith("unet_source_seed")):
        return "unet_source"
    # Dynamically group source-paired Source-FT cohorts across any CV-selected LR or default LR
    if ck == "final" and dname.startswith("unet_source_ft_srcpaired_"):
        for s_tok in ("_seed42", "_seed7", "_seed2024"):
            if dname.endswith(s_tok):
                return dname[: -len(s_tok)]
    for cohort_name, prefix, req_kind in TARGET_COHORT_SPECS:
        if ck != req_kind:
            continue
        if prefix.endswith("_seed") or prefix.endswith("_seed42"):
            if dname.startswith(prefix):
                return cohort_name
        else:
            if dname == prefix:
                return cohort_name
    return None


def _has_batchnorm2d(model) -> bool:
    import torch

    return any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())


def _infer_probs(model, x_all: np.ndarray, device, batch_size: int = 16) -> np.ndarray:
    import torch

    model.eval()
    probs_list = []
    with torch.no_grad():
        for start in range(0, len(x_all), max(1, int(batch_size))):
            xb = torch.from_numpy(x_all[start : start + batch_size]).to(device)
            logits = model(xb).float()
            if logits.ndim == 4 and logits.shape[1] == 1:
                logits = logits[:, 0]
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def run_external_norm_controls(
    repo_root: str | Path = ".",
    manifest_path: str = "data/external_test/manifest.json",
    lock_path: str = "data/external_test/external_lock.json",
    checkpoints_root: str = "experiments/checkpoints",
    preds_dir: str = "experiments/logs/external_norm_ctrl_preds",
    output_json: str = "experiments/logs/external_norm_controls.json",
    device_str: str = "cuda",
    batch_size: int = 16,
    tent_epochs: int = 3,
    tent_lr: float = 1e-4,
    n_boot: int = 2000,
    seed: int = 42,
    verify_lock: bool = True,
) -> dict:
    """Evaluate locked checkpoints on the 73 external chips under ExtW, PerChipZ, AdaBN, and TENT."""
    import torch

    root = Path(repo_root).resolve()
    man_p = root / manifest_path
    lck_p = root / lock_path
    pdir = root / preds_dir
    out_p = root / output_json
    pdir.mkdir(parents=True, exist_ok=True)

    if verify_lock:
        ext_manifest, _ = verify_external_lock(man_p, lck_p, root)
    else:
        ext_manifest = json.loads(man_p.read_text(encoding="utf-8"))

    raw_imgs = [np.load(root / c["img_path"]).astype(np.float32) for c in ext_manifest]
    masks = [np.load(root / c["mask_path"]).squeeze() > 0.5 for c in ext_manifest]
    chip_regions = [str(c.get("region", "unknown")) for c in ext_manifest]
    exgh_indices = [i for i, c in enumerate(ext_manifest) if str(c.get("site_id", "")) != EXCLUDED_GLASSHOUSE_SITE]
    exgh_raw_imgs = [raw_imgs[i] for i in exgh_indices]
    unique_regions = sorted(set(chip_regions))

    ext_welford_stats = compute_external_pool_welford_stats(raw_imgs)
    ext_welford_exgh_stats = compute_external_pool_welford_stats(exgh_raw_imgs)
    # Strictly inductive Leave-One-Country-Out (LOCO) Welford stats over non-glasshouse chips from the other 5 countries
    loco_welford_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    loco_pool_indices: Dict[str, List[int]] = {}
    for reg in unique_regions:
        pool_idx = [i for i in exgh_indices if chip_regions[i] != reg]
        if not pool_idx:
            pool_idx = list(exgh_indices)
        loco_pool_indices[reg] = pool_idx
        loco_welford_stats[reg] = compute_external_pool_welford_stats([raw_imgs[i] for i in pool_idx])
    gulf_welford_stats, _ = resolve_norm_stats("target_welford", base_dir=root)
    band_to_idx = {b: i for i, b in enumerate(CANONICAL_S2_BANDS)}

    entries = discover_checkpoint_entries(root / checkpoints_root)
    chosen = _select_checkpoint_entries(entries, ckpt_policy="final_or_source_best")
    # Also retain best_model entries for cohorts explicitly requesting 'best' (e.g., 20-site default-LR Source-FT)
    chosen_keys = {(e["dir_name"], e["ckpt_kind"]) for e in chosen}
    for e in entries:
        if (e["dir_name"], e["ckpt_kind"]) not in chosen_keys and _match_cohort_for_entry(e) is not None:
            chosen.append(e)
            chosen_keys.add((e["dir_name"], e["ckpt_kind"]))
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    # Group selected checkpoints by target cohort
    cohort_entries: Dict[str, List[dict]] = {}
    for e in chosen:
        cname = _match_cohort_for_entry(e)
        if cname:
            cohort_entries.setdefault(cname, []).append(e)

    per_run_recs: Dict[str, Dict[str, dict]] = {}  # (cohort__cond) -> {ckpt_key: rec}
    for cohort_name, c_entries in sorted(cohort_entries.items()):
        for entry in sorted(c_entries, key=lambda x: x["dir_name"]):
            pt_p = Path(entry["ckpt_path"])
            try:
                payload = torch.load(pt_p, map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(pt_p, map_location="cpu")

            base_model, bands, arch, _ = _build_model_from_entry(entry, payload, root, device)
            idxs = [band_to_idx[b] for b in bands]
            is_bn = ("unet" in cohort_name) and _has_batchnorm2d(base_model)

            # Slice raw chips to model's exact bands for _reestimate_bn_stats / _run_tent_adaptation (1D means/stds)
            sliced_imgs = [arr[idxs] for arr in raw_imgs]
            sliced_exgh_imgs = [sliced_imgs[i] for i in exgh_indices]
            ext_means = np.array([ext_welford_stats[b]["mean"] for b in bands], dtype=np.float32)
            ext_stds = np.array([max(1e-6, ext_welford_stats[b]["std"]) for b in bands], dtype=np.float32)
            exgh_means = np.array([ext_welford_exgh_stats[b]["mean"] for b in bands], dtype=np.float32)
            exgh_stds = np.array([max(1e-6, ext_welford_exgh_stats[b]["std"]) for b in bands], dtype=np.float32)
            gulf_means = np.array([gulf_welford_stats[b]["mean"] for b in bands], dtype=np.float32)
            gulf_stds = np.array([max(1e-6, gulf_welford_stats[b]["std"]) for b in bands], dtype=np.float32)

            conditions = ["ext_welford", "ext_welford_exgh", "loco_ext_welford", "per_chip_zscore"]
            if is_bn:
                conditions.extend([
                    "ext_welford_adabn",
                    "ext_welford_tent",
                    "ext_welford_exgh_adabn",
                    "ext_welford_exgh_tent",
                    "loco_ext_welford_adabn",
                    "loco_ext_welford_tent",
                    "gulfw_adabn",
                ])

            for cond in conditions:
                if cond == "ext_welford":
                    probs_arr = _infer_probs(
                        base_model, normalize_external_chips(raw_imgs, idxs, "global", ext_welford_stats, bands), device, batch_size=batch_size
                    )
                elif cond == "ext_welford_exgh":
                    probs_arr = _infer_probs(
                        base_model, normalize_external_chips(raw_imgs, idxs, "global", ext_welford_exgh_stats, bands), device, batch_size=batch_size
                    )
                elif cond == "per_chip_zscore":
                    probs_arr = _infer_probs(
                        base_model, normalize_external_chips(raw_imgs, idxs, "per_chip_zscore", None, bands), device, batch_size=batch_size
                    )
                elif cond == "ext_welford_adabn":
                    model_eval = _reestimate_bn_stats(base_model, device, sliced_imgs, ext_means, ext_stds, False, batch_size)
                    probs_arr = _infer_probs(
                        model_eval, normalize_external_chips(raw_imgs, idxs, "global", ext_welford_stats, bands), device, batch_size=batch_size
                    )
                elif cond == "ext_welford_tent":
                    model_eval = _run_tent_adaptation(
                        base_model, device, sliced_imgs, ext_means, ext_stds, False, batch_size, epochs=tent_epochs, lr=tent_lr
                    )
                    probs_arr = _infer_probs(
                        model_eval, normalize_external_chips(raw_imgs, idxs, "global", ext_welford_stats, bands), device, batch_size=batch_size
                    )
                elif cond == "ext_welford_exgh_adabn":
                    model_eval = _reestimate_bn_stats(base_model, device, sliced_exgh_imgs, exgh_means, exgh_stds, False, batch_size)
                    probs_arr = _infer_probs(
                        model_eval, normalize_external_chips(raw_imgs, idxs, "global", ext_welford_exgh_stats, bands), device, batch_size=batch_size
                    )
                elif cond == "ext_welford_exgh_tent":
                    model_eval = _run_tent_adaptation(
                        base_model, device, sliced_exgh_imgs, exgh_means, exgh_stds, False, batch_size, epochs=tent_epochs, lr=tent_lr
                    )
                    probs_arr = _infer_probs(
                        model_eval, normalize_external_chips(raw_imgs, idxs, "global", ext_welford_exgh_stats, bands), device, batch_size=batch_size
                    )
                elif cond in ("loco_ext_welford", "loco_ext_welford_adabn", "loco_ext_welford_tent"):
                    # Strictly inductive country-held-out adaptation: fit only on non-GH chips from the other 5 countries
                    probs_arr = np.zeros((len(raw_imgs), raw_imgs[0].shape[1], raw_imgs[0].shape[2]), dtype=np.float32)
                    for reg in unique_regions:
                        eval_idx = [i for i, r in enumerate(chip_regions) if r == reg]
                        if not eval_idx:
                            continue
                        st_reg = loco_welford_stats[reg]
                        m_reg = np.array([st_reg[b]["mean"] for b in bands], dtype=np.float32)
                        s_reg = np.array([max(1e-6, st_reg[b]["std"]) for b in bands], dtype=np.float32)
                        pool_sliced = [sliced_imgs[i] for i in loco_pool_indices[reg]]
                        if cond == "loco_ext_welford":
                            model_reg = base_model
                        elif cond == "loco_ext_welford_adabn":
                            model_reg = _reestimate_bn_stats(base_model, device, pool_sliced, m_reg, s_reg, False, batch_size)
                        else:
                            model_reg = _run_tent_adaptation(
                                base_model, device, pool_sliced, m_reg, s_reg, False, batch_size, epochs=tent_epochs, lr=tent_lr
                            )
                        x_reg = normalize_external_chips([raw_imgs[i] for i in eval_idx], idxs, "global", st_reg, bands)
                        p_reg = _infer_probs(model_reg, x_reg, device, batch_size=batch_size)
                        for loc_i, orig_i in enumerate(eval_idx):
                            probs_arr[orig_i] = p_reg[loc_i]
                elif cond == "gulfw_adabn":
                    model_eval = _reestimate_bn_stats(base_model, device, sliced_imgs, gulf_means, gulf_stds, False, batch_size)
                    probs_arr = _infer_probs(
                        model_eval, normalize_external_chips(raw_imgs, idxs, "global", gulf_welford_stats, bands), device, batch_size=batch_size
                    )
                else:
                    continue
                chip_records = []
                for idx_c, c in enumerate(ext_manifest):
                    p2d = probs_arr[idx_c]
                    chip_records.append({
                        "chip_id": c["chip_id"],
                        "site_id": c["site_id"],
                        "region": c["region"],
                        "stratum": c.get("stratum", "positive_site" if c.get("is_positive", True) else "negative"),
                        "is_positive": bool(c.get("is_positive", True)),
                        "y_true": masks[idx_c].astype(np.uint8),
                        "y_pred": (p2d > 0.5).astype(np.uint8),
                        "y_prob": p2d.astype(np.float32),
                    })
                npz_p = pdir / f"{entry['dir_name']}__{entry['ckpt_kind']}__{cond}.npz"
                save_site_predictions_npz(chip_records, str(npz_p), save_probs=True)
                rec = _load_external_npz_arrays(npz_p, ext_manifest, exclude_site_ids=(EXCLUDED_GLASSHOUSE_SITE,))
                rec["dir_name"] = entry["dir_name"]
                rec["ckpt_kind"] = entry["ckpt_kind"]
                rec["condition"] = cond
                grp_key = f"{cohort_name}__{cond}"
                per_run_recs.setdefault(grp_key, {})[entry["dir_name"]] = rec
                print(
                    f"  [{grp_key:<42s} | {entry['dir_name']}] "
                    f"ExGH-IoU={rec['pos_iou']:.4f} | LOCO={rec['loco_pos_iou']:.4f} | "
                    f"AP={rec['pos_ap']:.4f} | ISR-AP={rec['isr_pos_ap']:.4f} | F32={rec['neg_fpr5_ex_omn32']*100:5.2f}%",
                    flush=True,
                )

    if not per_run_recs:
        return {"status": "no_checkpoints_found"}

    sample_rec = next(iter(next(iter(per_run_recs.values())).values()))
    complex_ids = sorted(sample_rec["complex_inter"].keys())

    # Aggregate cohorts with 14-complex x N-seed CIs
    cohorts_out: Dict[str, dict] = {}
    cohort_lists: Dict[str, List[dict]] = {}
    for grp_key, rec_map in sorted(per_run_recs.items()):
        recs = [rec_map[k] for k in sorted(rec_map.keys())]
        cohort_lists[grp_key] = recs
        ia, ua = _build_complex_matrices(recs, complex_ids)
        boot = hierarchical_site_seed_bootstrap(ia, ua, n_boot=n_boot, seed=seed)
        ap_ci = _bootstrap_external_pos_ap_ci(recs, complex_ids, n_boot=min(1000, n_boot), seed=seed)
        cohorts_out[grp_key] = {
            "n_seeds": len(recs),
            "n_complexes": len(complex_ids),
            "ex_glasshouse_pos_iou_mean": float(np.mean([r["pos_iou"] for r in recs])),
            "ex_glasshouse_pos_iou_sd": float(np.std([r["pos_iou"] for r in recs], ddof=1)) if len(recs) > 1 else None,
            "ex_glasshouse_pos_iou_ci_95": boot["pooled_pct_ci_95"],
            "ex_glasshouse_loco_pos_iou_mean": float(np.mean([r["loco_pos_iou"] for r in recs if r["loco_pos_iou"] is not None])),
            "ex_glasshouse_pos_ap_mean": float(np.mean([r["pos_ap"] for r in recs if r["pos_ap"] is not None])),
            "ex_glasshouse_pos_ap_ci_95": ap_ci,
            "isr_pos_ap_mean": float(np.mean([r["isr_pos_ap"] for r in recs if r["isr_pos_ap"] is not None])),
            "isr_pos_iou_mean": float(np.mean([r["isr_pos_iou"] for r in recs if r["isr_pos_iou"] is not None])),
            "omn_ex_gh_pos_iou_mean": (
                float(np.mean([r["per_country_ex_gh_iou"]["OMN"] for r in recs if "OMN" in r["per_country_ex_gh_iou"]]))
                if any("OMN" in r["per_country_ex_gh_iou"] for r in recs) else None
            ),
            "ex_glasshouse_m6_macro_mean": float(np.mean([r["ex_gh_m6_macro"] for r in recs])),
            "ex_oman_m5_macro_mean": float(np.mean([r["ex_omn_m5_macro"] for r in recs])),
            "fpr5_all35_mean": float(np.mean([r["neg_fpr5_all35"] for r in recs])),
            "fpr5_ex_omn32_mean": float(np.mean([r["neg_fpr5_ex_omn32"] for r in recs])),
            "pred_true_ratio_mean": float(np.mean([r["pred_true_ratio"] for r in recs])),
        }

    # Paired 14-complex contrasts against existing GulfW external .npz archives when present
    paired_vs_gulfw: Dict[str, dict] = {}
    ext_eval_p = root / "experiments/logs/external_test_eval.json"
    if ext_eval_p.is_file():
        ext_eval = json.loads(ext_eval_p.read_text(encoding="utf-8"))
        ext_ckpts = ext_eval.get("checkpoints") or {}
        gulfw_map: Dict[str, List[dict]] = {}
        for k, v in sorted(ext_ckpts.items()):
            if v.get("norm_mode") != "target_welford":
                continue
            dname = k.split("__")[0]
            cname = _match_cohort_for_entry({"dir_name": dname, "ckpt_kind": v.get("ckpt_kind")})
            if cname and v.get("npz_path") and (root / v["npz_path"]).is_file():
                gulfw_map.setdefault(cname, []).append(
                    _load_external_npz_arrays(root / v["npz_path"], ext_manifest, exclude_site_ids=(EXCLUDED_GLASSHOUSE_SITE,))
                )

        for grp_key, recs in sorted(cohort_lists.items()):
            cohort_name, cond = grp_key.split("__", 1)
            if cohort_name in gulfw_map and len(gulfw_map[cohort_name]) == len(recs):
                ia, ua = _build_complex_matrices(recs, complex_ids)
                ib, ub = _build_complex_matrices(gulfw_map[cohort_name], complex_ids)
                paired_vs_gulfw[f"{grp_key}__vs__gulfw"] = _cluster_sign_and_bootstrap_stats(
                    ia, ua, ib, ub, n_boot=n_boot, seed=seed, paired_seeds=True
                )

    paired_vs_gulfw_holm: Dict[str, dict] = {}
    if paired_vs_gulfw:
        pkeys = sorted(paired_vs_gulfw.keys())
        p_raws = [float(paired_vs_gulfw[k]["pooled_p_two_sided"]) for k in pkeys]
        p_holms = holm_adjust_pure(p_raws)
        paired_vs_gulfw_holm = {k: {"pooled_p_raw": pr, "pooled_p_holm": ph} for k, pr, ph in zip(pkeys, p_raws, p_holms)}

    report = {
        "status": "ok",
        "n_unlabeled_external_chips": len(ext_manifest),
        "n_unlabeled_external_exgh_chips": len(exgh_indices),
        "n_complexes_ex_glasshouse": len(complex_ids),
        "excluded_site_id": EXCLUDED_GLASSHOUSE_SITE,
        "external_pool_welford_stats": ext_welford_stats,
        "external_exgh_pool_welford_stats": ext_welford_exgh_stats,
        "loco_external_pool_welford_stats": loco_welford_stats,
        "tent_epochs": int(tent_epochs),
        "tent_lr": float(tent_lr),
        "cohorts": cohorts_out,
        "paired_14complex_vs_gulfw": paired_vs_gulfw,
        "paired_14complex_vs_gulfw_holm": paired_vs_gulfw_holm,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote external normalization controls report -> {out_p}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference-only external normalization & TTA controls.")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--output", type=str, default="experiments/logs/external_norm_controls.json")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--tent-epochs", type=int, default=3)
    parser.add_argument("--tent-lr", type=float, default=1e-4)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-verify-lock", action="store_true")
    args = parser.parse_args()

    run_external_norm_controls(
        repo_root=args.repo_root,
        output_json=args.output,
        device_str=args.device,
        batch_size=args.batch_size,
        tent_epochs=args.tent_epochs,
        tent_lr=args.tent_lr,
        n_boot=args.n_boot,
        seed=args.seed,
        verify_lock=not args.skip_verify_lock,
    )


if __name__ == "__main__":
    main()

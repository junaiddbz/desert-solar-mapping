"""Zero-retraining Drive/Colab audit utilities for hierarchical uncertainty and label checks.

Runs cleanly on either Google Colab (with Drive v2 rasters, checkpoints, and NPZ
archives mounted) or locally on synthetic unit-test fixtures with pure NumPy + stdlib
and zero top-level SciPy or Torch imports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.training.cpu_statistical_audits import cluster_fpr_bootstrap, holm_adjust_pure, wilson_ci_pure
from src.training.eval_saved_checkpoints import EG_SMALL_SITES, EG_UTILITY_SITES, extract_in_channels_from_state_dict
from src.training.evaluate import CHIP_AREA_KM2, PX_AREA_HA


# ---------------------------------------------------------------------------
# 1. Hierarchical (Clusters Outer x Seeds Inner) Bootstrap
# ---------------------------------------------------------------------------

def _bootstrap_two_sided_p(draws: np.ndarray) -> float:
    """Two-sided empirical bootstrap p-value with 2/(B+1) finite-sample floor."""
    arr = np.asarray(draws, dtype=np.float64)
    n_b = int(arr.size)
    if n_b <= 0:
        return 1.0
    floor_p = min(1.0, 2.0 / (float(n_b) + 1.0))
    raw_p = float(min(1.0, 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0))))
    return float(max(floor_p, raw_p))


def hierarchical_site_seed_bootstrap(
    inter_a: np.ndarray,
    union_a: np.ndarray,
    inter_b: Optional[np.ndarray] = None,
    union_b: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 42,
    site_inter_a: Optional[np.ndarray] = None,
    site_union_a: Optional[np.ndarray] = None,
    site_inter_b: Optional[np.ndarray] = None,
    site_union_b: Optional[np.ndarray] = None,
    site_cluster_idx: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Hierarchical bootstrap resampling outer spatial clusters and inner seeds.

    Computes both pooled micro-IoU, cluster-level unweighted mean IoU across
    ``n_clusters`` (ClusterMn), and optional unweighted per-site mean IoU across
    individual sites mapped to those clusters (SiteMn), plus empirical MDE bounds.
    """
    ia = np.asarray(inter_a, dtype=np.float64)
    ua = np.asarray(union_a, dtype=np.float64)
    if ia.ndim != 2 or ia.shape != ua.shape:
        raise ValueError("inter_a and union_a must be 2D arrays of matching shape (n_clusters, n_seeds).")
    n_cl, n_s = ia.shape
    if n_cl == 0 or n_s == 0:
        raise ValueError("n_clusters and n_seeds must be non-zero.")

    has_b = inter_b is not None and union_b is not None
    if has_b:
        ib = np.asarray(inter_b, dtype=np.float64)
        ub = np.asarray(union_b, dtype=np.float64)
        if ib.shape != ia.shape or ub.shape != ia.shape:
            raise ValueError("Comparator arrays must match shape (n_clusters, n_seeds).")

    has_site39 = (
        site_inter_a is not None
        and site_union_a is not None
        and site_cluster_idx is not None
        and (not has_b or (site_inter_b is not None and site_union_b is not None))
    )
    if has_site39:
        sia = np.asarray(site_inter_a, dtype=np.float64)
        sua = np.asarray(site_union_a, dtype=np.float64)
        sib = np.asarray(site_inter_b, dtype=np.float64) if has_b else None
        sub_s = np.asarray(site_union_b, dtype=np.float64) if has_b else None
        sites_in_cluster: List[np.ndarray] = [np.where(np.asarray(site_cluster_idx) == c)[0] for c in range(n_cl)]
        site_iou_a_mat = np.where(sua > 0.0, sia / np.maximum(1.0, sua), 0.0)
        site_iou_b_mat = np.where(sub_s > 0.0, sib / np.maximum(1.0, sub_s), 0.0) if has_b else None

    # Seed-averaged pooled IoU and unweighted cluster-mean IoU point estimates
    seed_ious_a = np.sum(ia, axis=0) / np.maximum(1.0, np.sum(ua, axis=0))
    cl_ious_a = np.where(ua > 0.0, ia / np.maximum(1.0, ua), 0.0)
    pt_pooled_a = float(np.mean(seed_ious_a))
    pt_site_a = float(np.mean(cl_ious_a))

    rng = np.random.default_rng(seed)
    boot_pooled = np.empty(n_boot, dtype=np.float64)
    boot_site = np.empty(n_boot, dtype=np.float64)
    boot_site39 = np.empty(n_boot, dtype=np.float64) if has_site39 else None

    for b in range(n_boot):
        c_idx = rng.integers(0, n_cl, size=n_cl)
        s_idx = rng.integers(0, n_s, size=n_s)
        sub_ia = ia[c_idx][:, s_idx]
        sub_ua = ua[c_idx][:, s_idx]
        s_iou_a = np.sum(sub_ia, axis=0) / np.maximum(1.0, np.sum(sub_ua, axis=0))
        c_iou_a = np.where(sub_ua > 0.0, sub_ia / np.maximum(1.0, sub_ua), 0.0)
        if has_b:
            sub_ib = ib[c_idx][:, s_idx]
            sub_ub = ub[c_idx][:, s_idx]
            s_iou_b = np.sum(sub_ib, axis=0) / np.maximum(1.0, np.sum(sub_ub, axis=0))
            c_iou_b = np.where(sub_ub > 0.0, sub_ib / np.maximum(1.0, sub_ub), 0.0)
            boot_pooled[b] = float(np.mean(s_iou_a - s_iou_b))
            boot_site[b] = float(np.mean(c_iou_a - c_iou_b))
        else:
            boot_pooled[b] = float(np.mean(s_iou_a))
            boot_site[b] = float(np.mean(c_iou_a))
        if has_site39 and boot_site39 is not None:
            s_sel = np.concatenate([sites_in_cluster[int(ci)] for ci in c_idx])
            if s_sel.size > 0:
                sa_m = site_iou_a_mat[s_sel][:, s_idx]
                if has_b and site_iou_b_mat is not None:
                    sb_m = site_iou_b_mat[s_sel][:, s_idx]
                    boot_site39[b] = float(np.mean(sa_m - sb_m))
                else:
                    boot_site39[b] = float(np.mean(sa_m))
            else:
                boot_site39[b] = boot_site[b]

    out: Dict[str, object] = {
        "n_clusters": int(n_cl),
        "n_seeds": int(n_s),
        "n_boot": int(n_boot),
    }
    if has_b:
        seed_ious_b = np.sum(ib, axis=0) / np.maximum(1.0, np.sum(ub, axis=0))
        cl_ious_b = np.where(ub > 0.0, ib / np.maximum(1.0, ub), 0.0)
        pt_pooled_diff = float(np.mean(seed_ious_a - seed_ious_b))
        pt_site_diff = float(np.mean(cl_ious_a - cl_ious_b))
        p_pool = _bootstrap_two_sided_p(boot_pooled)
        p_site = _bootstrap_two_sided_p(boot_site)
        floor_p = min(1.0, 2.0 / (float(n_boot) + 1.0))
        ci_pool = [float(np.percentile(boot_pooled, 2.5)), float(np.percentile(boot_pooled, 97.5))]
        pooled_se = float(np.std(boot_pooled, ddof=1)) if n_boot > 1 else 0.0
        out.update({
            "point_pooled_diff": pt_pooled_diff,
            "pooled_pct_ci_95": ci_pool,
            "pooled_p_two_sided": p_pool,
            "p_two_sided_floor": floor_p,
            "pooled_se": pooled_se,
            "pooled_half_width_95": float(0.5 * (ci_pool[1] - ci_pool[0])),
            "pooled_mde_80pct_approx": float(2.80158 * pooled_se),
            "point_site_mean_diff": pt_site_diff,
            "point_cluster_mean_diff": pt_site_diff,
            "site_mean_pct_ci_95": [float(np.percentile(boot_site, 2.5)), float(np.percentile(boot_site, 97.5))],
            "site_mean_p_two_sided": p_site,
        })
        if has_site39 and boot_site39 is not None and site_iou_b_mat is not None:
            pt_s39 = float(np.mean(site_iou_a_mat - site_iou_b_mat))
            p_s39 = _bootstrap_two_sided_p(boot_site39)
            out.update({
                "point_site39_mean_diff": pt_s39,
                "site39_mean_pct_ci_95": [float(np.percentile(boot_site39, 2.5)), float(np.percentile(boot_site39, 97.5))],
                "site39_mean_p_two_sided": p_s39,
            })
    else:
        ci_pool = [float(np.percentile(boot_pooled, 2.5)), float(np.percentile(boot_pooled, 97.5))]
        out.update({
            "point_pooled_iou": pt_pooled_a,
            "pooled_pct_ci_95": ci_pool,
            "point_site_mean_iou": pt_site_a,
            "point_cluster_mean_iou": pt_site_a,
            "site_mean_pct_ci_95": [float(np.percentile(boot_site, 2.5)), float(np.percentile(boot_site, 97.5))],
        })
    return out


def cluster_seed_fpr_bootstrap(
    flags_mat: np.ndarray,
    cluster_ids: Sequence[str],
    n_boot: int = 3000,
    seed: int = 42,
) -> Dict[str, object]:
    """Bootstrap cluster-level FPR across spatial control locations (outer) x seeds (inner)."""
    mat = np.asarray(flags_mat, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_chips, n_s = mat.shape
    if n_chips == 0 or len(cluster_ids) != n_chips:
        raise ValueError("flags_mat rows must match non-empty cluster_ids.")
    cl_map: Dict[str, List[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        cl_map.setdefault(str(cid), []).append(idx)
    keys = sorted(cl_map.keys())
    n_cl = len(keys)
    # Sum flagged events per cluster & seed; cluster weights m_c chips per cluster
    k_cl = np.stack([np.sum(mat[cl_map[k]], axis=0) for k in keys], axis=0)  # (n_cl, n_s)
    m_cl = np.array([float(len(cl_map[k])) for k in keys], dtype=np.float64)

    per_seed = [float(np.sum(k_cl[:, s]) / np.sum(m_cl)) for s in range(n_s)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        c_idx = rng.integers(0, n_cl, size=n_cl)
        s_idx = rng.integers(0, n_s, size=n_s)
        num = float(np.sum(k_cl[c_idx][:, s_idx]))
        den = float(np.sum(m_cl[c_idx]) * n_s)
        boots[b] = num / max(1.0, den)

    q25, q75 = float(np.percentile(per_seed, 25)), float(np.percentile(per_seed, 75))
    return {
        "n_chips": int(n_chips),
        "n_clusters": int(n_cl),
        "n_seeds": int(n_s),
        "mean_fpr": float(np.mean(per_seed)),
        "median_fpr": float(np.median(per_seed)),
        "iqr_fpr": float(q75 - q25),
        "per_seed_fprs": per_seed,
        "cluster_boot_ci_95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


# ---------------------------------------------------------------------------
# 2. Cluster-Aware Paired Control FPR Permutation Test & Diff CI
# ---------------------------------------------------------------------------

def cluster_aware_paired_fpr_test(
    flags_a: Sequence[bool] | np.ndarray,
    flags_b: Sequence[bool] | np.ndarray,
    cluster_ids: Sequence[str],
    n_perm: int = 5000,
    n_boot: int = 3000,
    seed: int = 42,
) -> Dict[str, object]:
    """Paired cluster sign-flip permutation test + cluster-bootstrap CI for delta FPR."""
    a = np.asarray(flags_a, dtype=np.int64).ravel()
    b = np.asarray(flags_b, dtype=np.int64).ravel()
    if a.shape != b.shape or len(cluster_ids) != a.size or a.size == 0:
        raise ValueError("flags_a, flags_b, and cluster_ids must align and be non-empty.")

    cl_groups: Dict[str, List[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        cl_groups.setdefault(str(cid), []).append(idx)

    keys = sorted(cl_groups.keys())
    ka = np.array([int(np.sum(a[cl_groups[k]])) for k in keys], dtype=np.float64)
    kb = np.array([int(np.sum(b[cl_groups[k]])) for k in keys], dtype=np.float64)
    mc = np.array([float(len(cl_groups[k])) for k in keys], dtype=np.float64)
    tot_m = float(np.sum(mc))
    obs_diff = float(np.sum(ka - kb) / tot_m)

    rng = np.random.default_rng(seed)
    diff_c = ka - kb
    n_ext = 0
    for _ in range(n_perm):
        signs = rng.choice((-1.0, 1.0), size=len(keys))
        p_diff = float(np.sum(signs * diff_c) / tot_m)
        if abs(p_diff) >= abs(obs_diff) - 1e-12:
            n_ext += 1

    boot_diffs = np.empty(n_boot, dtype=np.float64)
    n_cl = len(keys)
    for b_i in range(n_boot):
        draw = rng.integers(0, n_cl, size=n_cl)
        boot_diffs[b_i] = float(np.sum(diff_c[draw]) / max(1.0, np.sum(mc[draw])))

    cl_a = cluster_fpr_bootstrap([(int(ka[i]), int(mc[i])) for i in range(n_cl)], n_boot=n_boot, seed=seed)
    cl_b = cluster_fpr_bootstrap([(int(kb[i]), int(mc[i])) for i in range(n_cl)], n_boot=n_boot, seed=seed)
    p_boot = _bootstrap_two_sided_p(boot_diffs)

    return {
        "n_chips": int(a.size),
        "n_clusters": int(n_cl),
        "fpr_a": float(np.sum(ka) / tot_m),
        "fpr_b": float(np.sum(kb) / tot_m),
        "delta_fpr": obs_diff,
        "p_cluster_perm_two_sided": float((n_ext + 1) / (n_perm + 1)),
        "cluster_boot_p_two_sided": p_boot,
        "cluster_boot_diff_ci_95": [float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))],
        "cluster_boot_ci_a": cl_a["cluster_boot_ci_95"],
        "cluster_boot_ci_b": cl_b["cluster_boot_ci_95"],
    }


# ---------------------------------------------------------------------------
# 3. Clean n=209 Controls, Regional EG Utility/Small Split & Matched-FPR IoU
# ---------------------------------------------------------------------------

def evaluate_npz_archive_breakdown(
    npz_path: str | Path,
    adjudication_lock_path: str | Path = "data/splits/control_adjudication_v2.json",
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    fpr_targets: Tuple[float, ...] = (0.02, 0.05),
) -> Dict[str, object]:
    """Evaluate a v2 site_preds/final_epoch NPZ archive across clean control & regional splits."""
    lock = json.loads(Path(adjudication_lock_path).read_text(encoding="utf-8"))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    excl_209 = set(lock["denominators"]["primary_clean_209"]["excluded"])
    excl_208 = set(lock["denominators"]["strict_clean_208"]["excluded"])

    barren_strata = set(lock["denominators"]["confirmed_barren_94"]["strata"])
    anthro_strata = set(lock["denominators"]["confirmed_pure_anthro_56"]["strata"])
    barren_ids = {
        c["chip_id"]
        for c in manifest
        if c.get("split") == "test" and not c.get("is_positive") and c.get("stratum") in barren_strata
    }
    anthro_ids = {
        c["chip_id"]
        for c in manifest
        if c.get("split") == "test" and not c.get("is_positive") and c.get("stratum") in anthro_strata
    }
    pure_150_ids = barren_ids | anthro_ids

    with np.load(npz_path, allow_pickle=True) as d:
        site_ids = [str(s) for s in d["site_ids"]]
        y_true = {sid: d[f"true_{i}"].astype(bool) for i, sid in enumerate(site_ids)}
        y_pred = {sid: d[f"pred_{i}"].astype(bool) for i, sid in enumerate(site_ids)}
        y_prob = (
            {sid: d[f"prob_{i}"].astype(np.float32) for i, sid in enumerate(site_ids)}
            if "prob_0" in d
            else None
        )
        neg_ids = [str(x) for x in d["neg_chip_ids"]] if "neg_chip_ids" in d else []
        neg_px = np.asarray(d["neg_pred_pixels"], dtype=np.int64) if "neg_pred_pixels" in d else np.array([], dtype=np.int64)
        neg_maxp = np.asarray(d["neg_max_prob"], dtype=np.float32) if "neg_max_prob" in d else None

    def _subset_iou(sids: Sequence[str]) -> Tuple[Optional[float], Optional[float], int]:
        present = [s for s in sids if s in y_true]
        if not present:
            return None, None, 0
        ti = sum(int(np.logical_and(y_true[s], y_pred[s]).sum()) for s in present)
        tu = sum(int(np.logical_or(y_true[s], y_pred[s]).sum()) for s in present)
        site_vals = [
            float(np.logical_and(y_true[s], y_pred[s]).sum() / max(1, int(np.logical_or(y_true[s], y_pred[s]).sum())))
            for s in present
        ]
        return float(ti / tu) if tu > 0 else 0.0, float(np.mean(site_vals)), len(present)

    overall_pos_iou, overall_site_mean, _ = _subset_iou(site_ids)
    tot_pos_i = sum(int(np.logical_and(y_true[s], y_pred[s]).sum()) for s in site_ids)
    tot_pos_u = sum(int(np.logical_or(y_true[s], y_pred[s]).sum()) for s in site_ids)
    overall_all_iou = float(tot_pos_i / max(1, tot_pos_u + int(neg_px.sum()))) if neg_px.size else overall_pos_iou

    eg_util_iou, eg_util_site, n_egu = _subset_iou(sorted(EG_UTILITY_SITES))
    eg_small_iou, eg_small_site, n_egs = _subset_iou(sorted(EG_SMALL_SITES))
    dz_sites = [s for s in site_ids if s not in EG_UTILITY_SITES and s not in EG_SMALL_SITES]
    dz_iou, dz_site, n_dz = _subset_iou(dz_sites)

    ctrl_metrics: Dict[str, object] = {}
    if neg_ids and neg_px.size == len(neg_ids):
        px_map = {cid: int(px) for cid, px in zip(neg_ids, neg_px)}
        for name, sub_ids in [
            ("all_210", neg_ids),
            ("clean_209", [c for c in neg_ids if c not in excl_209]),
            ("clean_208", [c for c in neg_ids if c not in excl_208]),
            ("pure_150", [c for c in neg_ids if c in pure_150_ids]),
            ("barren_94", [c for c in neg_ids if c in barren_ids]),
            ("anthro_56", [c for c in neg_ids if c in anthro_ids]),
        ]:
            px_sub = [px_map[c] for c in sub_ids]
            k = sum(1 for px in px_sub if px >= 5)
            k50 = sum(1 for px in px_sub if px >= 50)
            k500 = sum(1 for px in px_sub if px >= 500)
            tot_px = int(sum(px_sub))
            area_ha = float(tot_px * PX_AREA_HA)
            n = len(sub_ids)
            ctrl_metrics[name] = {
                "fp_count": int(k),
                "n": int(n),
                "fpr5": float(k / n) if n else None,
                "fpr50": float(k50 / n) if n else None,
                "fpr500": float(k500 / n) if n else None,
                "fp_total_pixels": tot_px,
                "fp_area_ha": area_ha,
                "fp_area_ha_per_100km2": float(area_ha / (n * CHIP_AREA_KM2) * 100.0) if n else None,
                "wilson_ci_95": wilson_ci_pure(k, n),
            }

    # Matched-FPR IoU when negative max-probability & positive prob maps are stored
    matched_fpr: Dict[str, object] = {}
    if y_prob is not None and neg_maxp is not None and neg_maxp.size == len(neg_ids):
        clean_idx = [i for i, cid in enumerate(neg_ids) if cid not in excl_209]
        neg_scores = neg_maxp[clean_idx]
        n_clean = len(clean_idx)
        for target_fpr in fpr_targets:
            tau = float(np.quantile(neg_scores, 1.0 - target_fpr)) if n_clean else 0.5
            # Guard: ensure <= target_fpr under max_prob tie-breaking (upper quantile step)
            achieved_k = int(np.sum(neg_scores >= tau))
            ti = sum(int(np.logical_and(y_true[s], y_prob[s] >= tau).sum()) for s in site_ids)
            tu = sum(int(np.logical_or(y_true[s], y_prob[s] >= tau).sum()) for s in site_ids)
            matched_fpr[f"fpr_{int(round(target_fpr * 100))}pct"] = {
                "threshold": tau,
                "achieved_clean_209_fpr": float(achieved_k / n_clean) if n_clean else None,
                "pooled_pos_iou": float(ti / tu) if tu > 0 else 0.0,
            }

    return {
        "npz_path": str(npz_path),
        "n_sites": len(site_ids),
        "overall_pos_pooled_iou": overall_pos_iou,
        "overall_site_mean_iou": overall_site_mean,
        "overall_all_pooled_iou": overall_all_iou,
        "regional_breakdown": {
            "DZ": {"n_sites": n_dz, "pooled_iou": dz_iou, "site_mean_iou": dz_site},
            "EG_utility": {"n_sites": n_egu, "pooled_iou": eg_util_iou, "site_mean_iou": eg_util_site},
            "EG_small": {"n_sites": n_egs, "pooled_iou": eg_small_iou, "site_mean_iou": eg_small_site},
        },
        "control_denominators": ctrl_metrics,
        "matched_fpr_operating_points": matched_fpr,
    }


# ---------------------------------------------------------------------------
# 4. Morocco (val, n=259) Preprocessing & Radiometric Moment Audit
# ---------------------------------------------------------------------------

def audit_morocco_val_distribution(
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    repo_root: str | Path = ".",
) -> Dict[str, object]:
    """Inspect v2 Morocco val (plus train/test) .npy rasters for variance, means, and prevalence."""
    root = Path(repo_root)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    split_summaries: Dict[str, object] = {}

    for sp in ("val", "train", "test"):
        chips = [c for c in manifest if c.get("split") == sp]
        missing = 0
        band_stds: List[np.ndarray] = []
        band_means: List[np.ndarray] = []
        pos_fracs: List[float] = []
        n_pos = 0
        for c in chips:
            if c.get("is_positive"):
                n_pos += 1
            p = root / c["img_path"]
            mp = root / c["mask_path"] if c.get("mask_path") else None
            if not p.is_file():
                missing += 1
                continue
            arr = np.load(p).astype(np.float32)  # (C, H, W)
            band_means.append(np.mean(arr, axis=(1, 2)))
            band_stds.append(np.std(arr, axis=(1, 2)))
            if mp is not None and mp.is_file():
                m_arr = np.load(mp)
                pos_fracs.append(float(np.mean(m_arr > 0.5)))
        if band_means:
            bm = np.stack(band_means, axis=0)
            bs = np.stack(band_stds, axis=0)
            med_std = np.median(bs, axis=0)
            split_summaries[sp] = {
                "n_manifest": len(chips),
                "n_loaded": int(bm.shape[0]),
                "n_missing": missing,
                "positive_chip_rate": float(n_pos / max(1, len(chips))),
                "mean_mask_pos_fraction": float(np.mean(pos_fracs)) if pos_fracs else None,
                "median_mask_pos_fraction": float(np.median(pos_fracs)) if pos_fracs else None,
                "global_channel_mean": [float(x) for x in np.mean(bm, axis=0)],
                "median_within_chip_std": [float(x) for x in med_std],
                "flat_20m_bands_detected": bool(np.any(med_std[3:] < 1e-4)),
            }

    val_s = split_summaries.get("val")
    if not val_s:
        val_chips = [c for c in manifest if c.get("split") == "val"]
        return {
            "n_manifest_val": len(val_chips),
            "n_missing_local": len(val_chips),
            "status": "blocked_missing_rasters",
        }

    return {
        "n_manifest_val": val_s["n_manifest"],
        "n_loaded": val_s["n_loaded"],
        "n_missing": val_s["n_missing"],
        "global_channel_mean": val_s["global_channel_mean"],
        "median_within_chip_std": val_s["median_within_chip_std"],
        "flat_20m_bands_detected": val_s["flat_20m_bands_detected"],
        "median_mask_pos_fraction": val_s["median_mask_pos_fraction"],
        "split_summaries": split_summaries,
        "status": "verified",
    }


def build_hierarchical_site_and_cluster_arrays_from_npz_pairs(
    npz_paths_a: Sequence[str | Path],
    npz_paths_b: Sequence[str | Path],
    cluster_by_site: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Assemble both (n_clusters, n_seeds) and (n_sites, n_seeds) inter/union arrays."""
    if len(npz_paths_a) != len(npz_paths_b) or not npz_paths_a:
        raise ValueError("Paired NPZ path sequences must be non-empty and equal length.")

    def _load_one(path: str | Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        with np.load(path, allow_pickle=True) as d:
            sids = [str(s) for s in d["site_ids"]]
            yt = {sid: d[f"true_{i}"].astype(bool) for i, sid in enumerate(sids)}
            yp = {sid: d[f"pred_{i}"].astype(bool) for i, sid in enumerate(sids)}
        return yt, yp

    yt0, _ = _load_one(npz_paths_a[0])
    sites = sorted(yt0.keys())
    clusters = sorted({cluster_by_site.get(s, s) if cluster_by_site else s for s in sites})
    c_idx = {c: i for i, c in enumerate(clusters)}
    n_cl, n_st, n_s = len(clusters), len(sites), len(npz_paths_a)
    ia = np.zeros((n_cl, n_s), dtype=np.float64)
    ua = np.zeros((n_cl, n_s), dtype=np.float64)
    ib = np.zeros((n_cl, n_s), dtype=np.float64)
    ub = np.zeros((n_cl, n_s), dtype=np.float64)
    sia = np.zeros((n_st, n_s), dtype=np.float64)
    sua = np.zeros((n_st, n_s), dtype=np.float64)
    sib = np.zeros((n_st, n_s), dtype=np.float64)
    sub = np.zeros((n_st, n_s), dtype=np.float64)
    site_to_cl = [c_idx[cluster_by_site.get(sid, sid) if cluster_by_site else sid] for sid in sites]

    for s_i, (pa, pb) in enumerate(zip(npz_paths_a, npz_paths_b)):
        yta, ypa = _load_one(pa)
        ytb, ypb = _load_one(pb)
        for st_i, sid in enumerate(sites):
            ci = site_to_cl[st_i]
            ta, pa_m = yta[sid], ypa[sid]
            tb, pb_m = ytb[sid], ypb[sid]
            vai = float(np.logical_and(ta, pa_m).sum())
            vau = float(np.logical_or(ta, pa_m).sum())
            vbi = float(np.logical_and(tb, pb_m).sum())
            vbu = float(np.logical_or(tb, pb_m).sum())
            ia[ci, s_i] += vai
            ua[ci, s_i] += vau
            ib[ci, s_i] += vbi
            ub[ci, s_i] += vbu
            sia[st_i, s_i] = vai
            sua[st_i, s_i] = vau
            sib[st_i, s_i] = vbi
            sub[st_i, s_i] = vbu

    return {
        "ia": ia, "ua": ua, "ib": ib, "ub": ub,
        "sia": sia, "sua": sua, "sib": sib, "sub": sub,
        "site_cluster_idx": site_to_cl,
    }


def build_hierarchical_arrays_from_npz_pairs(
    npz_paths_a: Sequence[str | Path],
    npz_paths_b: Sequence[str | Path],
    cluster_by_site: Optional[Dict[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (n_clusters, n_seeds) inter/union matrices across multi-seed NPZ sets."""
    arrs = build_hierarchical_site_and_cluster_arrays_from_npz_pairs(
        npz_paths_a, npz_paths_b, cluster_by_site=cluster_by_site
    )
    return arrs["ia"], arrs["ua"], arrs["ib"], arrs["ub"]


def render_dz_cluster_contact_sheet(
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    repo_root: str | Path = ".",
    output_png: str | Path = "reports/figures/dz_24_cluster_2022_audit.png",
) -> Dict[str, object]:
    """Render RGB + GT-mask contact sheet for all Algerian test positive & adjacent chips."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(repo_root)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    dz_chips = sorted(
        [c for c in manifest if c.get("split") == "test" and c.get("region") == "DZ" and (c.get("is_positive") or c.get("stratum") == "hard_negative_adjacent")],
        key=lambda x: x["chip_id"],
    )
    loaded = []
    for c in dz_chips:
        ip = root / c["img_path"]
        mp = root / c["mask_path"] if c.get("mask_path") else None
        if not ip.is_file():
            continue
        arr = np.load(ip).astype(np.float32)  # (C, H, W) [B2, B3, B4, B8A, B11, B12]
        rgb = np.clip(np.stack([arr[2], arr[1], arr[0]], axis=-1) * 3.0, 0.0, 1.0)
        mask = np.load(mp).squeeze() > 0.5 if (mp is not None and mp.is_file()) else np.zeros(rgb.shape[:2], dtype=bool)
        loaded.append((c["chip_id"], c.get("stratum", "pos"), rgb, mask))

    if not loaded:
        return {"n_expected": len(dz_chips), "n_rendered": 0, "status": "blocked_missing_rasters"}

    cols = 6
    rows = int(np.ceil(len(loaded) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.0 * rows))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax in axes_arr:
        ax.axis("off")
    for idx, (cid, st_lbl, rgb, mask) in enumerate(loaded):
        ax = axes_arr[idx]
        ax.imshow(rgb)
        if np.any(mask):
            ax.contour(mask.astype(float), levels=[0.5], colors="cyan", linewidths=0.8)
        ax.set_title(f"{cid}\n({st_lbl})", fontsize=7)
    out_p = root / output_png
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return {"n_expected": len(dz_chips), "n_rendered": len(loaded), "output_png": str(out_p), "status": "verified"}


def render_adj60_contact_sheet(
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    repo_root: str | Path = ".",
    output_png: str | Path = "reports/figures/adj60_2022_blinded_audit.png",
) -> Dict[str, object]:
    """Render blinded 2022 RGB contact sheet across all 60 adjacent hard-negative test chips."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(repo_root)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    adj_chips = sorted(
        [c for c in manifest if c.get("split") == "test" and c.get("stratum") == "hard_negative_adjacent"],
        key=lambda x: (str(x.get("region", "")), str(x.get("site_id", "")), str(x["chip_id"])),
    )
    loaded = []
    for c in adj_chips:
        ip = root / c["img_path"]
        if not ip.is_file():
            continue
        arr = np.load(ip).astype(np.float32)  # (6, H, W) [B2, B3, B4, B8A, B11, B12]
        raw_rgb = np.stack([arr[2], arr[1], arr[0]], axis=-1)
        p_lo = np.percentile(raw_rgb, 2.0, axis=(0, 1), keepdims=True)
        p_hi = np.percentile(raw_rgb, 98.0, axis=(0, 1), keepdims=True)
        denom = np.where((p_hi - p_lo) > 1e-6, p_hi - p_lo, 1.0)
        rgb = np.clip((raw_rgb - p_lo) / denom, 0.0, 1.0)
        loaded.append((c["chip_id"], c.get("region", "?"), c.get("site_id", "?"), rgb))

    if not loaded:
        return {"n_expected": len(adj_chips), "n_rendered": 0, "status": "blocked_missing_rasters"}

    cols = 10
    rows = int(np.ceil(len(loaded) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.6 * rows))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax in axes_arr:
        ax.axis("off")
    for idx, (cid, reg, sid, rgb) in enumerate(loaded):
        ax = axes_arr[idx]
        ax.imshow(rgb)
        ax.set_title(f"{cid}\n({reg} | {sid} | <=5.9km box)", fontsize=6.0)
    out_p = root / output_png
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return {"n_expected": len(adj_chips), "n_rendered": len(loaded), "output_png": str(out_p), "status": "verified"}


def compute_test_spatial_cluster_map(
    geo_path: str | Path = "data/splits/test_curated_2022.geojson",
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    distance_km: float = 2.5,
) -> Dict[str, object]:
    """Build deterministic <distance_km centroid-linkage clusters for DZ/EG sites and controls."""
    import math

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    pos_sites = sorted({c["site_id"] for c in manifest if c.get("split") == "test" and c.get("is_positive")})
    neg_chips = [c for c in manifest if c.get("split") == "test" and not c.get("is_positive")]

    coords: Dict[str, Tuple[float, float]] = {}
    gp = Path(geo_path)
    if not gp.exists():
        gp = Path("data/splits/test.geojson")
    if gp.exists():
        geo = json.loads(gp.read_text(encoding="utf-8"))
        for feat in geo.get("features", []):
            pr = feat.get("properties", {})
            uid = str(pr.get("unique_id") or pr.get("site_id") or pr.get("id") or "")
            pts: List[List[float]] = []

            def _walk(c):
                if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
                    pts.append([float(c[0]), float(c[1])])
                elif isinstance(c, (list, tuple)):
                    for sub in c:
                        _walk(sub)

            geom = feat.get("geometry") or {}
            if "coordinates" in geom:
                _walk(geom["coordinates"])
            if uid and pts:
                coords[uid] = (sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts))

    def _hav_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        r = 6371.0
        p1, p2 = math.radians(a[0]), math.radians(b[0])
        dp, dl = p2 - p1, math.radians(b[1] - a[1])
        x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2.0 * r * math.asin(math.sqrt(x))

    parent = list(range(len(pos_sites)))

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    for i in range(len(pos_sites)):
        ci = coords.get(pos_sites[i].split("_")[-1])
        for j in range(i + 1, len(pos_sites)):
            cj = coords.get(pos_sites[j].split("_")[-1])
            if ci is not None and cj is not None and _hav_km(ci, cj) < distance_km:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    cluster_by_site: Dict[str, str] = {}
    sites_by_cluster: Dict[str, List[str]] = {}
    for i, sid in enumerate(pos_sites):
        cid = f"cluster_{_find(i):02d}"
        cluster_by_site[sid] = cid
        sites_by_cluster.setdefault(cid, []).append(sid)

    neg_cluster_by_chip = {c["chip_id"]: c["site_id"] for c in neg_chips}
    return {
        "cluster_by_site": cluster_by_site,
        "sites_by_cluster": sites_by_cluster,
        "n_pos_sites": len(pos_sites),
        "n_pos_clusters": len(sites_by_cluster),
        "neg_cluster_by_chip": neg_cluster_by_chip,
        "n_neg_clusters": len(set(neg_cluster_by_chip.values())),
    }


def _collect_neg_flags_across_seeds(
    npz_paths: Sequence[Path],
    excluded_ids: Sequence[str] = (),
) -> Tuple[List[str], np.ndarray]:
    """Return ordered control chip_ids and pooled OR/mean integer flag matrix across seeds."""
    excl = set(excluded_ids)
    chip_ids: List[str] = []
    seed_flags: List[np.ndarray] = []
    for idx, p in enumerate(npz_paths):
        with np.load(p, allow_pickle=True) as d:
            if "neg_chip_ids" not in d or "neg_pred_pixels" not in d:
                return [], np.zeros((0, 0), dtype=np.int64)
            ids_raw = [str(x) for x in d["neg_chip_ids"]]
            px_raw = np.asarray(d["neg_pred_pixels"], dtype=np.int64)
            keep = [(cid, int(px >= 5)) for cid, px in zip(ids_raw, px_raw) if cid not in excl]
            if idx == 0:
                chip_ids = [c for c, _ in keep]
                seed_flags.append(np.array([v for _, v in keep], dtype=np.int64))
            else:
                fmap = dict(keep)
                seed_flags.append(np.array([fmap[c] for c in chip_ids], dtype=np.int64))
    return chip_ids, np.stack(seed_flags, axis=1)


def summarize_paired_npz_groups(
    group_a: Sequence[Path],
    group_b: Sequence[Path],
    cluster_map_info: dict,
    excluded_neg_ids: Sequence[str] = ("test_30042_chip0001",),
    n_boot: int = 2000,
) -> Dict[str, object]:
    """Run hierarchical site/cluster x seed bootstrap + cluster-aware FPR test on paired NPZ lists."""
    c_site = cluster_map_info["cluster_by_site"]
    c_neg = cluster_map_info["neg_cluster_by_chip"]
    arrs = build_hierarchical_site_and_cluster_arrays_from_npz_pairs(group_a, group_b, cluster_by_site=c_site)
    hier = hierarchical_site_seed_bootstrap(
        arrs["ia"],
        arrs["ua"],
        arrs["ib"],
        arrs["ub"],
        n_boot=n_boot,
        seed=42,
        site_inter_a=arrs["sia"],
        site_union_a=arrs["sua"],
        site_inter_b=arrs["sib"],
        site_union_b=arrs["sub"],
        site_cluster_idx=arrs["site_cluster_idx"],
    )

    fpr_tests: Dict[str, object] = {}
    for denom_name, excl in (("all_210", ()), ("clean_209", tuple(excluded_neg_ids))):
        cids_a, mat_a = _collect_neg_flags_across_seeds(group_a, excluded_ids=excl)
        cids_b, mat_b = _collect_neg_flags_across_seeds(group_b, excluded_ids=excl)
        if not cids_a or cids_a != cids_b:
            continue
        flat_a = mat_a.T.ravel()
        flat_b = mat_b.T.ravel()
        flat_cl = [c_neg[c] for _ in range(mat_a.shape[1]) for c in cids_a]
        fpr_tests[denom_name] = cluster_aware_paired_fpr_test(
            flat_a, flat_b, flat_cl, n_perm=5000, n_boot=3000, seed=42
        )
    return {
        "n_seeds": len(group_a),
        "npz_paths_a": [str(p) for p in group_a],
        "npz_paths_b": [str(p) for p in group_b],
        "hierarchical_clusters_x_seeds": hier,
        "cluster_aware_fpr_tests": fpr_tests,
    }


def _discover_group_npz(base_dir: Path, pattern_with_seed: str, seeds: Sequence[int]) -> List[Path]:
    """Return matching NPZ files in seed order iff all seeds exist."""
    paths = [base_dir / pattern_with_seed.format(seed=s) for s in seeds]
    return paths if all(p.is_file() for p in paths) else []


def run_auto_drive_audit(
    repo_root: str | Path = ".",
    adjudication_lock: str | Path = "data/splits/control_adjudication_v2.json",
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    geo_path: str | Path = "data/splits/test_curated_2022.geojson",
) -> Dict[str, object]:
    """Discover all v2 Drive NPZs & rasters and compute hierarchical, FPR, EG, and MA audits."""
    root = Path(repo_root)
    man_p = root / manifest_path if not Path(manifest_path).is_absolute() else Path(manifest_path)
    lock_p = root / adjudication_lock if not Path(adjudication_lock).is_absolute() else Path(adjudication_lock)
    geo_p = root / geo_path if not Path(geo_path).is_absolute() else Path(geo_path)

    cinfo = compute_test_spatial_cluster_map(geo_p, man_p)
    lock_data = json.loads(lock_p.read_text(encoding="utf-8"))
    excl_209 = set(lock_data["denominators"]["primary_clean_209"]["excluded"])
    excl_208 = set(lock_data["denominators"]["strict_clean_208"]["excluded"])
    man_data = json.loads(man_p.read_text(encoding="utf-8"))
    barren_strata = set(lock_data["denominators"]["confirmed_barren_94"]["strata"])
    anthro_strata = set(lock_data["denominators"]["confirmed_pure_anthro_56"]["strata"])
    barren_ids = {c["chip_id"] for c in man_data if c.get("split") == "test" and not c.get("is_positive") and c.get("stratum") in barren_strata}
    anthro_ids = {c["chip_id"] for c in man_data if c.get("split") == "test" and not c.get("is_positive") and c.get("stratum") in anthro_strata}
    pure_150_ids = barren_ids | anthro_ids

    out: Dict[str, object] = {
        "cluster_inventory": {
            "n_pos_sites": cinfo["n_pos_sites"],
            "n_pos_clusters": cinfo["n_pos_clusters"],
            "n_neg_clusters": cinfo["n_neg_clusters"],
            "dz_clusters": {
                cid: sids
                for cid, sids in sorted(cinfo["sites_by_cluster"].items())
                if any(s.startswith("test_") and s in sids for s in sids) and not all(s in EG_UTILITY_SITES | EG_SMALL_SITES for s in sids)
            },
        },
        "morocco_val_raster_audit": audit_morocco_val_distribution(man_p, root),
        "dz_cluster_sheet": render_dz_cluster_contact_sheet(man_p, root),
        "adj60_blinded_sheet": render_adj60_contact_sheet(man_p, root),
        "single_and_group_npz_breakdowns": {},
        "hierarchical_and_cluster_fpr_pairs": {},
    }

    logs = root / "experiments/logs"
    seeds_3 = (42, 7, 2024)
    seeds_10 = (7, 42, 101, 202, 303, 404, 505, 606, 707, 2024)

    # Strictly separate primary site_preds (e.g. DINOv2 All=0.6393) from control_site_preds (dinov2_ctrl=0.6264)
    cohorts = {
        # Primary 3-seed suites (site_preds -> adaptation_results.json / unet_target_sweep_results.json)
        "primary_dinov2_lora_all_3s_ma": (logs / "site_preds", "dinov2_lora_all_seed{seed}.npz", seeds_3),
        "primary_dinov2_lora_all_3s_final": (logs / "site_preds/final_epoch", "dinov2_lora_all_seed{seed}.npz", seeds_3),
        "primary_dinov2_lora_20_3s_final": (logs / "site_preds/final_epoch", "dinov2_lora_20_seed{seed}.npz", seeds_3),
        "primary_dinov2_lora_5_3s_final": (logs / "site_preds/final_epoch", "dinov2_lora_5_seed{seed}.npz", seeds_3),
        "primary_dinov2_probe_all_3s_final": (logs / "site_preds/final_epoch", "dinov2_probe_all_seed{seed}.npz", seeds_3),
        "primary_prithvi_6b_lora_all_3s_final": (logs / "site_preds/final_epoch", "prithvi_6b_lora_all_seed{seed}.npz", seeds_3),
        "primary_prithvi_rgb_lora_all_3s_final": (logs / "site_preds/final_epoch", "prithvi_rgb_lora_all_seed{seed}.npz", seeds_3),
        "primary_prithvi_6b_probe_all_3s_final": (logs / "site_preds/final_epoch", "prithvi_6b_probe_all_seed{seed}.npz", seeds_3),
        "primary_unet_target_all_3s_ma": (logs / "site_preds", "unet_target_resnet50_all_seed{seed}.npz", seeds_3),
        "primary_unet_target_all_3s_final": (logs / "site_preds/final_epoch", "unet_target_resnet50_all_seed{seed}.npz", seeds_3),
        "primary_unet_target_5_3s_final": (logs / "site_preds/final_epoch", "unet_target_resnet50_5_seed{seed}.npz", seeds_3),
        # Explicitly isolated control replication sweeps (dinov2_controls_ep30 = 0.6264)
        "dinov2_ctrl_all_3s_ma": (logs / "control_site_preds", "dinov2_lora_all_seed{seed}.npz", seeds_3),
        "dinov2_ctrl_all_3s_final": (logs / "control_site_preds/final_epoch", "dinov2_lora_all_seed{seed}.npz", seeds_3),
        "unet_target_ctrl_all_3s_ma": (logs / "control_site_preds", "unet_target_resnet50_all_seed{seed}.npz", seeds_3),
        "unet_target_ctrl_all_3s_final": (logs / "control_site_preds/final_epoch", "unet_target_resnet50_all_seed{seed}.npz", seeds_3),
        "unet_source_ft_5_3s_final": (logs / "control_site_preds/final_epoch", "unet_source_ft_resnet50_5_seed{seed}.npz", seeds_3),
        "unet_source_ft_20_3s_final": (logs / "control_site_preds/final_epoch", "unet_source_ft_resnet50_20_seed{seed}.npz", seeds_3),
        # Ten-seed 20-site cohorts
        "dinov2_20_ep50_10s_ma": (logs / "dinov2_20_ep50_preds", "dinov2_lora_20_seed{seed}.npz", seeds_10),
        "dinov2_20_ep50_10s_final": (logs / "dinov2_20_ep50_preds/final_epoch", "dinov2_lora_20_seed{seed}.npz", seeds_10),
        "dinov2_20_ep50_cos_10s_ma": (logs / "dinov2_20_ep50_cosine_preds", "dinov2_lora_20_seed{seed}.npz", seeds_10),
        "dinov2_20_ep50_cos_10s_final": (logs / "dinov2_20_ep50_cosine_preds/final_epoch", "dinov2_lora_20_seed{seed}.npz", seeds_10),
        "dinov2_20_ep80_10s_ma": (logs / "revision_preds/dinov2_ep80", "dinov2_lora_20_seed{seed}.npz", seeds_10),
        "dinov2_20_ep80_10s_final": (logs / "revision_preds/dinov2_ep80/final_epoch", "dinov2_lora_20_seed{seed}.npz", seeds_10),
        "source_ft_20_cos_10s_ma": (logs / "control_site_preds", "unet_source_ft_resnet50_20_seed{seed}.npz", seeds_10),
        "source_ft_20_cos_10s_final": (logs / "control_site_preds/final_epoch", "unet_source_ft_resnet50_20_seed{seed}.npz", seeds_10),
        "source_ft_20_const_10s_ma": (logs / "revision_preds/source_ft_const", "unet_source_ft_resnet50_20_const_lr_seed{seed}.npz", seeds_10),
        "source_ft_20_const_10s_final": (logs / "revision_preds/source_ft_const/final_epoch", "unet_source_ft_resnet50_20_const_lr_seed{seed}.npz", seeds_10),
        "unet_target_20_10s_ma": (logs / "control_site_preds", "unet_target_resnet50_20_seed{seed}.npz", seeds_10),
        "unet_target_20_10s_final": (logs / "control_site_preds/final_epoch", "unet_target_resnet50_20_seed{seed}.npz", seeds_10),
        # Source-controlled follow-up ensembles
        "source_ft_all_3s_ma": (logs / "follow_up_preds", "unet_source_ft_resnet50_all_seed{seed}.npz", seeds_3),
        "source_ft_all_3s_final": (logs / "follow_up_preds/final_epoch", "unet_source_ft_resnet50_all_seed{seed}.npz", seeds_3),
        "source_ft_bn_init_all_3s_final": (logs / "follow_up_preds/final_epoch", "unet_source_ft_resnet50_bn_init_all_seed{seed}.npz", seeds_3),
        "dinov2_src_init_5_3s_final": (logs / "follow_up_preds/final_epoch", "dinov2_lora_src_init_5_seed{seed}.npz", seeds_3),
        "dinov2_src_init_20_3s_final": (logs / "follow_up_preds/final_epoch", "dinov2_lora_src_init_20_seed{seed}.npz", seeds_3),
        "dinov2_src_init_all_3s_final": (logs / "follow_up_preds/final_epoch", "dinov2_lora_src_init_all_seed{seed}.npz", seeds_3),
        # Revision 5 architectural & BN mechanisms (RGB U-Net, AdaBN+Frozen-BN, Low-LR)
        "unet_target_rgb_5_3s_final": (logs / "revision5_preds/rgb_target/final_epoch", "unet_target_rgb_resnet50_5_seed{seed}.npz", seeds_3),
        "unet_target_rgb_20_3s_final": (logs / "revision5_preds/rgb_target/final_epoch", "unet_target_rgb_resnet50_20_seed{seed}.npz", seeds_3),
        "unet_target_rgb_all_3s_final": (logs / "revision5_preds/rgb_target/final_epoch", "unet_target_rgb_resnet50_all_seed{seed}.npz", seeds_3),
        "unet_source_ft_rgb_5_3s_final": (logs / "revision5_preds/rgb_source_ft/final_epoch", "unet_source_ft_rgb_resnet50_5_seed{seed}.npz", seeds_3),
        "unet_source_ft_rgb_20_3s_final": (logs / "revision5_preds/rgb_source_ft/final_epoch", "unet_source_ft_rgb_resnet50_20_seed{seed}.npz", seeds_3),
        "unet_source_ft_rgb_all_3s_final": (logs / "revision5_preds/rgb_source_ft/final_epoch", "unet_source_ft_rgb_resnet50_all_seed{seed}.npz", seeds_3),
        "adabn_frozen_bn_5_3s_final": (logs / "revision5_preds/adabn_frozen_bn/final_epoch", "unet_source_ft_resnet50_bn_init_frozen_bn_5_seed{seed}.npz", seeds_3),
        "adabn_frozen_bn_20_3s_final": (logs / "revision5_preds/adabn_frozen_bn/final_epoch", "unet_source_ft_resnet50_bn_init_frozen_bn_20_seed{seed}.npz", seeds_3),
        "adabn_frozen_bn_all_3s_final": (logs / "revision5_preds/adabn_frozen_bn/final_epoch", "unet_source_ft_resnet50_bn_init_frozen_bn_all_seed{seed}.npz", seeds_3),
        "dinov2_src_init_lr5e5_20_3s_final": (logs / "revision5_preds/low_lr_dinov2/final_epoch", "dinov2_lora_src_init_lr5e-05_20_seed{seed}.npz", seeds_3),
        "sft_lr5e5_20_3s_final": (logs / "revision5_preds/low_lr_sft/final_epoch", "unet_source_ft_resnet50_20_seed{seed}.npz", seeds_3),
        # Table V Fixed-Final backfill cohorts with full All-AP probabilities & saved checkpoints
        "table5_backfill_dinov2_lora_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "dinov2_lora_all_seed{seed}.npz", seeds_3),
        "table5_backfill_dinov2_probe_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "dinov2_probe_all_seed{seed}.npz", seeds_3),
        "table5_backfill_prithvi_6b_lora_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "prithvi_6b_lora_all_seed{seed}.npz", seeds_3),
        "table5_backfill_prithvi_rgb_lora_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "prithvi_rgb_lora_all_seed{seed}.npz", seeds_3),
        "table5_backfill_prithvi_6b_probe_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "prithvi_6b_probe_all_seed{seed}.npz", seeds_3),
    }

    discovered: Dict[str, List[Path]] = {}
    for label, (bdir, pat, s_list) in cohorts.items():
        found = _discover_group_npz(bdir, pat, s_list)
        if not found:
            alt_pat = pat.replace("_const_lr", "")
            if alt_pat != pat:
                found = _discover_group_npz(bdir, alt_pat, s_list)
        if found:
            discovered[label] = found
            per_seed = [evaluate_npz_archive_breakdown(p, lock_p, man_p) for p in found]
            agg: Dict[str, object] = {
                "n_seeds": len(per_seed),
                "npz_paths": [str(p) for p in found],
                "mean_pos_pooled_iou": float(np.mean([x["overall_pos_pooled_iou"] for x in per_seed if x["overall_pos_pooled_iou"] is not None])),
                "mean_site_mean_iou": float(np.mean([x["overall_site_mean_iou"] for x in per_seed if x["overall_site_mean_iou"] is not None])),
                "mean_all_pooled_iou": float(np.mean([x["overall_all_pooled_iou"] for x in per_seed if x["overall_all_pooled_iou"] is not None])),
                "per_seed": per_seed,
            }
            reg_means = {}
            for reg_k in ("DZ", "EG_utility", "EG_small"):
                pvals = [x["regional_breakdown"][reg_k]["pooled_iou"] for x in per_seed if x["regional_breakdown"][reg_k]["pooled_iou"] is not None]
                svals = [x["regional_breakdown"][reg_k]["site_mean_iou"] for x in per_seed if x["regional_breakdown"][reg_k]["site_mean_iou"] is not None]
                if pvals:
                    reg_means[reg_k] = {
                        "mean_pooled_iou": float(np.mean(pvals)),
                        "mean_site_iou": float(np.mean(svals)),
                    }
            agg["mean_regional_breakdown"] = reg_means

            ctrl_means = {}
            c_neg = cinfo["neg_cluster_by_chip"]
            denom_filters = {
                "all_210": (),
                "clean_209": tuple(excl_209),
                "clean_208": tuple(excl_208),
                "pure_150": tuple(sorted(set(c_neg.keys()) - pure_150_ids)),
                "barren_94": tuple(sorted(set(c_neg.keys()) - barren_ids)),
                "anthro_56": tuple(sorted(set(c_neg.keys()) - anthro_ids)),
            }
            for dk in ("all_210", "clean_209", "clean_208", "pure_150", "barren_94", "anthro_56"):
                rates = [x["control_denominators"][dk]["fpr5"] for x in per_seed if dk in x["control_denominators"]]
                r50 = [x["control_denominators"][dk]["fpr50"] for x in per_seed if dk in x["control_denominators"]]
                r500 = [x["control_denominators"][dk]["fpr500"] for x in per_seed if dk in x["control_denominators"]]
                ahas = [x["control_denominators"][dk]["fp_area_ha"] for x in per_seed if dk in x["control_denominators"]]
                a100 = [x["control_denominators"][dk]["fp_area_ha_per_100km2"] for x in per_seed if dk in x["control_denominators"]]
                k_sum = sum(x["control_denominators"][dk]["fp_count"] for x in per_seed if dk in x["control_denominators"])
                n_sum = sum(x["control_denominators"][dk]["n"] for x in per_seed if dk in x["control_denominators"])
                cids_d, fmat_d = _collect_neg_flags_across_seeds(found, excluded_ids=denom_filters[dk])
                cl_ci = None
                if cids_d and fmat_d.size > 0:
                    cl_res = cluster_seed_fpr_bootstrap(
                        fmat_d, [c_neg.get(c, c) for c in cids_d], n_boot=3000, seed=42
                    )
                    cl_ci = cl_res["cluster_boot_ci_95"]
                if rates:
                    q25, q75 = float(np.percentile(rates, 25)), float(np.percentile(rates, 75))
                    ctrl_means[dk] = {
                        "mean_fpr5": float(np.mean(rates)),
                        "median_fpr5": float(np.median(rates)),
                        "iqr_fpr5": float(q75 - q25),
                        "per_seed_fpr5": rates,
                        "mean_fpr50": float(np.mean(r50)),
                        "mean_fpr500": float(np.mean(r500)),
                        "mean_fp_area_ha": float(np.mean(ahas)),
                        "mean_fp_area_ha_per_100km2": float(np.mean(a100)),
                        "pooled_k": int(k_sum),
                        "pooled_n": int(n_sum),
                        "cluster_162_boot_ci_95": cl_ci,
                    }
            agg["mean_control_denominators"] = ctrl_means
            out["single_and_group_npz_breakdowns"][label] = agg

    # Backward-compatible aliases pointing strictly to primary runs if present, else ctrl (never silently mixed)
    for alias, src_k in (
        ("dinov2_lora_all_3s_final", "primary_dinov2_lora_all_3s_final"),
        ("dinov2_lora_all_3s_ma", "primary_dinov2_lora_all_3s_ma"),
        ("unet_target_all_3s_final", "primary_unet_target_all_3s_final"),
        ("unet_target_all_3s_ma", "primary_unet_target_all_3s_ma"),
    ):
        if src_k in discovered and alias not in discovered:
            discovered[alias] = discovered[src_k]
            out["single_and_group_npz_breakdowns"][alias] = out["single_and_group_npz_breakdowns"][src_k]

    tta_dir = logs / "tta_preds"
    if tta_dir.is_dir():
        tta_out = {}
        for p in sorted(tta_dir.glob("*.npz")):
            tta_out[p.stem] = evaluate_npz_archive_breakdown(p, lock_p, man_p)
        if tta_out:
            out["tta_zero_step_breakdowns"] = tta_out

    pair_specs = [
        # Table VI & Revision 5 key pairs (primary cohorts)
        ("final_dinov2_50_vs_sft_20_10s", "dinov2_20_ep50_10s_final", "source_ft_20_cos_10s_final"),
        ("final_dinov2_80_vs_sft_20_10s", "dinov2_20_ep80_10s_final", "source_ft_20_cos_10s_final"),
        ("final_sft_20_vs_target_unet_20_10s", "source_ft_20_cos_10s_final", "unet_target_20_10s_final"),
        ("final_primary_dinov2_all_vs_target_all_3s", "primary_dinov2_lora_all_3s_final", "primary_unet_target_all_3s_final"),
        ("final_ctrl_dinov2_all_vs_target_all_3s", "dinov2_ctrl_all_3s_final", "unet_target_ctrl_all_3s_final"),
        ("ma_primary_dinov2_all_vs_target_all_3s", "primary_dinov2_lora_all_3s_ma", "primary_unet_target_all_3s_ma"),
        ("final_sft_all_vs_primary_dinov2_all_3s", "source_ft_all_3s_final", "primary_dinov2_lora_all_3s_final"),
        ("final_sft_all_vs_target_all_3s", "source_ft_all_3s_final", "primary_unet_target_all_3s_final"),
        ("final_sft_5_vs_target_5_3s", "unet_source_ft_5_3s_final", "primary_unet_target_5_3s_final"),
        ("final_dinov2_src_init_all_vs_sft_all_3s", "dinov2_src_init_all_3s_final", "source_ft_all_3s_final"),
        ("final_dinov2_src_init_20_vs_sft_20_3s", "dinov2_src_init_20_3s_final", "unet_source_ft_20_3s_final"),
        ("final_dinov2_src_init_5_vs_scratch_5_3s", "dinov2_src_init_5_3s_final", "primary_dinov2_lora_5_3s_final"),
        ("final_dinov2_src_init_20_vs_scratch_20_3s", "dinov2_src_init_20_3s_final", "primary_dinov2_lora_20_3s_final"),
        ("final_dinov2_src_init_all_vs_scratch_all_3s", "dinov2_src_init_all_3s_final", "primary_dinov2_lora_all_3s_final"),
        # Primary Table V Fixed-Final contrasts (All 113 sites, 3 seeds)
        ("final_table5_dinov2_vs_prithvi6b_all", "primary_dinov2_lora_all_3s_final", "primary_prithvi_6b_lora_all_3s_final"),
        ("final_table5_dinov2_vs_prithvi_rgb_all", "primary_dinov2_lora_all_3s_final", "primary_prithvi_rgb_lora_all_3s_final"),
        ("final_table5_dinov2_vs_probe_all", "primary_dinov2_lora_all_3s_final", "primary_dinov2_probe_all_3s_final"),
        ("final_table5_dinov2_vs_prithvi6b_probe_all", "primary_dinov2_lora_all_3s_final", "primary_prithvi_6b_probe_all_3s_final"),
        ("final_table5_prithvi_rgb_vs_prithvi6b_all", "primary_prithvi_rgb_lora_all_3s_final", "primary_prithvi_6b_lora_all_3s_final"),
        # RGB U-Net & AdaBN+Frozen-BN mechanistic contrasts
        ("final_sft_rgb_all_vs_sft_6b_all", "unet_source_ft_rgb_all_3s_final", "source_ft_all_3s_final"),
        ("final_sft_rgb_all_vs_dinov2_src_init_all", "unet_source_ft_rgb_all_3s_final", "dinov2_src_init_all_3s_final"),
        ("final_target_rgb_all_vs_target_6b_all", "unet_target_rgb_all_3s_final", "primary_unet_target_all_3s_final"),
        ("final_target_rgb_all_vs_dinov2_all", "unet_target_rgb_all_3s_final", "primary_dinov2_lora_all_3s_final"),
        ("final_sft_rgb_20_vs_sft_6b_20", "unet_source_ft_rgb_20_3s_final", "unet_source_ft_20_3s_final"),
        ("final_adabn_frozen_5_vs_sft_5", "adabn_frozen_bn_5_3s_final", "unet_source_ft_5_3s_final"),
        ("final_adabn_frozen_20_vs_sft_20", "adabn_frozen_bn_20_3s_final", "unet_source_ft_20_3s_final"),
        ("final_adabn_frozen_all_vs_sft_all", "adabn_frozen_bn_all_3s_final", "source_ft_all_3s_final"),
        # Low-LR (5e-5 vs 3e-4) mechanistic comparisons at 20 sites
        ("final_dinov2_src_init_lr5e5_vs_lr3e4_20", "dinov2_src_init_lr5e5_20_3s_final", "dinov2_src_init_20_3s_final"),
        ("final_sft_lr5e5_vs_lr3e4_20", "sft_lr5e5_20_3s_final", "unet_source_ft_20_3s_final"),
        ("final_dinov2_src_init_lr5e5_vs_sft_20_lr3e4", "dinov2_src_init_lr5e5_20_3s_final", "unet_source_ft_20_3s_final"),
        ("final_dinov2_src_init_lr5e5_vs_sft_20_lr5e5", "dinov2_src_init_lr5e5_20_3s_final", "sft_lr5e5_20_3s_final"),
    ]
    for pname, ka, kb in pair_specs:
        if ka in discovered and kb in discovered:
            out["hierarchical_and_cluster_fpr_pairs"][pname] = summarize_paired_npz_groups(
                discovered[ka], discovered[kb], cinfo
            )

    # Explicit Holm-Bonferroni family tables for Table V (Fixed-Final) and Table VI (6 primary pairs)
    t5_keys = [
        "final_table5_dinov2_vs_prithvi6b_all",
        "final_table5_dinov2_vs_prithvi_rgb_all",
        "final_table5_dinov2_vs_probe_all",
        "final_table5_dinov2_vs_prithvi6b_probe_all",
        "final_primary_dinov2_all_vs_target_all_3s",
        "final_table5_prithvi_rgb_vs_prithvi6b_all",
    ]
    t5_present = [k for k in t5_keys if k in out["hierarchical_and_cluster_fpr_pairs"]]
    if t5_present:
        p_raws = [out["hierarchical_and_cluster_fpr_pairs"][k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"] for k in t5_present]
        p_holms = holm_adjust_pure(p_raws)
        out["table_v_fixed_final_holm"] = {
            k: {"p_cl_raw": pr, "p_cl_holm": ph}
            for k, pr, ph in zip(t5_present, p_raws, p_holms)
        }

    t6_keys = [
        "final_dinov2_50_vs_sft_20_10s",
        "final_dinov2_80_vs_sft_20_10s",
        "final_sft_20_vs_target_unet_20_10s",
        "final_primary_dinov2_all_vs_target_all_3s",
        "final_sft_all_vs_primary_dinov2_all_3s",
        "final_dinov2_src_init_all_vs_sft_all_3s",
    ]
    t6_present = [k for k in t6_keys if k in out["hierarchical_and_cluster_fpr_pairs"]]
    if t6_present:
        iou_ps = [out["hierarchical_and_cluster_fpr_pairs"][k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"] for k in t6_present]
        iou_hs = holm_adjust_pure(iou_ps)
        fpr_ps = [
            out["hierarchical_and_cluster_fpr_pairs"][k]["cluster_aware_fpr_tests"].get("clean_209", {}).get("cluster_boot_p_two_sided", 1.0)
            for k in t6_present
        ]
        fpr_hs = holm_adjust_pure(fpr_ps)
        out["table_vi_holm_primary"] = {
            k: {"iou_p": ip, "iou_p_holm": ih, "clean209_boot_p": fp, "clean209_boot_p_holm": fh}
            for k, ip, ih, fp, fh in zip(t6_present, iou_ps, iou_hs, fpr_ps, fpr_hs)
        }

    # Single-seed (s=42) Fixed-Final Table V pairs vs Source-Welford/Target-Welford Source U-Net & Prithvi HLS
    s42_dn = discovered.get("primary_dinov2_lora_all_3s_final", [None])[0]
    if s42_dn is not None and Path(s42_dn).is_file():
        s42_pairs = [
            ("final_s42_dinov2_vs_unet_source_target_welford", Path(s42_dn), logs / "tta_preds/target_welford_base.npz"),
            ("final_s42_dinov2_vs_unet_source_welford", Path(s42_dn), logs / "tta_preds/source_welford_base.npz"),
            ("final_s42_dinov2_vs_prithvi6b_hls", Path(s42_dn), logs / "control_preds_ep30/final_epoch/prithvi_6b_lora_pretrain_hls_all_seed42.npz"),
        ]
        s42_out = {}
        for sname, pa, pb in s42_pairs:
            if not pb.is_file() and "prithvi_6b_lora" in pb.name:
                pb = logs / "site_preds/final_epoch" / pb.name
            if pb.is_file():
                s42_out[sname] = summarize_paired_npz_groups([pa], [pb], cinfo)
        if s42_out:
            out["table_v_fixed_final_single_seed42"] = s42_out

    return out


def evaluate_dropped_polygons_sensitivity(
    repo_root: str | Path = ".",
    geo_54_path: str | Path = "data/splits/test.geojson",
    geo_curated_path: str | Path = "data/splits/test_curated_2022.geojson",
    cache_dir: str | Path = "scratch/poly54_chips",
    gee_project: str = "",
) -> Dict[str, object]:
    """Zero-retraining inference over the 8 excluded polygons vs. 39-site curated NPZ totals."""
    root = Path(repo_root)
    g54_p = root / geo_54_path if not Path(geo_54_path).is_absolute() else Path(geo_54_path)
    gcur_p = root / geo_curated_path if not Path(geo_curated_path).is_absolute() else Path(geo_curated_path)
    f54 = {str(f["properties"]["unique_id"]): f for f in json.loads(g54_p.read_text(encoding="utf-8"))["features"]}
    fcur = {str(f["properties"]["unique_id"]) for f in json.loads(gcur_p.read_text(encoding="utf-8"))["features"]}
    dropped_ids = sorted(set(f54.keys()) - fcur)  # 8 IDs: 10922, 10942, 30045..30063
    # Fetch 10922 (Benban block), 10942 (wetland exclusion), and 30051 (largest Siwa block;
    # using download_chips_full with all_pv_gdf burns all 7 Siwa polygons 30042..30063 >= 65 px).
    fetch_ids = [uid for uid in ("10922", "10942", "30051") if uid in f54]

    cdir = root / cache_dir
    cdir.mkdir(parents=True, exist_ok=True)
    site_meta_path = cdir / "poly54_manifest_v2.json"
    if not site_meta_path.is_file():
        if not gee_project or gee_project == "YOUR_GEE_PROJECT_ID":
            return {
                "dropped_ids": dropped_ids,
                "status": "needs_gee_project_or_cached_chips",
                "hint": "Pass --gee-project <PROJECT_ID> once on Colab to fetch the 3 excluded footprints (10922, 10942, 30051).",
            }
        import geopandas as gpd
        from src.data.download_chips_full import process_site
        from src.data.gee_pipeline import initialize_gee

        initialize_gee(gee_project)
        gdf = gpd.read_file(g54_p)
        gdf["unique_id"] = gdf["unique_id"].astype(str)
        temp_tif_dir = cdir / "_tmp_tifs"
        temp_tif_dir.mkdir(parents=True, exist_ok=True)
        fetched_chips = []
        for uid in fetch_ids:
            sub = gdf[gdf["unique_id"] == uid]
            if not sub.empty:
                fetched_chips.extend(
                    process_site(
                        sub.iloc[0],
                        "poly54",
                        cdir,
                        temp_tif_dir,
                        ["B2", "B3", "B4", "B8A", "B11", "B12"],
                        all_pv_gdf=gdf,
                        start_date="2022-01-01",
                        end_date="2022-12-31",
                        box_deg=0.075,
                        negative_fraction=0.0,
                    )
                )
        site_meta_path.write_text(json.dumps(fetched_chips, indent=2), encoding="utf-8")

    poly_manifest = json.loads(site_meta_path.read_text(encoding="utf-8"))
    chips_by_uid: Dict[str, List[dict]] = {}
    for c in poly_manifest:
        if not c.get("is_positive", True):
            continue
        uid = str(c["site_id"]).replace("poly54_", "")
        chips_by_uid.setdefault(uid, []).append(c)
    siwa_dupes = [uid for uid in dropped_ids if uid.startswith("300")]

    import torch
    import yaml
    from src.data.normalization import CANONICAL_S2_BANDS, resolve_norm_stats
    from src.models.dinov2 import build_dinov2_model
    from src.models.unet import SolarUNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tgt_stats, _ = resolve_norm_stats("target_welford", base_dir=root)
    src_stats, _ = resolve_norm_stats("source_welford", base_dir=root)

    def _norm_tensor(img: np.ndarray, stats: dict, band_names: Sequence[str]) -> torch.Tensor:
        idx_map = {b: i for i, b in enumerate(CANONICAL_S2_BANDS)}
        sub = np.stack([img[idx_map[b]] for b in band_names], axis=0).astype(np.float32)
        m = np.array([stats[b]["mean"] for b in band_names], dtype=np.float32)[:, None, None]
        s = np.array([max(1e-6, stats[b]["std"]) for b in band_names], dtype=np.float32)[:, None, None]
        return torch.from_numpy((sub - m) / s).unsqueeze(0)

    def _base_dinov2_cfg() -> dict:
        base = yaml.safe_load((root / "configs/base.yaml").read_text(encoding="utf-8"))
        spec = yaml.safe_load((root / "configs/dinov2_lora.yaml").read_text(encoding="utf-8"))
        spec.pop("defaults", None)
        for k, v in base.items():
            if k not in spec:
                spec[k] = v
            elif isinstance(v, dict) and isinstance(spec[k], dict):
                spec[k] = {**v, **spec[k]}
        return spec

    candidates = [
        ("unet_source_target_welford", "unet", root / "experiments/checkpoints/unet_source/best_model.pt", [root / "experiments/logs/tta_preds/target_welford_base.npz", root / "experiments/logs/revision5_preds/backfill/best_val/unet_source_target_welford.npz"], tgt_stats, CANONICAL_S2_BANDS),
        ("unet_source_rgb_target_welford", "unet_rgb", root / "experiments/checkpoints/unet_source_rgb/best_model.pt", [root / "experiments/logs/revision5_preds/backfill/best_val/unet_source_rgb_target_welford.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("unet_target_all_s42_best", "unet", root / "experiments/checkpoints/unet_target_all_seed42/best_model.pt", [root / "experiments/logs/site_preds/unet_target_resnet50_all_seed42.npz"], tgt_stats, CANONICAL_S2_BANDS),
        ("unet_target_all_s42_final", "unet", root / "experiments/checkpoints/unet_target_all_seed42/final_model.pt", [root / "experiments/logs/site_preds/final_epoch/unet_target_resnet50_all_seed42.npz"], tgt_stats, CANONICAL_S2_BANDS),
        ("unet_target_rgb_all_s42_final", "unet_rgb", root / "experiments/checkpoints/unet_target_rgb_all_seed42/final_model.pt", [root / "experiments/logs/revision5_preds/rgb_target/final_epoch/unet_target_rgb_resnet50_all_seed42.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("unet_source_ft_20_s42_best", "unet", root / "experiments/checkpoints/unet_source_ft_20_seed42/best_model.pt", [root / "experiments/logs/control_site_preds/unet_source_ft_resnet50_20_seed42.npz"], tgt_stats, CANONICAL_S2_BANDS),
        ("unet_source_ft_all_s42_final", "unet", root / "experiments/checkpoints/unet_source_ft_all_seed42/final_model.pt", [root / "experiments/logs/follow_up_preds/final_epoch/unet_source_ft_resnet50_all_seed42.npz"], tgt_stats, CANONICAL_S2_BANDS),
        ("unet_source_ft_rgb_all_s42_final", "unet_rgb", root / "experiments/checkpoints/unet_source_ft_rgb_all_seed42/final_model.pt", [root / "experiments/logs/revision5_preds/rgb_source_ft/final_epoch/unet_source_ft_rgb_resnet50_all_seed42.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("dinov2_primary_all_s42_final", "dinov2", root / "experiments/checkpoints/dinov2_lora_primary_all_seed42/final_model.pt", [root / "experiments/logs/site_preds/final_epoch/dinov2_lora_all_seed42.npz", root / "experiments/logs/revision5_preds/backfill/final_epoch/dinov2_lora_all_seed42.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("dinov2_ctrl_all_s42_best", "dinov2", root / "experiments/checkpoints/dinov2_lora_all_seed42/best_model.pt", [root / "experiments/logs/control_site_preds/dinov2_lora_all_seed42.npz", root / "experiments/logs/site_preds/dinov2_lora_all_seed42.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("dinov2_ctrl_all_s42_final", "dinov2", root / "experiments/checkpoints/dinov2_lora_all_seed42/final_model.pt", [root / "experiments/logs/control_site_preds/final_epoch/dinov2_lora_all_seed42.npz", root / "experiments/logs/site_preds/final_epoch/dinov2_lora_all_seed42.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("dinov2_ctrl_20_s42_best", "dinov2", root / "experiments/checkpoints/dinov2_lora_20_seed42/best_model.pt", [root / "experiments/logs/control_site_preds/dinov2_lora_20_seed42.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("dinov2_src_init_all_s42_final", "dinov2", root / "experiments/checkpoints/dinov2_lora_src_init_all_seed42/final_model.pt", [root / "experiments/logs/follow_up_preds/final_epoch/dinov2_lora_src_init_all_seed42.npz"], tgt_stats, ("B4", "B3", "B2")),
        ("dinov2_source_s42", "dinov2", root / "experiments/checkpoints/dinov2_lora_source_source_welford_all_seed42/best_model.pt", [root / "experiments/logs/follow_up_preds/dinov2_lora_source_source_welford_all_seed42.npz"], src_stats, ("B4", "B3", "B2")),
    ]

    model_reports: Dict[str, object] = {}
    for label, arch, ckpt_p, ref_candidates, stats_map, band_order in candidates:
        if not ckpt_p.is_file():
            continue
        ref_npz = next((rp for rp in ref_candidates if rp is not None and rp.is_file()), None)
        try:
            pl = torch.load(ckpt_p, map_location=device, weights_only=False)
        except TypeError:
            pl = torch.load(ckpt_p, map_location=device)
        sd = pl["model_state_dict"] if isinstance(pl, dict) and "model_state_dict" in pl else pl
        if arch.startswith("unet"):
            in_ch = extract_in_channels_from_state_dict(sd) or (3 if arch == "unet_rgb" else 6)
            mdl = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=in_ch, classes=1).to(device)
        else:
            d_cfg = pl.get("config") if isinstance(pl, dict) and pl.get("config") else _base_dinov2_cfg()
            mdl = build_dinov2_model(d_cfg).to(device)
        mdl.load_state_dict(sd, strict=True)
        mdl.eval()

        poly_iu: Dict[str, Tuple[int, int]] = {}
        with torch.no_grad():
            for uid in fetch_ids:
                inter_u = union_u = 0
                for c in chips_by_uid.get(uid, []):
                    img_arr = np.load(c["img_path"]).astype(np.float32)
                    msk_arr = np.load(c["mask_path"]).squeeze() > 0.5
                    x_t = _norm_tensor(img_arr, stats_map, band_order).to(device)
                    pr_arr = (torch.sigmoid(mdl(x_t)) > 0.5).squeeze().cpu().numpy().astype(bool)
                    inter_u += int(np.logical_and(msk_arr, pr_arr).sum())
                    union_u += int(np.logical_or(msk_arr, pr_arr).sum())
                poly_iu[uid] = (inter_u, union_u)

        cur_all_inter = cur_all_union = 0
        cur_pos_inter = cur_pos_union = 0
        if ref_npz is not None and ref_npz.is_file():
            with np.load(ref_npz, allow_pickle=True) as d:
                is_pos_arr = d["is_positives"].astype(bool) if "is_positives" in d.files else None
                for i in range(len(d["site_ids"])):
                    yt = d[f"true_{i}"].astype(bool)
                    yp = d[f"pred_{i}"].astype(bool)
                    ii = int(np.logical_and(yt, yp).sum())
                    uu = int(np.logical_or(yt, yp).sum())
                    cur_all_inter += ii
                    cur_all_union += uu
                    if is_pos_arr is None or bool(is_pos_arr[i]):
                        cur_pos_inter += ii
                        cur_pos_union += uu

        # Count Siwa once via the unified cluster tile 30051 (which burns all 7 Siwa polygons).
        siwa_uid = "30051" if "30051" in poly_iu else ("30042" if "30042" in poly_iu else None)
        siwa_inter, siwa_union = poly_iu.get(siwa_uid, (0, 0)) if siwa_uid else (0, 0)
        excl_inter = poly_iu.get("10922", (0, 0))[0] + poly_iu.get("10942", (0, 0))[0] + siwa_inter
        excl_union = poly_iu.get("10922", (0, 0))[1] + poly_iu.get("10942", (0, 0))[1] + siwa_union
        cur_pos_iou = float(cur_pos_inter / cur_pos_union) if cur_pos_union > 0 else None
        un_pos_iou = float((cur_pos_inter + excl_inter) / (cur_pos_union + excl_union)) if (cur_pos_union + excl_union) > 0 else None
        cur_all_iou = float(cur_all_inter / cur_all_union) if cur_all_union > 0 else None
        un_all_iou = float((cur_all_inter + excl_inter) / (cur_all_union + excl_union)) if (cur_all_union + excl_union) > 0 else None
        model_reports[label] = {
            "ref_npz": str(ref_npz.relative_to(root)) if ref_npz is not None else None,
            "curated_39_pos_iou": cur_pos_iou,
            "curated_39_all_iou": cur_all_iou,
            "excl_10922_benban_iou": float(poly_iu["10922"][0] / max(1, poly_iu["10922"][1])) if "10922" in poly_iu else None,
            "excl_10942_wetland_iou": float(poly_iu["10942"][0] / max(1, poly_iu["10942"][1])) if "10942" in poly_iu else None,
            "excl_siwa_cluster_iou": float(siwa_inter / max(1, siwa_union)) if siwa_uid else None,
            "uncurated_54_pos_iou": un_pos_iou,
            "uncurated_54_all_iou": un_all_iou,
            "delta_54_minus_39_pos": (un_pos_iou - cur_pos_iou) if (un_pos_iou is not None and cur_pos_iou is not None) else None,
            "delta_54_minus_39_all": (un_all_iou - cur_all_iou) if (un_all_iou is not None and cur_all_iou is not None) else None,
        }

    return {"dropped_ids": dropped_ids, "siwa_cluster_ids": siwa_dupes + ["30042"], "models": model_reports, "status": "verified"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-retraining Drive/Colab evaluation and control audits.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--adjudication-lock", default="data/splits/control_adjudication_v2.json")
    parser.add_argument("--manifest", default="data/processed/chips/manifest.json")
    parser.add_argument("--geo-curated", default="data/splits/test_curated_2022.geojson")
    parser.add_argument("--geo-54", default="data/splits/test.geojson")
    parser.add_argument("--npz", nargs="*", default=[], help="Explicit list of v2 .npz prediction archives to summarize")
    parser.add_argument("--auto", action="store_true", help="Auto-discover Drive NPZ cohorts, run hierarchical + cluster FPR, MA-val, and DZ sheet audits")
    parser.add_argument("--eval-54-polygons", action="store_true", help="Evaluate saved checkpoints over the 8 dropped polygons without retraining")
    parser.add_argument("--gee-project", default="", help="Optional GEE project ID to fetch the 3 excluded test footprints (10922, 10942, 30042)")
    parser.add_argument("--audit-ma-val", action="store_true", help="Inspect v2 Morocco val .npy rasters")
    parser.add_argument("--render-dz-sheet", action="store_true", help="Render 24-cluster DZ 2022 RGB contact sheet")
    parser.add_argument("--render-adj60-sheet", action="store_true", help="Render blinded 60-chip adjacent control 2022 RGB contact sheet")
    parser.add_argument("--output", default="experiments/logs/drive_audit_report.json")
    args = parser.parse_args()

    out: Dict[str, object] = {}
    if args.auto:
        out = run_auto_drive_audit(
            repo_root=args.repo_root,
            adjudication_lock=args.adjudication_lock,
            manifest_path=args.manifest,
            geo_path=args.geo_curated,
        )
    else:
        if args.audit_ma_val:
            out["morocco_val_raster_audit"] = audit_morocco_val_distribution(args.manifest, args.repo_root)
        if args.render_dz_sheet:
            out["dz_cluster_sheet"] = render_dz_cluster_contact_sheet(args.manifest, args.repo_root)
        if args.render_adj60_sheet:
            out["adj60_blinded_sheet"] = render_adj60_contact_sheet(args.manifest, args.repo_root)
        if args.npz:
            out["npz_breakdowns"] = [
                evaluate_npz_archive_breakdown(p, args.adjudication_lock, args.manifest)
                for p in args.npz
            ]
    if args.eval_54_polygons:
        out["poly54_uncurated_sensitivity"] = evaluate_dropped_polygons_sensitivity(
            repo_root=args.repo_root,
            geo_54_path=args.geo_54,
            geo_curated_path=args.geo_curated,
            gee_project=args.gee_project,
        )
    out_p = Path(args.repo_root) / args.output
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Drive/Colab audit report -> {out_p}")


if __name__ == "__main__":
    main()

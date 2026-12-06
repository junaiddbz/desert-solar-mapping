"""Zero-GPU read-only CPU audit script for checkpointed, pooled, and external audits.

Reads existing Drive/local ``.npz`` prediction archives (written by
``save_site_predictions_npz``; no model loading, no GPU, no retraining) to compute:
  1. Checkpointed FP32 ``DINOv2-LoRA`` (``0.6142``, true N=3 seeds) and 6-run/3-seed
     replicate pool (original 3s + FP32 3s, mean ~0.6268) 33-cluster x N-seed
     hierarchical contrasts, Holm families, k/33 cluster sign counts, and
     n_cross/B bootstrap zero-crossing counts for Tables III, V, VIII, & XI.
  2. Paired 33-cluster bootstrap CIs for the lead zero-step / AdaBN / TENT
     results and default-LR vs. zero-step contrasts (Table IV & text).
  3. Bootstrap-free k/33 cluster sign counts and n_cross/2000 zero-crossing
     counts across all rows of Tables V, VII, and VIII.
  4. External desert ex-``tzsam_57011`` (14 open-rack PV complexes, 30 positive
     chips including ``tzsam_52820``, 35 desert controls) exact pooled Pos-IoU,
     All-IoU, leave-one-complex-out (LOCO) threshold Pos-IoU, Pos-AP with
     14-complex x N-seed 95% CIs, Israel-only (ISR) Pos-AP, consistent Ex-GH
     M6 / Ex-OMN M5 macros, Top-5 ROC/PR-AUC, and paired complex contrasts.
  5. Wetland ``test_10942`` hard-negative control FPR audit (all_210 -> all_211,
     clean_209 -> clean_210) + exact 12-checkpoint / 7-checkpoint Spearman rho,
     plus 162-cluster 95% FPR CI for 10-seed 30-epoch 20-site ``DINOv2-LoRA``.

Outputs a compact JSON report at ``experiments/logs/checkpointed_and_external_audits.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.colab_drive_audits import (
    _collect_neg_flags_across_seeds,
    _discover_group_npz,
    build_hierarchical_site_and_cluster_arrays_from_npz_pairs,
    cluster_aware_paired_fpr_test,
    cluster_seed_fpr_bootstrap,
    compute_test_spatial_cluster_map,
    evaluate_npz_archive_breakdown,
    hierarchical_site_seed_bootstrap,
    summarize_paired_npz_groups,
)
from src.training.cpu_statistical_audits import holm_adjust_pure
from src.training.evaluate import CHIP_AREA_KM2, PX_AREA_HA, compute_pixel_ap


EXCLUDED_GLASSHOUSE_SITE = "external_test_tzsam_57011"
LOCO_THRESH_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))  # 0.05..0.95
AP_HIST_BINS = 1000


def _binary_roc_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Pure-NumPy exact step ROC-AUC and AP over chip-level binary labels."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None, None
    order = np.argsort(-ys, kind="mergesort")
    yt_ord = yt[order].astype(np.float64)
    tp = np.cumsum(yt_ord)
    fp = np.cumsum(1.0 - yt_ord)
    tpr = np.concatenate(([0.0], tp / float(n_pos)))
    fpr = np.concatenate(([0.0], fp / float(n_neg)))
    roc_auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    prec = tp / np.maximum(1.0, tp + fp)
    pr_auc = float(np.sum(prec * yt_ord) / float(n_pos))
    return roc_auc, pr_auc


def _hist_pixel_ap(pos_hist: np.ndarray, neg_hist: np.ndarray) -> float:
    """Fast exact-on-grid AP from high-to-low probability histograms (bins in [0, 1])."""
    p_rev = pos_hist[::-1].astype(np.float64)
    n_rev = neg_hist[::-1].astype(np.float64)
    tot_pos = float(np.sum(p_rev))
    if tot_pos <= 0.0:
        return 0.0
    tp = np.cumsum(p_rev)
    fp = np.cumsum(n_rev)
    prec = tp / np.maximum(1.0, tp + fp)
    return float(np.sum(prec * p_rev) / tot_pos)


def _spearman_rank_corr(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Pure-NumPy Spearman rank correlation with average tie-ranks."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or xa.size != ya.size:
        return None

    def _avg_ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(v, dtype=np.float64)
        i = 0
        n = v.size
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg
            i = j + 1
        return ranks

    rx = _avg_ranks(xa)
    ry = _avg_ranks(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def _cluster_sign_and_bootstrap_stats(
    ia: np.ndarray,
    ua: np.ndarray,
    ib: np.ndarray,
    ub: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    paired_seeds: bool = True,
) -> Dict[str, object]:
    """Hierarchical cluster x seed bootstrap supporting equal or unequal seed counts,
    plus bootstrap-free k/C cluster sign counts and exact n_cross/B zero-crossing counts."""
    ia = np.asarray(ia, dtype=np.float64)
    ua = np.asarray(ua, dtype=np.float64)
    ib = np.asarray(ib, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    n_cl, na = ia.shape
    n_cl_b, nb = ib.shape
    if n_cl != n_cl_b:
        raise ValueError(f"Cluster count mismatch: {n_cl} vs {n_cl_b}")

    # Point pooled & cluster-mean differences
    iou_a_seeds = np.sum(ia, axis=0) / np.maximum(1.0, np.sum(ua, axis=0))
    iou_b_seeds = np.sum(ib, axis=0) / np.maximum(1.0, np.sum(ub, axis=0))
    point_pooled_diff = float(np.mean(iou_a_seeds) - np.mean(iou_b_seeds))

    cl_iou_a = np.mean(ia / np.maximum(1.0, ua), axis=1)
    cl_iou_b = np.mean(ib / np.maximum(1.0, ub), axis=1)
    cl_diff = cl_iou_a - cl_iou_b
    point_cluster_mean_diff = float(np.mean(cl_diff))

    clusters_pos = int(np.sum(cl_diff > 1e-12))
    clusters_neg = int(np.sum(cl_diff < -1e-12))
    clusters_tie = int(n_cl - clusters_pos - clusters_neg)
    cluster_median_diff = float(np.median(cl_diff))

    # Wilcoxon signed-rank test across clusters (non-zero differences)
    nz_diff = cl_diff[np.abs(cl_diff) > 1e-12]
    cluster_wilcoxon_p: Optional[float] = None
    if nz_diff.size >= 1:
        try:
            from scipy.stats import wilcoxon as _scipy_wilcoxon
            _, p_w = _scipy_wilcoxon(nz_diff, zero_method="wilcox", alternative="two-sided")
            cluster_wilcoxon_p = float(p_w)
        except Exception:
            # Pure-numpy normal-approximation fallback if scipy unavailable
            abs_d = np.abs(nz_diff)
            order = np.argsort(abs_d, kind="mergesort")
            ranks = np.empty_like(abs_d)
            i_r = 0
            while i_r < abs_d.size:
                j_r = i_r
                while j_r + 1 < abs_d.size and abs_d[order[j_r + 1]] == abs_d[order[i_r]]:
                    j_r += 1
                ranks[order[i_r : j_r + 1]] = 0.5 * (i_r + j_r) + 1.0
                i_r = j_r + 1
            w_plus = float(np.sum(ranks[nz_diff > 0]))
            n_nz = float(nz_diff.size)
            mu_w = n_nz * (n_nz + 1.0) / 4.0
            sd_w = float(np.sqrt(n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0))
            if sd_w > 0:
                import math as _math
                z_w = abs(w_plus - mu_w) / sd_w
                cluster_wilcoxon_p = float(max(0.0, min(1.0, _math.erfc(z_w / _math.sqrt(2.0)))))
            else:
                cluster_wilcoxon_p = 1.0
    else:
        cluster_wilcoxon_p = 1.0

    rng = np.random.default_rng(seed)
    boot_pooled = np.empty(n_boot, dtype=np.float64)
    boot_cl_mean = np.empty(n_boot, dtype=np.float64)
    use_paired = bool(paired_seeds and na == nb)

    for b in range(n_boot):
        c_idx = rng.integers(0, n_cl, size=n_cl)
        if use_paired:
            s_idx_a = rng.integers(0, na, size=na) if na > 1 else np.zeros(1, dtype=np.int64)
            s_idx_b = s_idx_a
        else:
            s_idx_a = rng.integers(0, na, size=na) if na > 1 else np.zeros(1, dtype=np.int64)
            s_idx_b = rng.integers(0, nb, size=nb) if nb > 1 else np.zeros(1, dtype=np.int64)
        ia_b = ia[c_idx][:, s_idx_a]
        ua_b = ua[c_idx][:, s_idx_a]
        ib_b = ib[c_idx][:, s_idx_b]
        ub_b = ub[c_idx][:, s_idx_b]

        pa = np.mean(np.sum(ia_b, axis=0) / np.maximum(1.0, np.sum(ua_b, axis=0)))
        pb = np.mean(np.sum(ib_b, axis=0) / np.maximum(1.0, np.sum(ub_b, axis=0)))
        boot_pooled[b] = pa - pb

        cma = np.mean(ia_b / np.maximum(1.0, ua_b))
        cmb = np.mean(ib_b / np.maximum(1.0, ub_b))
        boot_cl_mean[b] = cma - cmb

    n_le_zero = int(np.sum(boot_pooled <= 0.0))
    n_ge_zero = int(np.sum(boot_pooled >= 0.0))
    n_cross = int(min(n_le_zero, n_ge_zero))
    p_floor = float(2.0 / (n_boot + 1.0))
    p_pooled = float(min(1.0, max(p_floor, 2.0 * (n_cross + 1.0) / (n_boot + 1.0))))

    n_cross_cm = int(min(np.sum(boot_cl_mean <= 0.0), np.sum(boot_cl_mean >= 0.0)))
    p_cm = float(min(1.0, max(p_floor, 2.0 * (n_cross_cm + 1.0) / (n_boot + 1.0))))

    lo, hi = np.percentile(boot_pooled, [2.5, 97.5])
    lo_cm, hi_cm = np.percentile(boot_cl_mean, [2.5, 97.5])
    se = float(np.std(boot_pooled, ddof=1))

    return {
        "n_clusters": int(n_cl),
        "n_seeds_a": int(na),
        "n_seeds_b": int(nb),
        "n_boot": int(n_boot),
        "paired_seeds": use_paired,
        "point_pooled_diff": point_pooled_diff,
        "pooled_pct_ci_95": [float(lo), float(hi)],
        "pooled_p_two_sided": p_pooled,
        "p_two_sided_floor": p_floor,
        "pooled_se": se,
        "pooled_mde_80pct_approx": float(2.80 * se),
        "point_cluster_mean_diff": point_cluster_mean_diff,
        "cluster_mean_pct_ci_95": [float(lo_cm), float(hi_cm)],
        "cluster_mean_p_two_sided": p_cm,
        "cluster_median_diff": cluster_median_diff,
        "cluster_wilcoxon_p": cluster_wilcoxon_p,
        "clusters_pos": clusters_pos,
        "clusters_neg": clusters_neg,
        "clusters_tie": clusters_tie,
        "boot_n_le_zero": n_le_zero,
        "boot_n_ge_zero": n_ge_zero,
        "boot_n_cross": n_cross,
    }


def _build_cluster_ap_histograms_from_npz(
    npz_paths: Sequence[Path],
    cluster_by_site: Dict[str, str],
    n_bins: int = 256,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Build (n_clusters, n_seeds, n_bins) positive/negative probability histograms for Pos-AP bootstrap."""
    edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    per_seed_pos: List[Dict[str, np.ndarray]] = []
    per_seed_neg: List[Dict[str, np.ndarray]] = []
    all_clusters: set = set()
    for p in npz_paths:
        c_pos: Dict[str, np.ndarray] = {}
        c_neg: Dict[str, np.ndarray] = {}
        with np.load(p, allow_pickle=True) as d:
            sids = [str(s) for s in d["site_ids"]]
            has_prob = any(f"prob_{i}" in d for i in range(len(sids)))
            if not has_prob:
                return None
            for i, sid in enumerate(sids):
                if f"prob_{i}" not in d:
                    continue
                yt = d[f"true_{i}"].astype(bool).ravel()
                pr = np.clip(d[f"prob_{i}"].astype(np.float64).ravel(), 0.0, 1.0)
                cl = str(cluster_by_site.get(sid, sid))
                all_clusters.add(cl)
                hp, _ = np.histogram(pr[yt], bins=edges)
                hn, _ = np.histogram(pr[~yt], bins=edges)
                if cl not in c_pos:
                    c_pos[cl] = hp.astype(np.float64)
                    c_neg[cl] = hn.astype(np.float64)
                else:
                    c_pos[cl] += hp
                    c_neg[cl] += hn
        per_seed_pos.append(c_pos)
        per_seed_neg.append(c_neg)
    cl_ids = sorted(all_clusters)
    if not cl_ids:
        return None
    pos_h = np.zeros((len(cl_ids), len(npz_paths), n_bins), dtype=np.float64)
    neg_h = np.zeros((len(cl_ids), len(npz_paths), n_bins), dtype=np.float64)
    for j, (cp, cn) in enumerate(zip(per_seed_pos, per_seed_neg)):
        for i, cl in enumerate(cl_ids):
            if cl in cp:
                pos_h[i, j] = cp[cl]
                neg_h[i, j] = cn[cl]
    return pos_h, neg_h, cl_ids


def _paired_pos_ap_hierarchical(
    pos_a: np.ndarray,
    neg_a: np.ndarray,
    pos_b: np.ndarray,
    neg_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    paired_seeds: bool = True,
) -> Dict[str, object]:
    """Hierarchical cluster x seed bootstrap on threshold-free Pos-AP via 256-bin histograms."""
    n_cl, na, _ = pos_a.shape
    _, nb, _ = pos_b.shape

    def _ap_from_hists(ph: np.ndarray, nh: np.ndarray) -> float:
        # ph, nh: (n_bins,)
        tp = np.cumsum(ph[::-1])
        fp = np.cumsum(nh[::-1])
        total_pos = float(tp[-1]) if tp.size else 0.0
        if total_pos <= 0.0:
            return 0.0
        prec = tp / np.maximum(1.0, tp + fp)
        rec = tp / total_pos
        drec = np.diff(np.concatenate(([0.0], rec)))
        return float(np.sum(prec * drec))

    ap_a_seeds = np.array([_ap_from_hists(pos_a[:, j].sum(axis=0), neg_a[:, j].sum(axis=0)) for j in range(na)], dtype=np.float64)
    ap_b_seeds = np.array([_ap_from_hists(pos_b[:, j].sum(axis=0), neg_b[:, j].sum(axis=0)) for j in range(nb)], dtype=np.float64)
    point_diff = float(np.mean(ap_a_seeds) - np.mean(ap_b_seeds))

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    use_paired = bool(paired_seeds and na == nb)
    for b in range(n_boot):
        c_idx = rng.integers(0, n_cl, size=n_cl)
        s_a = rng.integers(0, na, size=na) if na > 1 else np.zeros(1, dtype=np.int64)
        s_b = s_a if use_paired else (rng.integers(0, nb, size=nb) if nb > 1 else np.zeros(1, dtype=np.int64))
        pa = np.mean([_ap_from_hists(pos_a[c_idx, j].sum(axis=0), neg_a[c_idx, j].sum(axis=0)) for j in s_a])
        pb = np.mean([_ap_from_hists(pos_b[c_idx, j].sum(axis=0), neg_b[c_idx, j].sum(axis=0)) for j in s_b])
        boot_diffs[b] = pa - pb

    n_cross = int(min(np.sum(boot_diffs <= 0.0), np.sum(boot_diffs >= 0.0)))
    p_floor = float(2.0 / (n_boot + 1.0))
    p_val = float(min(1.0, max(p_floor, 2.0 * (n_cross + 1.0) / (n_boot + 1.0))))
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n_clusters": int(n_cl),
        "n_seeds_a": int(na),
        "n_seeds_b": int(nb),
        "mean_ap_a": float(np.mean(ap_a_seeds)),
        "mean_ap_b": float(np.mean(ap_b_seeds)),
        "point_ap_diff": point_diff,
        "ap_pct_ci_95": [float(lo), float(hi)],
        "ap_p_two_sided": p_val,
        "boot_n_cross": n_cross,
    }


def _build_cluster_matrices_from_npz(
    npz_paths: Sequence[Path],
    cluster_by_site: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build (n_clusters, n_seeds) intersection/union matrices for an arbitrary list of NPZs."""
    per_seed_cl_i: List[Dict[str, float]] = []
    per_seed_cl_u: List[Dict[str, float]] = []
    all_clusters: set = set()
    for p in npz_paths:
        ci: Dict[str, float] = {}
        cu: Dict[str, float] = {}
        with np.load(p, allow_pickle=True) as d:
            sids = [str(s) for s in d["site_ids"]]
            for i, sid in enumerate(sids):
                yt = d[f"true_{i}"].astype(bool)
                yp = d[f"pred_{i}"].astype(bool)
                cl = str(cluster_by_site.get(sid, sid))
                ci[cl] = ci.get(cl, 0.0) + float(np.logical_and(yt, yp).sum())
                cu[cl] = cu.get(cl, 0.0) + float(np.logical_or(yt, yp).sum())
                all_clusters.add(cl)
        per_seed_cl_i.append(ci)
        per_seed_cl_u.append(cu)
    cl_ids = sorted(all_clusters)
    ia = np.zeros((len(cl_ids), len(npz_paths)), dtype=np.float64)
    ua = np.zeros((len(cl_ids), len(npz_paths)), dtype=np.float64)
    for j, (ci, cu) in enumerate(zip(per_seed_cl_i, per_seed_cl_u)):
        for i, cl in enumerate(cl_ids):
            ia[i, j] = ci.get(cl, 0.0)
            ua[i, j] = cu.get(cl, 0.0)
    return ia, ua, cl_ids


def _load_external_npz_arrays(
    npz_path: Path,
    manifest: List[dict],
    exclude_site_ids: Sequence[str] = (EXCLUDED_GLASSHOUSE_SITE,),
) -> Dict[str, object]:
    """Load a save_site_predictions_npz external .npz and compute ex-glasshouse metrics."""
    excl = set(exclude_site_ids)
    site_region_map = {
        str(c["site_id"]): str(c.get("region", "unknown"))
        for c in manifest
        if c.get("is_positive", True)
    }
    chip_site_map = {str(c["chip_id"]): str(c.get("site_id", "")) for c in manifest}
    chip_region_map = {str(c["chip_id"]): str(c.get("region", "unknown")) for c in manifest}

    complex_inter: Dict[str, float] = {}
    complex_union: Dict[str, float] = {}
    complex_true_px: Dict[str, float] = {}
    complex_pred_px: Dict[str, float] = {}
    complex_region: Dict[str, str] = {}
    complex_pos_hist: Dict[str, np.ndarray] = {}
    complex_neg_hist: Dict[str, np.ndarray] = {}
    complex_th_inter: Dict[str, np.ndarray] = {}
    complex_th_union: Dict[str, np.ndarray] = {}

    pos_yt_list: List[np.ndarray] = []
    pos_yp_list: List[np.ndarray] = []
    pos_prob_list: List[np.ndarray] = []
    isr_yt_list: List[np.ndarray] = []
    isr_prob_list: List[np.ndarray] = []

    with np.load(npz_path, allow_pickle=True) as z:
        site_ids = [str(s) for s in z["site_ids"]]
        has_prob = "prob_0" in z

        for idx, sid in enumerate(site_ids):
            if sid in excl:
                continue
            yt = (np.asarray(z[f"true_{idx}"]).ravel() > 0)
            yp = (np.asarray(z[f"pred_{idx}"]).ravel() > 0)
            reg = site_region_map.get(sid, "unknown")
            pos_yt_list.append(yt)
            pos_yp_list.append(yp)

            if has_prob and f"prob_{idx}" in z:
                pr = np.clip(np.asarray(z[f"prob_{idx}"], dtype=np.float32).ravel(), 0.0, 1.0)
                pos_prob_list.append(pr)
                if reg == "ISR":
                    isr_yt_list.append(yt)
                    isr_prob_list.append(pr)
                bin_idx = np.minimum(AP_HIST_BINS - 1, (pr * AP_HIST_BINS).astype(np.int32))
                ph = np.bincount(bin_idx[yt], minlength=AP_HIST_BINS).astype(np.float64)
                nh = np.bincount(bin_idx[~yt], minlength=AP_HIST_BINS).astype(np.float64)
                complex_pos_hist[sid] = ph
                complex_neg_hist[sid] = nh

                th_i = np.empty(len(LOCO_THRESH_GRID), dtype=np.float64)
                th_u = np.empty(len(LOCO_THRESH_GRID), dtype=np.float64)
                for ti, th in enumerate(LOCO_THRESH_GRID):
                    pt = pr > th
                    th_i[ti] = float(np.sum(yt & pt))
                    th_u[ti] = float(np.sum(yt | pt))
                complex_th_inter[sid] = th_i
                complex_th_union[sid] = th_u

            complex_inter[sid] = float(np.sum(yt & yp))
            complex_union[sid] = float(np.sum(yt | yp))
            complex_true_px[sid] = float(np.sum(yt))
            complex_pred_px[sid] = float(np.sum(yp))
            complex_region[sid] = reg

        pos_chip_ids = [str(x) for x in z["pos_chip_ids"]] if "pos_chip_ids" in z else []
        pos_top5 = np.asarray(z["pos_top5_scores"], dtype=np.float64) if "pos_top5_scores" in z else None

        neg_chip_ids = [str(x) for x in z["neg_chip_ids"]] if "neg_chip_ids" in z else []
        neg_pred_pixels = (
            np.asarray(z["neg_pred_pixels"], dtype=np.int64)
            if "neg_pred_pixels" in z
            else np.zeros(0, dtype=np.int64)
        )
        neg_top5 = np.asarray(z["neg_top5_scores"], dtype=np.float64) if "neg_top5_scores" in z else None
        if "neg_regions" in z:
            neg_regions = [str(x) for x in z["neg_regions"]]
        else:
            neg_regions = [chip_region_map.get(cid, "unknown") for cid in neg_chip_ids]

    pos_yt = np.concatenate(pos_yt_list) if pos_yt_list else np.zeros(0, dtype=bool)
    pos_yp = np.concatenate(pos_yp_list) if pos_yp_list else np.zeros(0, dtype=bool)
    pos_i = float(np.sum(pos_yt & pos_yp))
    pos_u = float(np.sum(pos_yt | pos_yp))
    pos_iou = pos_i / pos_u if pos_u > 0 else 0.0

    neg_total_fp_px = float(np.sum(neg_pred_pixels)) if neg_pred_pixels.size else 0.0
    all_iou = pos_i / (pos_u + neg_total_fp_px) if (pos_u + neg_total_fp_px) > 0 else 0.0

    pos_ap = None
    isr_pos_ap = None
    best_th_pos_iou = None
    best_th = None
    loco_pos_iou = None
    if has_prob and pos_prob_list:
        pos_pr = np.concatenate(pos_prob_list)
        pos_ap = float(
            compute_pixel_ap(
                [{"is_positive": True, "y_true": pos_yt.astype(np.uint8), "y_prob": pos_pr}],
                positive_chips_only=True,
            )
        )
        if isr_yt_list and isr_prob_list:
            isr_yt = np.concatenate(isr_yt_list)
            isr_pr = np.concatenate(isr_prob_list)
            isr_pos_ap = float(
                compute_pixel_ap(
                    [{"is_positive": True, "y_true": isr_yt.astype(np.uint8), "y_prob": isr_pr}],
                    positive_chips_only=True,
                )
            )
        # Oracle best threshold (kept for traceability)
        sids_prob = sorted(complex_th_inter.keys())
        tot_th_i = np.sum([complex_th_inter[s] for s in sids_prob], axis=0)
        tot_th_u = np.sum([complex_th_union[s] for s in sids_prob], axis=0)
        th_ious = tot_th_i / np.maximum(1.0, tot_th_u)
        bi = int(np.argmax(th_ious))
        best_th_pos_iou = float(th_ious[bi])
        best_th = float(LOCO_THRESH_GRID[bi])

        # Strictly out-of-sample Leave-One-Complex-Out (LOCO) threshold Pos-IoU
        if len(sids_prob) >= 2:
            loco_i_sum = 0.0
            loco_u_sum = 0.0
            for s in sids_prob:
                other_i = tot_th_i - complex_th_inter[s]
                other_u = tot_th_u - complex_th_union[s]
                other_bi = int(np.argmax(other_i / np.maximum(1.0, other_u)))
                loco_i_sum += float(complex_th_inter[s][other_bi])
                loco_u_sum += float(complex_th_union[s][other_bi])
            loco_pos_iou = float(loco_i_sum / max(1.0, loco_u_sum))

    # Per-country Ex-GH IoU (including valid OMN tzsam_52820) for consistent M6 vs M5 macros
    by_reg_i: Dict[str, float] = {}
    by_reg_u: Dict[str, float] = {}
    for sid in complex_inter:
        reg = complex_region[sid]
        by_reg_i[reg] = by_reg_i.get(reg, 0.0) + complex_inter[sid]
        by_reg_u[reg] = by_reg_u.get(reg, 0.0) + complex_union[sid]
    by_reg_iou = {reg: float(by_reg_i[reg] / max(1.0, by_reg_u[reg])) for reg in sorted(by_reg_i)}
    m6_macro = float(np.mean(list(by_reg_iou.values()))) if by_reg_iou else 0.0
    ex_omn_vals = [v for r, v in by_reg_iou.items() if r != "OMN"]
    m5_macro = float(np.mean(ex_omn_vals)) if ex_omn_vals else 0.0

    # Control false-alarm accounting (All 35 vs Ex-OMN 32)
    neg_n_all = len(neg_pred_pixels)
    neg_fp5_all = int(np.sum(neg_pred_pixels >= 5)) if neg_n_all > 0 else 0
    neg_ex_mask = np.array([reg != "OMN" for reg in neg_regions], dtype=bool) if neg_n_all > 0 else np.zeros(0, dtype=bool)
    neg_n_ex_omn = int(np.sum(neg_ex_mask))
    neg_fp5_ex_omn = int(np.sum(neg_pred_pixels[neg_ex_mask] >= 5)) if neg_n_ex_omn > 0 else 0

    # Chip-level Top-5 ROC-AUC and PR-AUC (excluding glasshouse chips)
    top5_roc_all35 = None
    top5_pr_all35 = None
    n_pos_chips_kept = sum(
        1
        for c in manifest
        if bool(c.get("is_positive", True)) and str(c.get("site_id", "")) not in excl
    )
    if pos_top5 is not None and neg_top5 is not None and len(pos_chip_ids) == len(pos_top5):
        kept_pos_scores = [
            float(sc)
            for cid, sc in zip(pos_chip_ids, pos_top5)
            if chip_site_map.get(cid, "") not in excl
        ]
        n_pos_chips_kept = len(kept_pos_scores)
        if kept_pos_scores and len(neg_top5) > 0:
            chip_y = np.array([1] * len(kept_pos_scores) + [0] * len(neg_top5), dtype=bool)
            chip_s = np.array(kept_pos_scores + [float(x) for x in neg_top5], dtype=np.float64)
            top5_roc_all35, top5_pr_all35 = _binary_roc_pr_auc(chip_y, chip_s)

    true_ha = float(sum(complex_true_px.values()) * PX_AREA_HA)
    pred_ha = float(sum(complex_pred_px.values()) * PX_AREA_HA)
    pred_true_ratio = pred_ha / max(1e-9, true_ha)

    return {
        "npz_path": str(npz_path),
        "n_complexes": len(complex_inter),
        "n_pos_chips": int(n_pos_chips_kept),
        "n_neg_chips_all": int(neg_n_all),
        "n_neg_chips_ex_omn": int(neg_n_ex_omn),
        "has_prob": bool(has_prob and bool(pos_prob_list)),
        "pos_iou": float(pos_iou),
        "all_iou": float(all_iou),
        "pos_ap": pos_ap,
        "isr_pos_ap": isr_pos_ap,
        "isr_pos_iou": by_reg_iou.get("ISR"),
        "omn_valid_pv_iou": by_reg_iou.get("OMN"),
        "per_country_ex_gh_iou": by_reg_iou,
        "ex_gh_m6_macro": m6_macro,
        "ex_omn_m5_macro": m5_macro,
        "top5_roc_auc_all35": top5_roc_all35,
        "top5_pr_auc_all35": top5_pr_all35,
        "loco_pos_iou": loco_pos_iou,
        "best_th_pos_iou": best_th_pos_iou,
        "best_th": best_th,
        "true_ha": true_ha,
        "pred_ha": pred_ha,
        "pred_true_ratio": float(pred_true_ratio),
        "neg_fpr5_all35": float(neg_fp5_all / neg_n_all) if neg_n_all > 0 else None,
        "neg_fpr5_ex_omn32": float(neg_fp5_ex_omn / neg_n_ex_omn) if neg_n_ex_omn > 0 else None,
        "neg_fp_area_ha_per_100km2_all35": float((neg_total_fp_px * PX_AREA_HA) / (max(1, neg_n_all) * CHIP_AREA_KM2 / 100.0)),
        "complex_inter": complex_inter,
        "complex_union": complex_union,
        "complex_region": complex_region,
        "complex_pos_hist": complex_pos_hist,
        "complex_neg_hist": complex_neg_hist,
    }


def _bootstrap_external_pos_ap_ci(
    seed_recs: Sequence[dict],
    complex_ids: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Optional[List[float]]:
    """Fast 14-complex x N-seed hierarchical bootstrap 95% CI on Ex-GH Pos-AP using 1000-bin histograms."""
    valid_recs = [r for r in seed_recs if r.get("has_prob") and r.get("complex_pos_hist")]
    if not valid_recs or not complex_ids:
        return None
    n_c = len(complex_ids)
    n_s = len(valid_recs)
    ph = np.zeros((n_c, n_s, AP_HIST_BINS), dtype=np.float64)
    nh = np.zeros((n_c, n_s, AP_HIST_BINS), dtype=np.float64)
    for j, r in enumerate(valid_recs):
        for i, cid in enumerate(complex_ids):
            if cid in r["complex_pos_hist"]:
                ph[i, j] = r["complex_pos_hist"][cid]
                nh[i, j] = r["complex_neg_hist"][cid]

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        c_idx = rng.integers(0, n_c, size=n_c)
        s_idx = rng.integers(0, n_s, size=n_s) if n_s > 1 else np.zeros(1, dtype=np.int64)
        ph_b = ph[c_idx][:, s_idx]  # (n_c, n_s, bins)
        nh_b = nh[c_idx][:, s_idx]
        seed_aps = [
            _hist_pixel_ap(np.sum(ph_b[:, j], axis=0), np.sum(nh_b[:, j], axis=0))
            for j in range(n_s)
        ]
        boots[b] = float(np.mean(seed_aps))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float(lo), float(hi)]


def _build_complex_matrices(
    seed_recs: Sequence[dict],
    complex_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    n_c = len(complex_ids)
    n_s = len(seed_recs)
    inter = np.zeros((n_c, n_s), dtype=np.float64)
    union = np.zeros((n_c, n_s), dtype=np.float64)
    for j, rec in enumerate(seed_recs):
        ci = rec["complex_inter"]
        cu = rec["complex_union"]
        for i, sid in enumerate(complex_ids):
            inter[i, j] = float(ci.get(sid, 0.0))
            union[i, j] = float(cu.get(sid, 0.0))
    return inter, union


def run_option2_external_ex_glasshouse(
    repo_root: Path,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute exact ex-tzsam_57011 (14 complexes) metrics, LOCO thresholds, AP CIs, ISR AP, and contrasts."""
    ext_eval_p = repo_root / "experiments/logs/external_test_eval.json"
    ext_man_p = repo_root / "data/external_test/manifest.json"
    if not ext_eval_p.is_file() or not ext_man_p.is_file():
        return {"status": "missing_external_metadata"}

    ext_eval = json.loads(ext_eval_p.read_text(encoding="utf-8"))
    ext_man = json.loads(ext_man_p.read_text(encoding="utf-8"))
    ckpts = ext_eval.get("checkpoints") or {}

    per_ckpt: Dict[str, dict] = {}
    missing_npz: List[str] = []
    for k, v in sorted(ckpts.items()):
        rel = v.get("npz_path")
        if not rel:
            continue
        p = repo_root / rel
        if not p.is_file():
            missing_npz.append(rel)
            continue
        rec = _load_external_npz_arrays(p, ext_man, exclude_site_ids=(EXCLUDED_GLASSHOUSE_SITE,))
        rec["ckpt_kind"] = v.get("ckpt_kind")
        rec["norm_mode"] = v.get("norm_mode")
        per_ckpt[k] = rec

    if not per_ckpt:
        return {"status": "no_external_npz_found", "missing_count": len(missing_npz)}

    sample_rec = next(iter(per_ckpt.values()))
    complex_ids = sorted(sample_rec["complex_inter"].keys())

    group_defs: List[Tuple[str, List[str]]] = [
        ("dinov2_lora_source__final__source_welford", ["dinov2_lora_source_source_welford_all_seed42__final__source_welford"]),
        ("dinov2_lora_source__final__target_welford", ["dinov2_lora_source_source_welford_all_seed42__final__target_welford"]),
        ("unet_source__best__source_welford", ["unet_source__best__source_welford"]),
        ("unet_source__best__target_welford", ["unet_source__best__target_welford"]),
        ("unet_source_rgb__best__source_welford", ["unet_source_rgb__best__source_welford"]),
        ("unet_source_rgb__best__target_welford", ["unet_source_rgb__best__target_welford"]),
        ("unet_source_rgb__final__target_welford", ["unet_source_rgb__final__target_welford"]),
    ]
    mg = ext_eval.get("multi_seed_group_means") or {}
    for gname in sorted(mg.keys()):
        group_defs.append((gname, sorted(list(mg[gname].get("members") or []))))

    cohorts_out: Dict[str, dict] = {}
    cohort_recs: Dict[str, List[dict]] = {}
    for gname, members in group_defs:
        recs = [per_ckpt[m] for m in members if m in per_ckpt]
        if not recs:
            continue
        cohort_recs[gname] = recs
        ia, ua = _build_complex_matrices(recs, complex_ids)
        boot = hierarchical_site_seed_bootstrap(ia, ua, n_boot=n_boot, seed=seed)
        pos_aps = [r["pos_ap"] for r in recs if r["pos_ap"] is not None]
        isr_aps = [r["isr_pos_ap"] for r in recs if r["isr_pos_ap"] is not None]
        rocs = [r["top5_roc_auc_all35"] for r in recs if r["top5_roc_auc_all35"] is not None]
        pr_aucs = [r["top5_pr_auc_all35"] for r in recs if r["top5_pr_auc_all35"] is not None]
        loco_ious = [r["loco_pos_iou"] for r in recs if r["loco_pos_iou"] is not None]
        best_th_ious = [r["best_th_pos_iou"] for r in recs if r["best_th_pos_iou"] is not None]
        ap_ci = _bootstrap_external_pos_ap_ci(recs, complex_ids, n_boot=min(1000, n_boot), seed=seed)
        cohorts_out[gname] = {
            "n_seeds": len(recs),
            "ckpt_kind": recs[0]["ckpt_kind"],
            "norm_mode": recs[0]["norm_mode"],
            "n_complexes": len(complex_ids),
            "n_pos_chips": recs[0]["n_pos_chips"],
            "ex_glasshouse_pos_iou_mean": float(np.mean([r["pos_iou"] for r in recs])),
            "ex_glasshouse_pos_iou_sd": float(np.std([r["pos_iou"] for r in recs], ddof=1)) if len(recs) > 1 else None,
            "ex_glasshouse_pos_iou_ci_95": boot["pooled_pct_ci_95"],
            "ex_glasshouse_complex_mean_iou": float(boot["point_cluster_mean_iou"]),
            "ex_glasshouse_complex_mean_ci_95": boot["site_mean_pct_ci_95"],
            "ex_glasshouse_all_iou_mean": float(np.mean([r["all_iou"] for r in recs])),
            "ex_glasshouse_pos_ap_mean": float(np.mean(pos_aps)) if pos_aps else None,
            "ex_glasshouse_pos_ap_ci_95": ap_ci,
            "isr_pos_ap_mean": float(np.mean(isr_aps)) if isr_aps else None,
            "ex_glasshouse_per_country_iou_mean": {
                reg: float(np.mean([r["per_country_ex_gh_iou"][reg] for r in recs if reg in r["per_country_ex_gh_iou"]]))
                for reg in sorted(sample_rec["per_country_ex_gh_iou"].keys())
            },
            "omn_ex_gh_pos_iou_mean": (
                float(np.mean([r["per_country_ex_gh_iou"]["OMN"] for r in recs if "OMN" in r["per_country_ex_gh_iou"]]))
                if any("OMN" in r["per_country_ex_gh_iou"] for r in recs) else None
            ),
            "ex_glasshouse_m6_macro_mean": float(np.mean([r["ex_gh_m6_macro"] for r in recs])),
            "ex_oman_m5_macro_mean": float(np.mean([r["ex_omn_m5_macro"] for r in recs])),
            "ex_glasshouse_top5_roc_auc_mean": float(np.mean(rocs)) if rocs else None,
            "ex_glasshouse_top5_pr_auc_mean": float(np.mean(pr_aucs)) if pr_aucs else None,
            "ex_glasshouse_loco_pos_iou_mean": float(np.mean(loco_ious)) if loco_ious else None,
            "ex_glasshouse_best_th_pos_iou_mean": float(np.mean(best_th_ious)) if best_th_ious else None,
            "ex_glasshouse_pred_true_ratio_mean": float(np.mean([r["pred_true_ratio"] for r in recs])),
            "fpr5_all35_mean": float(np.mean([r["neg_fpr5_all35"] for r in recs])),
            "fpr5_ex_omn32_mean": float(np.mean([r["neg_fpr5_ex_omn32"] for r in recs])),
            "has_prob": bool(pos_aps),
        }

    pair_specs = [
        ("sft_rgb_all_vs_sft_6b_all", "unet_source_ft_rgb_all__final__target_welford", "unet_source_ft_all__final__target_welford"),
        ("dinov2_scratch_all_vs_sft_rgb_all", "dinov2_lora_all__final__target_welford", "unet_source_ft_rgb_all__final__target_welford"),
        ("dinov2_src_init_all_vs_sft_rgb_all", "dinov2_lora_src_init_all__final__target_welford", "unet_source_ft_rgb_all__final__target_welford"),
        ("dinov2_src_init_all_vs_sft_6b_all", "dinov2_lora_src_init_all__final__target_welford", "unet_source_ft_all__final__target_welford"),
        ("dinov2_scratch_all_vs_sft_6b_all", "dinov2_lora_all__final__target_welford", "unet_source_ft_all__final__target_welford"),
        ("sft_6b_all_vs_source_6b_zero_gulfw", "unet_source_ft_all__final__target_welford", "unet_source__best__target_welford"),
        ("sft_6b_all_vs_source_6b_zero_srcw", "unet_source_ft_all__final__target_welford", "unet_source__best__source_welford"),
        ("sft_rgb_all_vs_source_rgb_zero_gulfw", "unet_source_ft_rgb_all__final__target_welford", "unet_source_rgb__best__target_welford"),
        ("dinov2_src_zero_gulfw_vs_srcw", "dinov2_lora_source__final__target_welford", "dinov2_lora_source__final__source_welford"),
        ("sft_6b_20_lr5e5_vs_sft_6b_all", "unet_source_ft_20_lr5e-05__final__target_welford", "unet_source_ft_all__final__target_welford"),
    ]
    paired_out: Dict[str, dict] = {}
    for pname, ka, kb in pair_specs:
        if ka not in cohort_recs or kb not in cohort_recs:
            continue
        ia, ua = _build_complex_matrices(cohort_recs[ka], complex_ids)
        ib, ub = _build_complex_matrices(cohort_recs[kb], complex_ids)
        paired_out[pname] = _cluster_sign_and_bootstrap_stats(
            ia, ua, ib, ub, n_boot=n_boot, seed=seed, paired_seeds=(ia.shape[1] == ib.shape[1])
        )

    return {
        "status": "ok",
        "excluded_site_id": EXCLUDED_GLASSHOUSE_SITE,
        "retained_complex_ids": complex_ids,
        "n_complexes": len(complex_ids),
        "n_pos_chips": sample_rec["n_pos_chips"],
        "n_neg_chips_all35": sample_rec["n_neg_chips_all"],
        "n_neg_chips_ex_omn32": sample_rec["n_neg_chips_ex_omn"],
        "n_checkpoints_evaluated": len(per_ckpt),
        "missing_npz_count": len(missing_npz),
        "cohorts": cohorts_out,
        "paired_contrasts_14_complexes": paired_out,
    }


def _summarize_cohort_breakdowns(npz_paths: Sequence[Path], lock_p: Path, man_p: Path) -> Dict[str, object]:
    per_seed = [evaluate_npz_archive_breakdown(p, lock_p, man_p) for p in npz_paths]
    regional = {
        "n_seeds": len(per_seed),
        "overall_pos_pooled_iou_mean": float(np.mean([x["overall_pos_pooled_iou"] for x in per_seed])),
        "overall_pos_pooled_iou_sd": float(np.std([x["overall_pos_pooled_iou"] for x in per_seed], ddof=1)) if len(per_seed) > 1 else None,
        "overall_all_pooled_iou_mean": float(np.mean([x["overall_all_pooled_iou"] for x in per_seed])),
        "per_region": {
            reg: {
                "pooled_iou_mean": float(np.mean([x["regional_breakdown"][reg]["pooled_iou"] for x in per_seed])),
                "pooled_iou_sd": float(np.std([x["regional_breakdown"][reg]["pooled_iou"] for x in per_seed], ddof=1)) if len(per_seed) > 1 else None,
                "site_mean_iou_mean": float(np.mean([x["regional_breakdown"][reg]["site_mean_iou"] for x in per_seed])),
            }
            for reg in ("DZ", "EG_utility", "EG_small")
        },
    }
    strata = {}
    for dk in ("all_210", "clean_209", "clean_208", "pure_150", "barren_94", "anthro_56"):
        rates = [x["control_denominators"][dk]["fpr5"] for x in per_seed if dk in x["control_denominators"]]
        k_sum = sum(x["control_denominators"][dk]["fp_count"] for x in per_seed if dk in x["control_denominators"])
        n_sum = sum(x["control_denominators"][dk]["n"] for x in per_seed if dk in x["control_denominators"])
        if rates:
            strata[dk] = {"mean_fpr5": float(np.mean(rates)), "pooled_k": int(k_sum), "pooled_n": int(n_sum)}
    return {"regional_summary": regional, "stratum_summary": strata}


def _paired_fpr_unequal_seeds(
    group_a: Sequence[Path],
    group_b: Sequence[Path],
    neg_cluster_by_chip: Dict[str, str],
    excluded_ids: Sequence[str] = ("test_30042_chip0001",),
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Dict[str, object]]:
    """Cluster-aware FPR difference CI & p-value supporting unequal seed counts (e.g. N=6 vs N=3)."""
    cids_a, mat_a = _collect_neg_flags_across_seeds(group_a, excluded_ids=excluded_ids)
    cids_b, mat_b = _collect_neg_flags_across_seeds(group_b, excluded_ids=excluded_ids)
    if not cids_a or cids_a != cids_b:
        return None
    if mat_a.shape[1] == mat_b.shape[1]:
        flat_a = mat_a.T.ravel()
        flat_b = mat_b.T.ravel()
        flat_cl = [neg_cluster_by_chip[c] for _ in range(mat_a.shape[1]) for c in cids_a]
        return cluster_aware_paired_fpr_test(flat_a, flat_b, flat_cl, n_perm=5000, n_boot=3000, seed=seed)

    # Cluster-paired, independent-seed inner bootstrap for unequal seed counts
    cl_to_idx: Dict[str, List[int]] = {}
    for idx, cid in enumerate(cids_a):
        cl = neg_cluster_by_chip[cid]
        cl_to_idx.setdefault(cl, []).append(idx)
    cl_lists = [cl_to_idx[k] for k in sorted(cl_to_idx.keys())]
    n_cl = len(cl_lists)
    na, nb = mat_a.shape[1], mat_b.shape[1]

    # Pre-aggregate per-cluster numerator/denominator per seed
    num_a = np.array([[mat_a[idxs, j].sum() for j in range(na)] for idxs in cl_lists], dtype=np.float64)
    num_b = np.array([[mat_b[idxs, j].sum() for j in range(nb)] for idxs in cl_lists], dtype=np.float64)
    den = np.array([len(idxs) for idxs in cl_lists], dtype=np.float64)

    fpr_a = float(mat_a.mean())
    fpr_b = float(mat_b.mean())
    delta = fpr_a - fpr_b

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        c_idx = rng.integers(0, n_cl, size=n_cl)
        s_a = rng.integers(0, na, size=na) if na > 1 else np.zeros(1, dtype=np.int64)
        s_b = rng.integers(0, nb, size=nb) if nb > 1 else np.zeros(1, dtype=np.int64)
        tot_den = float(np.sum(den[c_idx]))
        fa = float(np.mean(np.sum(num_a[c_idx][:, s_a], axis=0) / tot_den))
        fb = float(np.mean(np.sum(num_b[c_idx][:, s_b], axis=0) / tot_den))
        boots[b] = fa - fb

    n_cross = int(min(np.sum(boots <= 0.0), np.sum(boots >= 0.0)))
    p_floor = float(2.0 / (n_boot + 1.0))
    p_boot = float(min(1.0, max(p_floor, 2.0 * (n_cross + 1.0) / (n_boot + 1.0))))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_chips": len(cids_a),
        "n_clusters": n_cl,
        "fpr_a": fpr_a,
        "fpr_b": fpr_b,
        "delta_fpr": delta,
        "cluster_boot_p_two_sided": p_boot,
        "cluster_boot_diff_ci_95": [float(lo), float(hi)],
        "boot_n_cross": n_cross,
    }


def run_option2_checkpointed_dinov2_contrasts(
    repo_root: Path,
    manifest_path: str = "data/processed/chips/manifest.json",
    adjudication_lock: str = "data/splits/control_adjudication_v2.json",
    geo_path: str = "data/splits/test_curated_2022.geojson",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Re-run Table V and Table VIII contrasts on Checkpointed FP32 (N=3) AND Pooled N=6 DINOv2-LoRA."""
    man_p = repo_root / manifest_path
    lock_p = repo_root / adjudication_lock
    geo_p = repo_root / geo_path
    missing_meta = [str(p) for p in (man_p, lock_p, geo_p) if not p.is_file()]
    if missing_meta:
        return {"status": "missing_benchmark_metadata", "missing_files": missing_meta}

    cinfo = compute_test_spatial_cluster_map(geo_p, man_p)
    c_site = cinfo["cluster_by_site"]
    c_neg = cinfo["neg_cluster_by_chip"]
    logs = repo_root / "experiments/logs"
    seeds_3 = (42, 7, 2024)

    cohorts = {
        "orig_dinov2_lora_all_3s_final": (logs / "site_preds/final_epoch", "dinov2_lora_all_seed{seed}.npz", seeds_3),
        "ckpt_dinov2_lora_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "dinov2_lora_all_seed{seed}.npz", seeds_3),
        "ckpt_dinov2_probe_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "dinov2_probe_all_seed{seed}.npz", seeds_3),
        "ckpt_prithvi_6b_lora_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "prithvi_6b_lora_all_seed{seed}.npz", seeds_3),
        "ckpt_prithvi_rgb_lora_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "prithvi_rgb_lora_all_seed{seed}.npz", seeds_3),
        "ckpt_prithvi_6b_probe_all_3s_final": (logs / "revision5_preds/table5_all_backfill/final_epoch", "prithvi_6b_probe_all_seed{seed}.npz", seeds_3),
        "primary_unet_target_all_3s_final": (logs / "site_preds/final_epoch", "unet_target_resnet50_all_seed{seed}.npz", seeds_3),
        "source_ft_all_3s_final": (logs / "follow_up_preds/final_epoch", "unet_source_ft_resnet50_all_seed{seed}.npz", seeds_3),
        "dinov2_src_init_all_3s_final": (logs / "follow_up_preds/final_epoch", "dinov2_lora_src_init_all_seed{seed}.npz", seeds_3),
    }

    discovered: Dict[str, List[Path]] = {}
    for label, (bdir, pat, s_list) in cohorts.items():
        found = _discover_group_npz(bdir, pat, s_list)
        if found:
            discovered[label] = found

    if "ckpt_dinov2_lora_all_3s_final" not in discovered:
        return {"status": "missing_ckpt_dinov2_npz", "discovered_keys": sorted(discovered.keys())}

    ckpt_sum = _summarize_cohort_breakdowns(discovered["ckpt_dinov2_lora_all_3s_final"], lock_p, man_p)

    # Pooled N=6 DINOv2-LoRA (original 3s + FP32 3s)
    pooled_n6_paths = list(discovered.get("orig_dinov2_lora_all_3s_final", [])) + list(discovered["ckpt_dinov2_lora_all_3s_final"])
    pooled_n6_out: Dict[str, object] = {}
    if len(pooled_n6_paths) == 6:
        p6_sum = _summarize_cohort_breakdowns(pooled_n6_paths, lock_p, man_p)
        ia6, ua6, _ = _build_cluster_matrices_from_npz(pooled_n6_paths, c_site)
        n6_pair_specs = [
            ("n6_table5_dinov2_vs_prithvi6b_all", "ckpt_prithvi_6b_lora_all_3s_final"),
            ("n6_table5_dinov2_vs_prithvi_rgb_all", "ckpt_prithvi_rgb_lora_all_3s_final"),
            ("n6_table5_dinov2_vs_probe_all", "ckpt_dinov2_probe_all_3s_final"),
            ("n6_table5_dinov2_vs_prithvi6b_probe_all", "ckpt_prithvi_6b_probe_all_3s_final"),
            ("n6_table5_dinov2_vs_target_all", "primary_unet_target_all_3s_final"),
            ("n6_table8_sft_all_vs_dinov2_all", "source_ft_all_3s_final"),
            ("n6_table8_dinov2_src_init_all_vs_dinov2_n6", "dinov2_src_init_all_3s_final"),
        ]
        n6_pairs: Dict[str, dict] = {}
        for pname, kb in n6_pair_specs:
            if kb not in discovered:
                continue
            ib, ub, _ = _build_cluster_matrices_from_npz(discovered[kb], c_site)
            if pname.startswith("n6_table8_"):
                hier = _cluster_sign_and_bootstrap_stats(ib, ub, ia6, ua6, n_boot=n_boot, seed=seed, paired_seeds=False)
                f209 = _paired_fpr_unequal_seeds(discovered[kb], pooled_n6_paths, c_neg, ("test_30042_chip0001",), n_boot=n_boot, seed=seed)
                f210 = _paired_fpr_unequal_seeds(discovered[kb], pooled_n6_paths, c_neg, (), n_boot=n_boot, seed=seed)
            else:
                hier = _cluster_sign_and_bootstrap_stats(ia6, ua6, ib, ub, n_boot=n_boot, seed=seed, paired_seeds=False)
                f209 = _paired_fpr_unequal_seeds(pooled_n6_paths, discovered[kb], c_neg, ("test_30042_chip0001",), n_boot=n_boot, seed=seed)
                f210 = _paired_fpr_unequal_seeds(pooled_n6_paths, discovered[kb], c_neg, (), n_boot=n_boot, seed=seed)
            n6_pairs[pname] = {
                "hierarchical_clusters_x_seeds": hier,
                "cluster_aware_fpr_tests": {"clean_209": f209, "all_210": f210},
            }
        # Include Prithvi RGB vs 6B for complete 6-row Table V Holm family
        if "ckpt_prithvi_rgb_lora_all_3s_final" in discovered and "ckpt_prithvi_6b_lora_all_3s_final" in discovered:
            ia_p, ua_p, _ = _build_cluster_matrices_from_npz(discovered["ckpt_prithvi_rgb_lora_all_3s_final"], c_site)
            ib_p, ub_p, _ = _build_cluster_matrices_from_npz(discovered["ckpt_prithvi_6b_lora_all_3s_final"], c_site)
            n6_pairs["n6_table5_prithvi_rgb_vs_prithvi6b_all"] = {
                "hierarchical_clusters_x_seeds": _cluster_sign_and_bootstrap_stats(ia_p, ua_p, ib_p, ub_p, n_boot=n_boot, seed=seed, paired_seeds=True),
                "cluster_aware_fpr_tests": {
                    "clean_209": _paired_fpr_unequal_seeds(discovered["ckpt_prithvi_rgb_lora_all_3s_final"], discovered["ckpt_prithvi_6b_lora_all_3s_final"], c_neg, ("test_30042_chip0001",), n_boot=n_boot, seed=seed),
                    "all_210": _paired_fpr_unequal_seeds(discovered["ckpt_prithvi_rgb_lora_all_3s_final"], discovered["ckpt_prithvi_6b_lora_all_3s_final"], c_neg, (), n_boot=n_boot, seed=seed),
                },
            }
        t5_n6_keys = [
            "n6_table5_dinov2_vs_prithvi6b_all",
            "n6_table5_dinov2_vs_prithvi_rgb_all",
            "n6_table5_dinov2_vs_probe_all",
            "n6_table5_dinov2_vs_prithvi6b_probe_all",
            "n6_table5_dinov2_vs_target_all",
            "n6_table5_prithvi_rgb_vs_prithvi6b_all",
        ]
        t5_n6_present = [k for k in t5_n6_keys if k in n6_pairs]
        t5_n6_holm = {}
        if t5_n6_present:
            p_raws = [float(n6_pairs[k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"]) for k in t5_n6_present]
            p_holms = holm_adjust_pure(p_raws)
            t5_n6_holm = {k: {"p_cl_raw": pr, "p_cl_holm": ph} for k, pr, ph in zip(t5_n6_present, p_raws, p_holms)}
        pooled_n6_out = {
            "status": "ok",
            "n_seeds": 6,
            "regional_summary": p6_sum["regional_summary"],
            "stratum_summary": p6_sum["stratum_summary"],
            "paired_contrasts": n6_pairs,
            "table_v_n6_holm": t5_n6_holm,
        }

    # Preserve existing Checkpointed FP32 N=3 block
    pair_specs = [
        ("ckpt_table5_dinov2_vs_prithvi6b_all", "ckpt_dinov2_lora_all_3s_final", "ckpt_prithvi_6b_lora_all_3s_final"),
        ("ckpt_table5_dinov2_vs_prithvi_rgb_all", "ckpt_dinov2_lora_all_3s_final", "ckpt_prithvi_rgb_lora_all_3s_final"),
        ("ckpt_table5_dinov2_vs_probe_all", "ckpt_dinov2_lora_all_3s_final", "ckpt_dinov2_probe_all_3s_final"),
        ("ckpt_table5_dinov2_vs_prithvi6b_probe_all", "ckpt_dinov2_lora_all_3s_final", "ckpt_prithvi_6b_probe_all_3s_final"),
        ("ckpt_table5_dinov2_vs_target_all", "ckpt_dinov2_lora_all_3s_final", "primary_unet_target_all_3s_final"),
        ("ckpt_table5_prithvi_rgb_vs_prithvi6b_all", "ckpt_prithvi_rgb_lora_all_3s_final", "ckpt_prithvi_6b_lora_all_3s_final"),
        ("ckpt_table8_sft_all_vs_dinov2_all", "source_ft_all_3s_final", "ckpt_dinov2_lora_all_3s_final"),
        ("ckpt_table8_dinov2_src_init_all_vs_ckpt_scratch_all", "dinov2_src_init_all_3s_final", "ckpt_dinov2_lora_all_3s_final"),
    ]
    pairs_out: Dict[str, dict] = {}
    for pname, ka, kb in pair_specs:
        if ka in discovered and kb in discovered:
            pairs_out[pname] = summarize_paired_npz_groups(discovered[ka], discovered[kb], cinfo)
            ia, ua, cl_ids = _build_cluster_matrices_from_npz(discovered[ka], c_site)
            ib, ub, _ = _build_cluster_matrices_from_npz(discovered[kb], c_site)
            sc = _cluster_sign_and_bootstrap_stats(ia, ua, ib, ub, n_boot=n_boot, seed=seed, paired_seeds=True)
            cl_diff_vec = np.mean(ia / np.maximum(1.0, ua), axis=1) - np.mean(ib / np.maximum(1.0, ub), axis=1)
            order_d = np.argsort(cl_diff_vec)
            top_neg = [{"cluster": cl_ids[idx], "delta": float(cl_diff_vec[idx])} for idx in order_d[:3]]
            top_pos = [{"cluster": cl_ids[idx], "delta": float(cl_diff_vec[idx])} for idx in order_d[-3:][::-1]]
            pairs_out[pname]["cluster_sign_and_crossings"] = {
                "clusters_pos": sc["clusters_pos"],
                "clusters_neg": sc["clusters_neg"],
                "clusters_tie": sc["clusters_tie"],
                "cluster_median_diff": sc["cluster_median_diff"],
                "cluster_wilcoxon_p": sc["cluster_wilcoxon_p"],
                "boot_n_cross": sc["boot_n_cross"],
                "top_pos_clusters": top_pos,
                "top_neg_clusters": top_neg,
            }
            ha = _build_cluster_ap_histograms_from_npz(discovered[ka], c_site)
            hb = _build_cluster_ap_histograms_from_npz(discovered[kb], c_site)
            if ha is not None and hb is not None and ha[2] == hb[2]:
                pairs_out[pname]["hierarchical_pos_ap"] = _paired_pos_ap_hierarchical(
                    ha[0], ha[1], hb[0], hb[1], n_boot=n_boot, seed=seed, paired_seeds=True
                )

    t5_keys = [
        "ckpt_table5_dinov2_vs_prithvi6b_all",
        "ckpt_table5_dinov2_vs_prithvi_rgb_all",
        "ckpt_table5_dinov2_vs_probe_all",
        "ckpt_table5_dinov2_vs_prithvi6b_probe_all",
        "ckpt_table5_dinov2_vs_target_all",
        "ckpt_table5_prithvi_rgb_vs_prithvi6b_all",
    ]
    t5_present = [k for k in t5_keys if k in pairs_out]
    t5_holm = {}
    t5_ap_holm = {}
    if t5_present:
        p_raws = [float(pairs_out[k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"]) for k in t5_present]
        p_holms = holm_adjust_pure(p_raws)
        t5_holm = {k: {"p_cl_raw": pr, "p_cl_holm": ph} for k, pr, ph in zip(t5_present, p_raws, p_holms)}
        ap_present = [k for k in t5_present if "hierarchical_pos_ap" in pairs_out[k]]
        if ap_present:
            ap_raws = [float(pairs_out[k]["hierarchical_pos_ap"]["ap_p_two_sided"]) for k in ap_present]
            ap_holms = holm_adjust_pure(ap_raws)
            t5_ap_holm = {k: {"p_ap_raw": pr, "p_ap_holm": ph} for k, pr, ph in zip(ap_present, ap_raws, ap_holms)}

    # True N=3 replicate-averaged DINOv2-LoRA (avoids N=6 pseudo-replication across shared seeds {42, 7, 2024})
    rep_avg_n3_out: Dict[str, object] = {}
    if "orig_dinov2_lora_all_3s_final" in discovered and "ckpt_dinov2_lora_all_3s_final" in discovered:
        ia_orig, ua_orig, cl_ids_3 = _build_cluster_matrices_from_npz(discovered["orig_dinov2_lora_all_3s_final"], c_site)
        ia_ckpt, ua_ckpt, _ = _build_cluster_matrices_from_npz(discovered["ckpt_dinov2_lora_all_3s_final"], c_site)
        ia_avg = 0.5 * (ia_orig + ia_ckpt)
        ua_avg = 0.5 * (ua_orig + ua_ckpt)
        rep_pairs: Dict[str, dict] = {}
        for pname, kb in (
            ("rep3_table5_dinov2_vs_prithvi6b_all", "ckpt_prithvi_6b_lora_all_3s_final"),
            ("rep3_table5_dinov2_vs_prithvi_rgb_all", "ckpt_prithvi_rgb_lora_all_3s_final"),
            ("rep3_table5_dinov2_vs_probe_all", "ckpt_dinov2_probe_all_3s_final"),
            ("rep3_table5_dinov2_vs_prithvi6b_probe_all", "ckpt_prithvi_6b_probe_all_3s_final"),
            ("rep3_table5_dinov2_vs_target_all", "primary_unet_target_all_3s_final"),
        ):
            if kb in discovered:
                ib, ub, _ = _build_cluster_matrices_from_npz(discovered[kb], c_site)
                rep_pairs[pname] = _cluster_sign_and_bootstrap_stats(
                    ia_avg, ua_avg, ib, ub, n_boot=n_boot, seed=seed, paired_seeds=True
                )
        if "ckpt_prithvi_rgb_lora_all_3s_final" in discovered and "ckpt_prithvi_6b_lora_all_3s_final" in discovered:
            ia_p, ua_p, _ = _build_cluster_matrices_from_npz(discovered["ckpt_prithvi_rgb_lora_all_3s_final"], c_site)
            ib_p, ub_p, _ = _build_cluster_matrices_from_npz(discovered["ckpt_prithvi_6b_lora_all_3s_final"], c_site)
            rep_pairs["rep3_table5_prithvi_rgb_vs_prithvi6b_all"] = _cluster_sign_and_bootstrap_stats(
                ia_p, ua_p, ib_p, ub_p, n_boot=n_boot, seed=seed, paired_seeds=True
            )
        r3_keys = [k for k in rep_pairs.keys()]
        r3_holm = {}
        if r3_keys:
            r3_raws = [float(rep_pairs[k]["pooled_p_two_sided"]) for k in r3_keys]
            r3_holms = holm_adjust_pure(r3_raws)
            r3_holm = {k: {"p_cl_raw": pr, "p_cl_holm": ph} for k, pr, ph in zip(r3_keys, r3_raws, r3_holms)}
        seed_ious_avg = np.sum(ia_avg, axis=0) / np.maximum(1.0, np.sum(ua_avg, axis=0))
        rep_avg_n3_out = {
            "status": "ok",
            "n_true_seeds": 3,
            "n_replicates_per_seed": 2,
            "seed_order": [42, 7, 2024],
            "pos_iou_mean": float(np.mean(seed_ious_avg)),
            "pos_iou_sd": float(np.std(seed_ious_avg, ddof=1)),
            "paired_contrasts": rep_pairs,
            "table_v_rep3_holm": r3_holm,
        }

    s42_out: Dict[str, dict] = {}
    d42 = logs / "revision5_preds/table5_all_backfill/final_epoch/dinov2_lora_all_seed42.npz"
    if d42.is_file():
        for name, ref_p in (
            ("ckpt_s42_dinov2_vs_prithvi6b_hls", logs / "control_preds_ep30/final_epoch/prithvi_6b_lora_pretrain_hls_all_seed42.npz"),
            ("ckpt_s42_dinov2_vs_unet_source_target_welford", logs / "tta_preds/target_welford_base.npz"),
            ("ckpt_s42_dinov2_vs_unet_source_welford", logs / "tta_preds/source_welford_base.npz"),
        ):
            if not ref_p.is_file() and "prithvi_6b_lora" in ref_p.name:
                ref_p = logs / "site_preds/final_epoch" / ref_p.name
            if ref_p.is_file():
                s42_out[name] = summarize_paired_npz_groups([d42], [ref_p], cinfo)

    return {
        "status": "ok",
        "discovered_cohorts": {k: [str(p.relative_to(repo_root)) for p in v] for k, v in discovered.items()},
        "ckpt_dinov2_regional_summary": ckpt_sum["regional_summary"],
        "ckpt_dinov2_stratum_summary": ckpt_sum["stratum_summary"],
        "paired_contrasts": pairs_out,
        "table_v_ckpt_holm": t5_holm,
        "table_v_ckpt_pos_ap_holm": t5_ap_holm,
        "table_v_ckpt_single_seed42": s42_out,
        "pooled_n6_dinov2": pooled_n6_out,
        "replicate_averaged_n3_dinov2": rep_avg_n3_out,
    }


def run_lead_zerostep_and_mechanisms(
    repo_root: Path,
    manifest_path: str = "data/processed/chips/manifest.json",
    adjudication_lock: str = "data/splits/control_adjudication_v2.json",
    geo_path: str = "data/splits/test_curated_2022.geojson",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute paired 33-cluster CIs for lead zero-step/AdaBN/TENT & default-LR vs. zero-step contrasts,
    plus k/33 cluster sign counts & n_cross/2000 for Table VII mechanism rows."""
    man_p = repo_root / manifest_path
    lock_p = repo_root / adjudication_lock
    geo_p = repo_root / geo_path
    if not (man_p.is_file() and lock_p.is_file() and geo_p.is_file()):
        return {"status": "missing_benchmark_metadata"}

    cinfo = compute_test_spatial_cluster_map(geo_p, man_p)
    c_site = cinfo["cluster_by_site"]
    c_neg = cinfo["neg_cluster_by_chip"]
    logs = repo_root / "experiments/logs"
    seeds_3 = (42, 7, 2024)

    tta_dir = logs / "tta_preds"
    groups: Dict[str, List[Path]] = {}
    for stem in ("source_welford_base", "target_welford_base", "target_welford_adabn", "target_welford_tent", "source_welford_adabn", "source_welford_tent"):
        p = tta_dir / f"{stem}.npz"
        if p.is_file():
            groups[stem] = [p]

    # Protocol-matched fixed-final zero-shot DINOv2 Src (25.71% FPR@5); keep best_model separate for traceability
    dn_src_final = logs / "follow_up_preds/final_epoch/dinov2_lora_source_source_welford_all_seed42.npz"
    dn_src_best = logs / "follow_up_preds/dinov2_lora_source_source_welford_all_seed42.npz"
    if dn_src_final.is_file():
        groups["dinov2_source_zero_final_s42"] = [dn_src_final]
    if dn_src_best.is_file():
        groups["dinov2_source_zero_best_s42"] = [dn_src_best]

    multi_defs = {
        "source_ft_all_3s": (logs / "follow_up_preds/final_epoch", "unet_source_ft_resnet50_all_seed{seed}.npz"),
        "source_ft_5_3s": (logs / "control_site_preds/final_epoch", "unet_source_ft_resnet50_5_seed{seed}.npz"),
        "source_ft_20_3s": (logs / "control_site_preds/final_epoch", "unet_source_ft_resnet50_20_seed{seed}.npz"),
        "target_5_3s": (logs / "site_preds/final_epoch", "unet_target_resnet50_5_seed{seed}.npz"),
        "dinov2_src_init_5_3s": (logs / "follow_up_preds/final_epoch", "dinov2_lora_src_init_5_seed{seed}.npz"),
        "dinov2_src_init_all_3s": (logs / "follow_up_preds/final_epoch", "dinov2_lora_src_init_all_seed{seed}.npz"),
        "dinov2_scratch_5_3s": (logs / "site_preds/final_epoch", "dinov2_lora_5_seed{seed}.npz"),
        "dinov2_scratch_all_3s": (logs / "site_preds/final_epoch", "dinov2_lora_all_seed{seed}.npz"),
        "sft_rgb_all_3s": (logs / "revision5_preds/rgb_source_ft/final_epoch", "unet_source_ft_rgb_resnet50_all_seed{seed}.npz"),
        "sft_lr5e5_20_3s": (logs / "revision5_preds/low_lr_sft/final_epoch", "unet_source_ft_resnet50_20_seed{seed}.npz"),
        "dinov2_src_init_lr5e5_20_3s": (logs / "revision5_preds/low_lr_dinov2/final_epoch", "dinov2_lora_src_init_lr5e-05_20_seed{seed}.npz"),
    }
    for k, (bdir, pat) in multi_defs.items():
        found = _discover_group_npz(bdir, pat, seeds_3)
        if found:
            groups[k] = found

    def _run_pair(ka: str, kb: str) -> Optional[dict]:
        if ka not in groups or kb not in groups:
            return None
        ia, ua, _ = _build_cluster_matrices_from_npz(groups[ka], c_site)
        ib, ub, _ = _build_cluster_matrices_from_npz(groups[kb], c_site)
        hier = _cluster_sign_and_bootstrap_stats(
            ia, ua, ib, ub, n_boot=n_boot, seed=seed, paired_seeds=(ia.shape[1] == ib.shape[1])
        )
        f209 = _paired_fpr_unequal_seeds(groups[ka], groups[kb], c_neg, ("test_30042_chip0001",), n_boot=n_boot, seed=seed)
        f210 = _paired_fpr_unequal_seeds(groups[ka], groups[kb], c_neg, (), n_boot=n_boot, seed=seed)
        return {"hierarchical_clusters_x_seeds": hier, "cluster_aware_fpr_tests": {"clean_209": f209, "all_210": f210}}

    lead_specs = [
        ("src_tgtw_vs_srcw", "target_welford_base", "source_welford_base"),
        ("src_tgtw_adabn_vs_tgtw", "target_welford_adabn", "target_welford_base"),
        ("src_tgtw_tent_vs_tgtw", "target_welford_tent", "target_welford_base"),
        ("src_srcw_adabn_vs_srcw", "source_welford_adabn", "source_welford_base"),
        ("src_srcw_tent_vs_srcw", "source_welford_tent", "source_welford_base"),
        ("sft_all_vs_tgtw_zero", "source_ft_all_3s", "target_welford_base"),
        ("sft_5_vs_tgtw_zero", "source_ft_5_3s", "target_welford_base"),
        ("dinov2_src_init_all_vs_dinov2_src_zero_final", "dinov2_src_init_all_3s", "dinov2_source_zero_final_s42"),
        ("dinov2_src_init_all_vs_dinov2_src_zero_best", "dinov2_src_init_all_3s", "dinov2_source_zero_best_s42"),
    ]
    lead_out = {k: res for k, ka, kb in lead_specs if (res := _run_pair(ka, kb)) is not None}

    # Holm adjustment for Table IV normalization/TTA families (3-row TgtW family & 5-row full family)
    table_iv_holm: Dict[str, dict] = {}
    for fam_name, fam_keys in (
        ("family_3row_tgtw", ["src_tgtw_vs_srcw", "src_tgtw_adabn_vs_tgtw", "src_tgtw_tent_vs_tgtw"]),
        ("family_5row_all", ["src_tgtw_vs_srcw", "src_tgtw_adabn_vs_tgtw", "src_tgtw_tent_vs_tgtw", "src_srcw_adabn_vs_srcw", "src_srcw_tent_vs_srcw"]),
    ):
        present = [k for k in fam_keys if k in lead_out]
        if present:
            p_pool = [float(lead_out[k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"]) for k in present]
            p_cm = [float(lead_out[k]["hierarchical_clusters_x_seeds"]["cluster_mean_p_two_sided"]) for k in present]
            p_c209 = [float(lead_out[k]["cluster_aware_fpr_tests"]["clean_209"]["cluster_boot_p_two_sided"]) for k in present]
            table_iv_holm[fam_name] = {
                k: {
                    "pooled_p_raw": pp, "pooled_p_holm": pph,
                    "cluster_mean_p_raw": pc, "cluster_mean_p_holm": pch,
                    "clean209_p_raw": pf, "clean209_p_holm": pfh,
                }
                for k, pp, pph, pc, pch, pf, pfh in zip(
                    present, p_pool, holm_adjust_pure(p_pool), p_cm, holm_adjust_pure(p_cm), p_c209, holm_adjust_pure(p_c209)
                )
            }

    mech_specs = [
        ("final_sft_5_vs_target_5_3s", "source_ft_5_3s", "target_5_3s"),
        ("final_dinov2_src_init_5_vs_scratch_5_3s", "dinov2_src_init_5_3s", "dinov2_scratch_5_3s"),
        ("final_dinov2_src_init_all_vs_scratch_all_3s", "dinov2_src_init_all_3s", "dinov2_scratch_all_3s"),
        ("final_dinov2_src_init_all_vs_sft_all_3s", "dinov2_src_init_all_3s", "source_ft_all_3s"),
        ("final_sft_rgb_all_vs_sft_6b_all", "sft_rgb_all_3s", "source_ft_all_3s"),
        ("final_sft_lr5e5_vs_lr3e4_20", "sft_lr5e5_20_3s", "source_ft_20_3s"),
        ("final_dinov2_src_init_lr5e5_vs_sft_20_lr5e5", "dinov2_src_init_lr5e5_20_3s", "sft_lr5e5_20_3s"),
    ]
    mech_out = {k: res for k, ka, kb in mech_specs if (res := _run_pair(ka, kb)) is not None}

    return {
        "status": "ok" if (lead_out or mech_out) else "no_npz_found",
        "lead_zerostep_and_labels_contrasts": lead_out,
        "table_iv_holm": table_iv_holm,
        "table_vii_mechanism_sign_and_crossings": mech_out,
    }


def run_wetland_and_ep30_audits(
    repo_root: Path,
    manifest_path: str = "data/processed/chips/manifest.json",
    adjudication_lock: str = "data/splits/control_adjudication_v2.json",
    geo_path: str = "data/splits/test_curated_2022.geojson",
) -> Dict[str, object]:
    """Compute 12-ckpt / 7-ckpt Spearman rho, wetland test_10942 hard-negative FPR sensitivity,
    and 162-cluster 95% FPR CI for 10-seed 30-epoch 20-site DINOv2-LoRA."""
    drv_p = repo_root / "experiments/logs/drive_audit_report.json"
    man_p = repo_root / manifest_path
    lock_p = repo_root / adjudication_lock
    geo_p = repo_root / geo_path
    out: Dict[str, object] = {"status": "ok"}

    if drv_p.is_file():
        drv = json.loads(drv_p.read_text(encoding="utf-8"))
        models = (drv.get("poly54_uncurated_sensitivity") or {}).get("models") or {}
        if models:
            cur_all = [float(v["curated_39_pos_iou"]) for v in models.values()]
            unc_all = [float(v["uncurated_54_pos_iou"]) for v in models.values()]
            all113_keys = [k for k in models.keys() if "_all_" in k]
            cur_113 = [float(models[k]["curated_39_pos_iou"]) for k in all113_keys]
            unc_113 = [float(models[k]["uncurated_54_pos_iou"]) for k in all113_keys]

            wetland_fpr: Dict[str, dict] = {}
            for k, v in models.items():
                w_iou = float(v.get("excl_10942_wetland_iou", 0.0))
                w_flag = int(w_iou > 0.005)
                ref_rel = v.get("ref_npz")
                rec = {"excl_10942_wetland_iou": w_iou, "wetland_flagged_ge5px": bool(w_flag)}
                if ref_rel and (repo_root / ref_rel).is_file() and lock_p.is_file() and man_p.is_file():
                    bd = evaluate_npz_archive_breakdown(repo_root / ref_rel, lock_p, man_p)
                    a210 = bd["control_denominators"].get("all_210")
                    c209 = bd["control_denominators"].get("clean_209")
                    if a210 and c209:
                        rec["fpr5_all210"] = float(a210["fpr5"])
                        rec["fpr5_all211_with_wetland"] = float((a210["fp_count"] + w_flag) / (a210["n"] + 1))
                        rec["fpr5_clean209"] = float(c209["fpr5"])
                        rec["fpr5_clean210_with_wetland"] = float((c209["fp_count"] + w_flag) / (c209["n"] + 1))
                wetland_fpr[k] = rec

            out["poly54_rank_and_wetland_audit"] = {
                "n_total_checkpoints": len(models),
                "spearman_rho_all12": _spearman_rank_corr(cur_all, unc_all),
                "n_113site_checkpoints": len(all113_keys),
                "all113_checkpoint_keys": all113_keys,
                "spearman_rho_113site": _spearman_rank_corr(cur_113, unc_113),
                "wetland_hard_negative_fpr": wetland_fpr,
            }

    # 162-cluster 95% FPR CI for 10-seed 30-epoch 20-site DINOv2-LoRA
    if man_p.is_file() and geo_p.is_file():
        cinfo = compute_test_spatial_cluster_map(geo_p, man_p)
        c_neg = cinfo["neg_cluster_by_chip"]
        seeds_10 = (7, 42, 101, 202, 303, 404, 505, 606, 707, 2024)
        ep30_npzs = _discover_group_npz(
            repo_root / "experiments/logs/control_site_preds/final_epoch",
            "dinov2_lora_20_seed{seed}.npz",
            seeds_10,
        )
        if ep30_npzs:
            ep30_ci = {}
            for dk, excl in (("all_210", ()), ("clean_209", ("test_30042_chip0001",))):
                cids, mat = _collect_neg_flags_across_seeds(ep30_npzs, excluded_ids=excl)
                if cids:
                    ep30_ci[dk] = cluster_seed_fpr_bootstrap(mat, [c_neg[c] for c in cids], n_boot=3000, seed=42)
            out["dinov2_20_ep30_10s_cluster_fpr"] = {
                "n_seeds": len(ep30_npzs),
                "denominators": ep30_ci,
            }

    return out


def run_all_option2_audits(
    repo_root: str | Path = ".",
    output_path: str | Path = "experiments/logs/checkpointed_and_external_audits.json",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    root = Path(repo_root)
    report = {
        "checkpointed_dinov2_contrasts": run_option2_checkpointed_dinov2_contrasts(root, n_boot=n_boot, seed=seed),
        "external_ex_tzsam_57011": run_option2_external_ex_glasshouse(root, n_boot=n_boot, seed=seed),
        "lead_zerostep_and_mechanisms": run_lead_zerostep_and_mechanisms(root, n_boot=n_boot, seed=seed),
        "wetland_and_ep30_audits": run_wetland_and_ep30_audits(root),
    }
    out_p = root / output_path if not Path(output_path).is_absolute() else Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-GPU read-only CPU audits on Drive .npz archives.")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--output", type=str, default="experiments/logs/checkpointed_and_external_audits.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rep = run_all_option2_audits(
        repo_root=args.repo_root,
        output_path=args.output,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    ck = rep["checkpointed_dinov2_contrasts"]
    print("Checkpointed DINOv2 (N=3) status:", ck.get("status"))
    print("Pooled N=6 DINOv2 status:", (ck.get("pooled_n6_dinov2") or {}).get("status", "n/a"))
    print("External ex-tzsam_57011 status:", rep["external_ex_tzsam_57011"].get("status"))
    print("Lead zero-step & mechanisms status:", rep["lead_zerostep_and_mechanisms"].get("status"))
    print("Wetland & ep30 audits status:", rep["wetland_and_ep30_audits"].get("status"))
    print("Wrote:", args.output)


if __name__ == "__main__":
    main()

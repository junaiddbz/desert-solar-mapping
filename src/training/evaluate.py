"""
src/training/evaluate.py
========================
Evaluation metrics for binary segmentation with bootstrap confidence intervals.

Public API
----------
compute_iou(y_true, y_pred) -> float
compute_f1(y_true, y_pred) -> float
compute_metrics(y_true, y_pred) -> dict
site_bootstrap_iou(y_true_by_site, y_pred_by_site, n_boot, ci, seed) -> tuple
report_results(metrics, ci)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

CHIP_AREA_KM2 = 6.5536  # 256 x 256 pixels at 10 m resolution = 2.56 km x 2.56 km
PX_AREA_HA = 0.01       # 10 m x 10 m = 100 m^2 = 0.01 ha


# ---------------------------------------------------------------------------
# Core metric functions
# ---------------------------------------------------------------------------

def compute_iou(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute binary Intersection-over-Union (Jaccard index).

    Both arrays are flattened and binarised (> 0.5) before computation.

    Parameters
    ----------
    y_true:
        Ground-truth mask, any shape.  Values interpreted as binary (0 / 1).
    y_pred:
        Predicted mask, same shape as ``y_true``.  Probabilities or logits
        above 0.5 are treated as positive.

    Returns
    -------
    float
        IoU in [0, 1].  Returns 0.0 when both masks are empty (no positive
        pixels in truth *or* prediction).
    """
    t = (y_true.ravel() > 0.5).astype(np.bool_)
    p = (y_pred.ravel() > 0.5).astype(np.bool_)

    intersection = np.logical_and(t, p).sum()
    union = np.logical_or(t, p).sum()

    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def compute_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute binary F1 / Dice score.

    Parameters
    ----------
    y_true:
        Ground-truth mask, any shape.
    y_pred:
        Predicted mask, same shape.

    Returns
    -------
    float
        F1 in [0, 1].  Returns 0.0 when precision + recall == 0.
    """
    t = (y_true.ravel() > 0.5).astype(np.bool_)
    p = (y_pred.ravel() > 0.5).astype(np.bool_)

    tp = np.logical_and(t, p).sum()
    fp = np.logical_and(~t, p).sum()
    fn = np.logical_and(t, ~p).sum()

    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return float(2 * tp) / float(denom)


def _precision_recall(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[float, float]:
    """Return (precision, recall) for binary masks."""
    t = (y_true.ravel() > 0.5).astype(np.bool_)
    p = (y_pred.ravel() > 0.5).astype(np.bool_)

    tp = np.logical_and(t, p).sum()
    fp = np.logical_and(~t, p).sum()
    fn = np.logical_and(t, ~p).sum()

    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute IoU, F1, precision, and recall for binary segmentation.

    Parameters
    ----------
    y_true:
        Ground-truth mask, any shape.
    y_pred:
        Predicted mask, same shape.

    Returns
    -------
    dict
        ``{"iou": float, "f1": float, "precision": float, "recall": float}``
    """
    iou = compute_iou(y_true, y_pred)
    f1 = compute_f1(y_true, y_pred)
    precision, recall = _precision_recall(y_true, y_pred)
    return {"iou": iou, "f1": f1, "precision": precision, "recall": recall}


def compute_pixel_ap(
    records: List[dict],
    n_bins: int = 4096,
    positive_chips_only: bool = False,
) -> Optional[float]:
    """Compute exact-binned pixel Average Precision (PR-AUC) from ``y_true`` and ``y_prob``."""
    sub = [r for r in records if (not positive_chips_only or bool(r.get("is_positive", True)))]
    if not sub or not all("y_prob" in r and r["y_prob"] is not None for r in sub):
        return None
    pos_hist = np.zeros(n_bins + 1, dtype=np.int64)
    neg_hist = np.zeros(n_bins + 1, dtype=np.int64)
    for r in sub:
        yt = (np.asarray(r["y_true"]).ravel() > 0.5)
        yp = np.clip(np.asarray(r["y_prob"], dtype=np.float32).ravel(), 0.0, 1.0)
        bins = np.clip((yp * n_bins).astype(np.int64), 0, n_bins)
        pos_hist += np.bincount(bins[yt], minlength=n_bins + 1)
        neg_hist += np.bincount(bins[~yt], minlength=n_bins + 1)
    total_pos = int(pos_hist.sum())
    if total_pos == 0:
        return None
    tp_cum = np.cumsum(pos_hist[::-1], dtype=np.float64)
    fp_cum = np.cumsum(neg_hist[::-1], dtype=np.float64)
    rec = tp_cum / float(total_pos)
    denom = tp_cum + fp_cum
    prec = np.where(denom > 0.0, tp_cum / np.maximum(denom, 1.0), 1.0)
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def calibrate_best_threshold(
    val_records: List[dict],
    thresholds: Optional[List[float]] = None,
) -> Tuple[float, float]:
    """Select probability threshold maximizing validation pooled IoU across chips."""
    if not val_records or not all("y_prob" in r and r["y_prob"] is not None for r in val_records):
        return 0.5, 0.0
    grid = thresholds or [round(0.10 + 0.05 * i, 2) for i in range(17)]
    yt_all = [np.asarray(r["y_true"]).ravel() > 0.5 for r in val_records]
    yp_all = [np.asarray(r["y_prob"], dtype=np.float32).ravel() for r in val_records]
    best_th = 0.5
    best_iou = -1.0
    for th in grid:
        inter = union = 0
        for yt, yp in zip(yt_all, yp_all):
            pr = yp > th
            inter += int(np.logical_and(yt, pr).sum())
            union += int(np.logical_or(yt, pr).sum())
        iou = float(inter / union) if union > 0 else 0.0
        if iou > best_iou or (abs(iou - best_iou) < 1e-12 and abs(th - 0.5) < abs(best_th - 0.5)):
            best_iou = iou
            best_th = float(th)
    return float(best_th), float(best_iou)


def evaluate_at_threshold(
    test_records: List[dict],
    threshold: float = 0.5,
    min_fp_pixels: int = 5,
) -> Dict[str, Optional[float]]:
    """Evaluate pooled positive IoU and negative FPR at an explicit probability threshold."""
    pos = [r for r in test_records if bool(r.get("is_positive", True))]
    neg = [r for r in test_records if not bool(r.get("is_positive", True))]
    if not pos or not all("y_prob" in r and r["y_prob"] is not None for r in pos):
        return {"threshold": float(threshold), "test_point_iou": None, "neg_chip_fp_rate": None}
    inter = union = 0
    for r in pos:
        yt = np.asarray(r["y_true"]).ravel() > 0.5
        pr = np.asarray(r["y_prob"], dtype=np.float32).ravel() > threshold
        inter += int(np.logical_and(yt, pr).sum())
        union += int(np.logical_or(yt, pr).sum())
    iou = float(inter / union) if union > 0 else 0.0
    fpr = None
    if neg and all("y_prob" in r and r["y_prob"] is not None for r in neg):
        fp_cnt = sum(
            1 for r in neg if int((np.asarray(r["y_prob"], dtype=np.float32).ravel() > threshold).sum()) >= min_fp_pixels
        )
        fpr = float(fp_cnt / len(neg))
    return {"threshold": float(threshold), "test_point_iou": iou, "neg_chip_fp_rate": fpr}


def tost_paired_equivalence(diffs: List[float] | np.ndarray, margin: float = 0.05) -> Dict[str, object]:
    """Two One-Sided Tests (TOST) for paired metric equivalence within [-margin, +margin]."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return {"n": n, "margin": float(margin), "p_tost": 1.0, "equivalent": False}
    from scipy import stats

    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1))
    se_d = sd_d / float(np.sqrt(n))
    df = n - 1
    if se_d < 1e-12:
        eq = abs(mean_d) < margin
        return {
            "n": n, "margin": float(margin), "mean_diff": mean_d, "sd_diff": sd_d,
            "ci_90_lower": mean_d, "ci_90_upper": mean_d,
            "p_tost": 0.0 if eq else 1.0, "equivalent": bool(eq),
        }
    t_low = (mean_d - (-margin)) / se_d
    t_high = (margin - mean_d) / se_d
    p_low = float(1.0 - stats.t.cdf(t_low, df=df))
    p_high = float(1.0 - stats.t.cdf(t_high, df=df))
    p_tost = max(p_low, p_high)
    t_crit_90 = float(stats.t.ppf(0.95, df=df))
    return {
        "n": n,
        "margin": float(margin),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci_90_lower": float(mean_d - t_crit_90 * se_d),
        "ci_90_upper": float(mean_d + t_crit_90 * se_d),
        "p_lower": p_low,
        "p_upper": p_high,
        "p_tost": float(p_tost),
        "equivalent": bool(p_tost < 0.05),
    }


def _binary_dilate_1px(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Dilate a 2D binary mask by `iterations` pixels (8-connected) with pure-NumPy fallback."""
    arr = (mask > 0.5).astype(np.bool_)
    if iterations <= 0:
        return arr
    try:
        from scipy.ndimage import binary_dilation

        struct = np.ones((3, 3), dtype=np.bool_)
        return binary_dilation(arr, structure=struct, iterations=iterations)
    except ImportError:
        out = arr.copy()
        for _ in range(iterations):
            padded = np.pad(out, 1, mode="constant", constant_values=False)
            acc = np.zeros_like(out)
            for dy in range(3):
                for dx in range(3):
                    acc |= padded[dy:dy + out.shape[0], dx:dx + out.shape[1]]
            out = acc
        return out


def _binary_erode_1px(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Erode a 2D binary mask by `iterations` pixels (8-connected) with pure-NumPy fallback."""
    arr = (mask > 0.5).astype(np.bool_)
    if iterations <= 0:
        return arr
    try:
        from scipy.ndimage import binary_erosion

        struct = np.ones((3, 3), dtype=np.bool_)
        return binary_erosion(arr, structure=struct, iterations=iterations)
    except ImportError:
        out = arr.copy()
        for _ in range(iterations):
            padded = np.pad(out, 1, mode="constant", constant_values=False)
            acc = np.ones_like(out)
            for dy in range(3):
                for dx in range(3):
                    acc &= padded[dy:dy + out.shape[0], dx:dx + out.shape[1]]
            out = acc
        return out


def compute_boundary_tolerant_iou(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tolerance_px: int = 1,
) -> float:
    """Compute IoU allowing a spatial boundary tolerance of `tolerance_px` pixels."""
    t = (y_true > 0.5)
    p = (y_pred > 0.5)
    if t.ndim != 2 or p.ndim != 2:
        t = t.squeeze()
        p = p.squeeze()
    t_dil = _binary_dilate_1px(t, iterations=tolerance_px)
    p_dil = _binary_dilate_1px(p, iterations=tolerance_px)
    tp_relaxed = np.logical_and(p, t_dil).sum() + np.logical_and(t, p_dil).sum()
    tp_exact = np.logical_and(t, p).sum()
    # Symmetric boundary-relaxed intersection bounded by union
    inter = min(float(np.logical_or(t, p).sum()), 0.5 * float(tp_relaxed))
    union = float(np.logical_or(t, p).sum())
    if union == 0:
        return 0.0
    return max(float(tp_exact) / union, inter / union)


def boundary_quantization_sensitivity(mask: np.ndarray, radius_px: int = 1) -> Dict[str, float]:
    """Measure ground-truth mask sensitivity to +/- `radius_px` morphological shifts."""
    m = (mask.squeeze() > 0.5)
    eroded = _binary_erode_1px(m, iterations=radius_px)
    dilated = _binary_dilate_1px(m, iterations=radius_px)
    n_pos = int(m.sum())
    return {
        "n_positive_pixels": n_pos,
        "iou_vs_eroded": compute_iou(m, eroded),
        "iou_vs_dilated": compute_iou(m, dilated),
        "eroded_retention_frac": float(eroded.sum()) / float(n_pos) if n_pos > 0 else 0.0,
        "dilated_expansion_ratio": float(dilated.sum()) / float(n_pos) if n_pos > 0 else 0.0,
    }


def _pooled_boundary_tolerant_iou(chip_records: List[dict], tolerance_px: int = 1) -> float:
    """Compute pooled boundary-tolerant IoU across 2D chip masks."""
    if not chip_records:
        return 0.0
    total_inter = 0.0
    total_union = 0.0
    for rec in chip_records:
        t = rec["y_true"].squeeze() > 0.5
        p = rec["y_pred"].squeeze() > 0.5
        t_dil = _binary_dilate_1px(t, iterations=tolerance_px)
        p_dil = _binary_dilate_1px(p, iterations=tolerance_px)
        tp_rel = 0.5 * float(np.logical_and(p, t_dil).sum() + np.logical_and(t, p_dil).sum())
        tp_exact = float(np.logical_and(t, p).sum())
        union = float(np.logical_or(t, p).sum())
        total_inter += min(union, max(tp_exact, tp_rel))
        total_union += union
    return float(total_inter / total_union) if total_union > 0 else 0.0


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    """Return 95% Wilson binomial confidence interval [lo, hi] for k successes out of n."""
    if n <= 0:
        return None
    import math
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _roc_pr_from_scores(yt: np.ndarray, ys: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Tie-safe pure-NumPy chip ROC-AUC and PR-AUC via distinct threshold aggregation."""
    if yt.size == 0 or np.all(yt == 0) or np.all(yt == 1):
        return None, None
    order = np.argsort(-ys, kind="mergesort")
    ys_sorted = ys[order]
    y_sorted = yt[order]
    distinct_idx = np.r_[np.where(np.diff(ys_sorted))[0], y_sorted.size - 1]
    tps = np.cumsum(y_sorted, dtype=np.float64)[distinct_idx]
    fps = (1 + distinct_idx) - tps
    n_pos = float(tps[-1])
    n_neg = float(fps[-1])
    if n_pos <= 0 or n_neg <= 0:
        return None, None
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    roc_auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    precisions = tps / np.maximum(1.0, tps + fps)
    recalls = np.r_[0.0, tps / n_pos]
    pr_auc = float(np.sum(np.diff(recalls) * precisions))
    return roc_auc, pr_auc


def _compute_roc_pr_auc(y_true_bin: List[int], y_score: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Compute chip-level ROC-AUC and PR-AUC with tie-safe pure-NumPy fallbacks."""
    yt = np.asarray(y_true_bin, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.size == 0 or np.all(yt == 0) or np.all(yt == 1):
        return None, None
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        return float(roc_auc_score(yt, ys)), float(average_precision_score(yt, ys))
    except Exception:
        return _roc_pr_from_scores(yt, ys)


def mcnemar_control_comparison(
    flags_a: np.ndarray,
    flags_b: np.ndarray,
) -> Dict[str, object]:
    """Paired McNemar test comparing binary false-positive indicators over identical controls.

    Uses exact two-sided binomial tail probability on discordant pairs (n10 vs. n01)
    alongside Edwards continuity-corrected chi-square statistic.
    """
    import math

    a = np.asarray(flags_a, dtype=bool).ravel()
    b = np.asarray(flags_b, dtype=bool).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError("flags_a and flags_b must be non-empty 1D arrays of equal length.")

    n = int(a.size)
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))  # A flagged FP, B clean
    n01 = int(np.sum(~a & b))  # A clean, B flagged FP
    n00 = int(np.sum(~a & ~b))
    n_disc = n10 + n01
    if n_disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        k_min = min(n10, n01)
        tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc)
        p_exact = min(1.0, float(2.0 * tail))
        chi2_cc = float((max(0, abs(n10 - n01) - 1) ** 2) / n_disc)

    return {
        "n_controls": n,
        "n_both_fp": n11,
        "n_a_only_fp": n10,
        "n_b_only_fp": n01,
        "n_both_clean": n00,
        "n_discordant": n_disc,
        "fpr_a": float(np.mean(a)),
        "fpr_b": float(np.mean(b)),
        "fpr_diff": float(np.mean(a) - np.mean(b)),
        "p_value_exact": p_exact,
        "chi2_cc": chi2_cc,
    }


def evaluate_test_suite(
    chip_records: List[dict],
    n_boot: int = 1000,
    ci: float = 95.0,
    seed: int = 42,
    min_fp_pixels: int = 5,
    fp_floors: Tuple[int, ...] = (5, 50, 500),
) -> dict:
    """Comprehensive evaluation separating positive candidate segmentation from negative controls.

    Each item in ``chip_records`` must contain:
      - ``site_id`` (str), ``region`` (str), ``stratum`` (str), ``is_positive`` (bool)
      - ``y_true`` (2D bool/uint8), ``y_pred`` (2D bool/uint8)
      - optional ``y_prob`` (2D float probabilities in [0, 1])
    """

    pos_records = [r for r in chip_records if bool(r.get("is_positive", True))]
    neg_records = [r for r in chip_records if not bool(r.get("is_positive", True))]

    # Primary positive candidate site aggregation
    eval_pos = pos_records if pos_records else chip_records
    pos_true_by_site: Dict[str, list] = {}
    pos_pred_by_site: Dict[str, list] = {}
    region_true_by_site: Dict[str, Dict[str, list]] = {}
    region_pred_by_site: Dict[str, Dict[str, list]] = {}

    for r in eval_pos:
        sid = str(r["site_id"])
        reg = str(r.get("region", "unknown"))
        yt = (r["y_true"].squeeze() > 0.5)
        yp = (r["y_pred"].squeeze() > 0.5)
        pos_true_by_site.setdefault(sid, []).append(yt.ravel())
        pos_pred_by_site.setdefault(sid, []).append(yp.ravel())
        region_true_by_site.setdefault(reg, {}).setdefault(sid, []).append(yt.ravel())
        region_pred_by_site.setdefault(reg, {}).setdefault(sid, []).append(yp.ravel())

    s_true = {s: np.concatenate(v) for s, v in pos_true_by_site.items()}
    s_pred = {s: np.concatenate(v) for s, v in pos_pred_by_site.items()}
    boot_res = site_bootstrap_iou(s_true, s_pred, n_boot=n_boot, ci=ci, seed=seed) if s_true else SiteBootstrapResult(0.0, 0.0, 0.0, 0.0)
    point_iou = float(getattr(boot_res, "point_iou", boot_res[0]))

    # Per-region test IoU + BCa CI
    by_region = {}
    for reg, r_true_map in sorted(region_true_by_site.items()):
        rt = {s: np.concatenate(v) for s, v in r_true_map.items()}
        rp = {s: np.concatenate(v) for s, v in region_pred_by_site[reg].items()}
        rb = site_bootstrap_iou(rt, rp, n_boot=n_boot, ci=ci, seed=seed)
        n_reg_chips = sum(1 for r in eval_pos if str(r.get("region", "unknown")) == reg)
        by_region[reg] = {
            "n_sites": len(rt),
            "n_chips": n_reg_chips,
            "point_iou": float(getattr(rb, "point_iou", rb[0])),
            "boot_mean_iou": float(rb[0]),
            "ci_lower": float(rb[1]),
            "ci_upper": float(rb[2]),
        }

    # Per-site IoU summary alongside pooled empirical IoU
    per_site_ious = [compute_iou(s_true[sid], s_pred[sid]) for sid in sorted(s_true.keys())]
    test_site_mean_iou = float(np.mean(per_site_ious)) if per_site_ious else 0.0
    test_site_median_iou = float(np.median(per_site_ious)) if per_site_ious else 0.0
    test_site_iqr_iou = float(np.percentile(per_site_ious, 75) - np.percentile(per_site_ious, 25)) if per_site_ious else 0.0

    # Footprint area error across positive sites (in hectares)
    site_area_abs_errs = []
    site_area_rel_errs = []
    total_true_ha = 0.0
    total_pred_ha = 0.0
    for sid in s_true:
        true_ha = float(s_true[sid].sum()) * PX_AREA_HA
        pred_ha = float(s_pred[sid].sum()) * PX_AREA_HA
        total_true_ha += true_ha
        total_pred_ha += pred_ha
        err_ha = abs(pred_ha - true_ha)
        site_area_abs_errs.append(err_ha)
        if true_ha > 0:
            site_area_rel_errs.append(err_ha / true_ha)

    # All-test pooled IoU (inclusive of negatives)
    if chip_records:
        all_t = np.concatenate([(r["y_true"].squeeze() > 0.5).ravel() for r in chip_records])
        all_p = np.concatenate([(r["y_pred"].squeeze() > 0.5).ravel() for r in chip_records])
        all_pooled_iou = compute_iou(all_t, all_p)
    else:
        all_pooled_iou = 0.0

    # Negative-control false-alarm metrics
    n_neg = len(neg_records)
    neg_fp_count = 0
    neg_total_fp_pixels = 0
    neg_by_stratum: Dict[str, dict] = {}
    flagged_neg_chips = []
    for r in neg_records:
        yp = (r["y_pred"].squeeze() > 0.5)
        pred_px = int(yp.sum())
        neg_total_fp_pixels += pred_px
        is_fp = pred_px >= min_fp_pixels
        if is_fp:
            neg_fp_count += 1
            score_val = (
                float(np.sort(np.asarray(r["y_prob"]).ravel())[-min_fp_pixels:].mean())
                if ("y_prob" in r and r["y_prob"] is not None)
                else float(pred_px > 0)
            )
            flagged_neg_chips.append({
                "chip_id": str(r.get("chip_id", r.get("site_id", "unknown"))),
                "region": str(r.get("region", "unknown")),
                "stratum": str(r.get("stratum", "unknown")),
                "pred_pixels": pred_px,
                "top_k_score": score_val,
            })
        strat = str(r.get("stratum", "unknown"))
        srec = neg_by_stratum.setdefault(strat, {"n_chips": 0, "n_fp_chips": 0})
        srec["n_chips"] += 1
        if is_fp:
            srec["n_fp_chips"] += 1
    flagged_neg_chips.sort(key=lambda item: item["pred_pixels"], reverse=True)

    for strat, srec in neg_by_stratum.items():
        n_c = srec["n_chips"]
        srec["fp_rate"] = float(srec["n_fp_chips"] / n_c) if n_c > 0 else 0.0
        srec["fp_per_100km2"] = float(srec["n_fp_chips"] / (n_c * CHIP_AREA_KM2) * 100.0) if n_c > 0 else 0.0

    neg_fp_rate = float(neg_fp_count / n_neg) if n_neg > 0 else None
    neg_fp_per_100km2 = float(neg_fp_count / (n_neg * CHIP_AREA_KM2) * 100.0) if n_neg > 0 else None
    neg_fp_area_ha = float(neg_total_fp_pixels * 0.01) if n_neg > 0 else None
    neg_fp_area_ha_per_100km2 = (
        float((neg_total_fp_pixels * 0.01) / (n_neg * CHIP_AREA_KM2) * 100.0) if n_neg > 0 else None
    )
    neg_fp_wilson_ci = _wilson_ci(neg_fp_count, n_neg)

    neg_fp_by_floor: Dict[str, dict] = {}
    if n_neg > 0:
        for floor_px in fp_floors:
            k_floor = sum(1 for r in neg_records if int((r["y_pred"].squeeze() > 0.5).sum()) >= int(floor_px))
            neg_fp_by_floor[str(int(floor_px))] = {
                "min_fp_pixels": int(floor_px),
                "neg_chip_fp_count": int(k_floor),
                "neg_chip_fp_rate": float(k_floor / n_neg),
                "neg_chip_fp_wilson_ci": _wilson_ci(k_floor, n_neg),
                "neg_fp_per_100km2": float(k_floor / (n_neg * CHIP_AREA_KM2) * 100.0),
            }

    # Combined chip-presence detection F1, ROC-AUC, and PR-AUC across all test chips
    chip_tp = sum(1 for r in pos_records if int((r["y_pred"].squeeze() > 0.5).sum()) >= min_fp_pixels)
    chip_fn = len(pos_records) - chip_tp
    chip_fp = neg_fp_count
    c_prec = float(chip_tp / (chip_tp + chip_fp)) if (chip_tp + chip_fp) > 0 else 0.0
    c_rec = float(chip_tp / (chip_tp + chip_fn)) if (chip_tp + chip_fn) > 0 else 0.0
    c_f1 = float(2 * c_prec * c_rec / (c_prec + c_rec)) if (c_prec + c_rec) > 0 else 0.0

    chip_roc_auc = None
    chip_pr_auc = None
    chip_area_roc_auc = None
    chip_area_pr_auc = None
    if pos_records and neg_records:
        y_chip_true = [1 if bool(r.get("is_positive", True)) else 0 for r in chip_records]
        area_scores = [float(int((r["y_pred"].squeeze() > 0.5).sum())) for r in chip_records]
        chip_area_roc_auc, chip_area_pr_auc = _compute_roc_pr_auc(y_chip_true, area_scores)
        if all("y_prob" in r and r["y_prob"] is not None for r in chip_records):
            # Top-k pixel mean score reduces isolated 1-pixel outlier sensitivity
            y_chip_score = [
                float(np.sort(np.asarray(r["y_prob"]).ravel())[-min_fp_pixels:].mean())
                for r in chip_records
            ]
            chip_roc_auc, chip_pr_auc = _compute_roc_pr_auc(y_chip_true, y_chip_score)

    test_pixel_ap = compute_pixel_ap(chip_records, positive_chips_only=True) if pos_records else None
    all_pixel_ap = compute_pixel_ap(chip_records, positive_chips_only=False) if chip_records else None
    barren_strata = {"quartz_sand_dunes", "rocky_hamada", "salt_flats_sabkha"}
    barren_tot = sum(v["n_chips"] for k, v in neg_by_stratum.items() if k in barren_strata)
    barren_fp = sum(v["n_fp_chips"] for k, v in neg_by_stratum.items() if k in barren_strata)
    anthropic_tot = sum(v["n_chips"] for k, v in neg_by_stratum.items() if k not in barren_strata)
    anthropic_fp = sum(v["n_fp_chips"] for k, v in neg_by_stratum.items() if k not in barren_strata)
    neg_fp_rate_pure_barren = float(barren_fp / barren_tot) if barren_tot > 0 else None
    neg_fp_rate_anthropic = float(anthropic_fp / anthropic_tot) if anthropic_tot > 0 else None

    return {
        "n_test_positive_sites": len(s_true),
        "n_test_positive_chips": len(pos_records),
        "n_test_negative_chips": n_neg,
        "test_point_iou": point_iou,
        "test_boot_mean_iou": float(boot_res[0]),
        "test_mean_iou": point_iou,
        "test_ci_lower": float(boot_res[1]),
        "test_ci_upper": float(boot_res[2]),
        "test_site_mean_iou": test_site_mean_iou,
        "test_site_median_iou": test_site_median_iou,
        "test_site_iqr_iou": test_site_iqr_iou,
        "test_iou_1px": _pooled_boundary_tolerant_iou(eval_pos, tolerance_px=1),
        "test_all_pooled_iou": float(all_pooled_iou),
        "test_pixel_ap": test_pixel_ap,
        "test_all_pixel_ap": all_pixel_ap,
        "test_by_region": by_region,
        "footprint_area_mae_ha": float(np.mean(site_area_abs_errs)) if site_area_abs_errs else 0.0,
        "footprint_area_median_rel_err": float(np.median(site_area_rel_errs)) if site_area_rel_errs else 0.0,
        "footprint_total_true_ha": float(total_true_ha),
        "footprint_total_pred_ha": float(total_pred_ha),
        "neg_min_fp_pixels": int(min_fp_pixels),
        "neg_chip_fp_count": int(neg_fp_count),
        "neg_chip_fp_rate": neg_fp_rate,
        "neg_fp_rate_pure_barren": neg_fp_rate_pure_barren,
        "neg_fp_rate_anthropic": neg_fp_rate_anthropic,
        "neg_chip_fp_wilson_ci": neg_fp_wilson_ci,
        "neg_fp_per_100km2": neg_fp_per_100km2,
        "neg_total_fp_pixels": int(neg_total_fp_pixels),
        "neg_fp_area_ha": neg_fp_area_ha,
        "neg_fp_area_ha_per_100km2": neg_fp_area_ha_per_100km2,
        "neg_fp_by_floor": neg_fp_by_floor,
        "neg_fp_by_stratum": neg_by_stratum,
        "flagged_neg_chips": flagged_neg_chips,
        "chip_presence_precision": c_prec,
        "chip_presence_recall": c_rec,
        "chip_presence_f1": c_f1,
        "chip_presence_roc_auc": chip_roc_auc,
        "chip_presence_pr_auc": chip_pr_auc,
        "chip_area_roc_auc": chip_area_roc_auc,
        "chip_area_pr_auc": chip_area_pr_auc,
    }


def extract_final_epoch_metrics(
    last_eval: dict,
    epoch: int,
    val_iou: float,
    val_iou_key: str,
    fin_cal_th: float,
    fin_cal_test: dict,
) -> dict:
    """Build complete fixed-final evaluation payload matching best-val field coverage."""
    return {
        "epoch": int(epoch),
        val_iou_key: float(val_iou),
        "test_point_iou": last_eval["test_point_iou"],
        "test_pixel_ap": last_eval["test_pixel_ap"],
        "test_ci_lower": last_eval["test_ci_lower"],
        "test_ci_upper": last_eval["test_ci_upper"],
        "test_site_mean_iou": last_eval["test_site_mean_iou"],
        "test_site_median_iou": last_eval["test_site_median_iou"],
        "test_iou_1px": last_eval["test_iou_1px"],
        "test_all_pooled_iou": last_eval["test_all_pooled_iou"],
        "test_all_pixel_ap": last_eval["test_all_pixel_ap"],
        "test_by_region": last_eval["test_by_region"],
        "footprint_area_mae_ha": last_eval["footprint_area_mae_ha"],
        "footprint_area_median_rel_err": last_eval["footprint_area_median_rel_err"],
        "footprint_total_true_ha": last_eval["footprint_total_true_ha"],
        "footprint_total_pred_ha": last_eval["footprint_total_pred_ha"],
        "neg_chip_fp_rate": last_eval["neg_chip_fp_rate"],
        "neg_chip_fp_count": last_eval["neg_chip_fp_count"],
        "neg_chip_fp_wilson_ci": last_eval["neg_chip_fp_wilson_ci"],
        "neg_fp_per_100km2": last_eval["neg_fp_per_100km2"],
        "neg_total_fp_pixels": last_eval["neg_total_fp_pixels"],
        "neg_fp_area_ha": last_eval["neg_fp_area_ha"],
        "neg_fp_area_ha_per_100km2": last_eval["neg_fp_area_ha_per_100km2"],
        "neg_fp_rate_pure_barren": last_eval["neg_fp_rate_pure_barren"],
        "neg_fp_rate_anthropic": last_eval["neg_fp_rate_anthropic"],
        "neg_fp_by_floor": last_eval["neg_fp_by_floor"],
        "neg_fp_by_stratum": last_eval["neg_fp_by_stratum"],
        "flagged_neg_chips": last_eval["flagged_neg_chips"],
        "chip_presence_precision": last_eval["chip_presence_precision"],
        "chip_presence_recall": last_eval["chip_presence_recall"],
        "chip_presence_f1": last_eval["chip_presence_f1"],
        "chip_presence_roc_auc": last_eval["chip_presence_roc_auc"],
        "chip_presence_pr_auc": last_eval["chip_presence_pr_auc"],
        "chip_area_roc_auc": last_eval["chip_area_roc_auc"],
        "chip_area_pr_auc": last_eval["chip_area_pr_auc"],
        "best_val_threshold": fin_cal_th,
        "test_iou_at_val_threshold": fin_cal_test["test_point_iou"],
        "neg_fpr5_at_val_threshold": fin_cal_test["neg_chip_fp_rate"],
    }


def _bca_params(
    boot_arr: np.ndarray,
    point_est: float,
    jack_arr: np.ndarray,
) -> Optional[Tuple[float, float]]:
    """Compute BCa bias-correction (z0) and jackknife acceleration (a), or None for percentile fallback."""
    n_boot = len(boot_arr)
    if len(jack_arr) < 3 or n_boot < 1 or np.all(boot_arr == boot_arr[0]):
        return None
    prop_less = min(max(float(np.mean(boot_arr < point_est)), 0.5 / n_boot), 1.0 - 0.5 / n_boot)
    z0 = _norm_ppf(prop_less)

    mean_jack = float(np.mean(jack_arr))
    diffs = mean_jack - jack_arr
    sum_diffs2 = float(np.sum(diffs ** 2))
    sum_diffs3 = float(np.sum(diffs ** 3))
    a = sum_diffs3 / (6.0 * (sum_diffs2 ** 1.5)) if sum_diffs2 > 1e-12 else 0.0
    return z0, a


def _bca_interval(
    boot_arr: np.ndarray,
    point_est: float,
    jack_arr: np.ndarray,
    ci: float = 95.0,
) -> Tuple[float, float, str]:
    """Compute BCa (or fallback percentile) bootstrap bounds from replicate and jackknife arrays."""
    alpha_nominal = (100.0 - ci) / 200.0
    n_boot = len(boot_arr)
    params = _bca_params(boot_arr, point_est, jack_arr)
    if params is None:
        return (
            float(np.percentile(boot_arr, 100.0 * alpha_nominal)),
            float(np.percentile(boot_arr, 100.0 * (1.0 - alpha_nominal))),
            "percentile",
        )

    z0, a = params
    z_alpha = _norm_ppf(alpha_nominal)
    z_1_alpha = _norm_ppf(1.0 - alpha_nominal)
    denom1 = 1.0 - a * (z0 + z_alpha)
    denom2 = 1.0 - a * (z0 + z_1_alpha)
    if abs(denom1) < 1e-6 or abs(denom2) < 1e-6:
        return (
            float(np.percentile(boot_arr, 100.0 * alpha_nominal)),
            float(np.percentile(boot_arr, 100.0 * (1.0 - alpha_nominal))),
            "percentile",
        )

    w1 = z0 + (z0 + z_alpha) / denom1
    w2 = z0 + (z0 + z_1_alpha) / denom2
    pct1 = min(max(_norm_cdf(w1), 0.5 / n_boot), 1.0 - 0.5 / n_boot)
    pct2 = min(max(_norm_cdf(w2), 0.5 / n_boot), 1.0 - 0.5 / n_boot)
    if pct1 > pct2:
        pct1, pct2 = pct2, pct1
    return (
        float(np.percentile(boot_arr, 100.0 * pct1)),
        float(np.percentile(boot_arr, 100.0 * pct2)),
        "bca",
    )


def _bca_p_value(
    boot_arr: np.ndarray,
    point_est: float,
    jack_arr: np.ndarray,
    null_value: float = 0.0,
) -> Tuple[float, float]:
    """Return (bca_two_sided_p, percentile_two_sided_p) by inverting the BCa mapping at null_value."""
    n_boot = len(boot_arr)
    min_mc_p = min(1.0, 2.0 / (n_boot + 1.0))
    k_le = int(np.sum(boot_arr <= null_value))
    k_ge = int(np.sum(boot_arr >= null_value))
    p_pct = min(1.0, 2.0 * (min(k_le, k_ge) + 1.0) / (n_boot + 1.0))

    params = _bca_params(boot_arr, point_est, jack_arr)
    if params is None:
        return p_pct, p_pct

    # When 0 bootstrap draws fall on one side of null_value, finite Monte Carlo
    # cannot resolve an interior EDF quantile without clamping bias -> return floor.
    n_lt = int(np.sum(boot_arr < null_value))
    n_gt = int(np.sum(boot_arr > null_value))
    if min(n_lt, n_gt) == 0:
        return min_mc_p, p_pct

    z0, a = params
    n_eq = float(np.sum(boot_arr == null_value))
    u0 = min(max((float(n_lt) + 0.5 * n_eq) / n_boot, 0.5 / n_boot), 1.0 - 0.5 / n_boot)
    w = _norm_ppf(u0)
    scale = 1.0 + a * (w - z0)
    if abs(scale) < 1e-6 or scale <= 0.0:
        return p_pct, p_pct
    z_null = (w - z0) / scale - z0
    alpha_null = _norm_cdf(z_null)
    p_bca = min(1.0, max(min_mc_p, 2.0 * min(alpha_null, 1.0 - alpha_null)))
    return float(p_bca), float(p_pct)


def _holm_bonferroni(p_values: List[float]) -> List[float]:
    """Return step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        corrected = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, corrected)
        adj[orig_idx] = running_max
    return adj


def paired_site_bootstrap_diff(
    y_true_by_site: Dict[str, np.ndarray],
    pred_a_by_site: Dict[str, np.ndarray],
    pred_b_by_site: Dict[str, np.ndarray],
    n_boot: int = 2000,
    ci: float = 95.0,
    seed: int = 42,
    method: str = "bca",
) -> Dict[str, object]:
    """Paired site-clustered bootstrap comparison: delta_IoU = IoU(A) - IoU(B) on identical sites."""
    site_ids = sorted(set(y_true_by_site.keys()) & set(pred_a_by_site.keys()) & set(pred_b_by_site.keys()))
    n_sites = len(site_ids)
    if n_sites == 0:
        return {
            "n_sites": 0, "point_diff": 0.0, "boot_mean_diff": 0.0,
            "ci_lower": 0.0, "ci_upper": 0.0, "ci_method": "none",
            "p_value_two_sided": 1.0,
        }

    # Precompute exact per-site intersection/union counts (mathematically identical to pooling pixels, ~1000x faster)
    inter_a = np.empty(n_sites, dtype=np.float64)
    union_a = np.empty(n_sites, dtype=np.float64)
    inter_b = np.empty(n_sites, dtype=np.float64)
    union_b = np.empty(n_sites, dtype=np.float64)
    for i, s in enumerate(site_ids):
        ft = y_true_by_site[s].ravel() > 0.5
        fa = pred_a_by_site[s].ravel() > 0.5
        fb = pred_b_by_site[s].ravel() > 0.5
        inter_a[i] = float(np.logical_and(ft, fa).sum())
        union_a[i] = float(np.logical_or(ft, fa).sum())
        inter_b[i] = float(np.logical_and(ft, fb).sum())
        union_b[i] = float(np.logical_or(ft, fb).sum())

    def _pooled_diff(ia_sum: float, ua_sum: float, ib_sum: float, ub_sum: float) -> float:
        iou_a = (ia_sum / ua_sum) if ua_sum > 0 else 0.0
        iou_b = (ib_sum / ub_sum) if ub_sum > 0 else 0.0
        return iou_a - iou_b

    tot_ia, tot_ua = float(inter_a.sum()), float(union_a.sum())
    tot_ib, tot_ub = float(inter_b.sum()), float(union_b.sum())
    point_diff = _pooled_diff(tot_ia, tot_ua, tot_ib, tot_ub)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        picked = rng.integers(0, n_sites, size=n_sites)
        diffs[idx] = _pooled_diff(
            float(inter_a[picked].sum()),
            float(union_a[picked].sum()),
            float(inter_b[picked].sum()),
            float(union_b[picked].sum()),
        )

    alpha = (100.0 - ci) / 2.0
    pct_lo = float(np.percentile(diffs, alpha))
    pct_hi = float(np.percentile(diffs, 100.0 - alpha))

    if method == "bca" and n_sites >= 3:
        jack_diffs = np.empty(n_sites, dtype=np.float64)
        for i in range(n_sites):
            jack_diffs[i] = _pooled_diff(
                tot_ia - inter_a[i],
                tot_ua - union_a[i],
                tot_ib - inter_b[i],
                tot_ub - union_b[i],
            )
        lo, hi, used_method = _bca_interval(diffs, point_diff, jack_diffs, ci=ci)
        p_val, p_pct = _bca_p_value(diffs, point_diff, jack_diffs, null_value=0.0)
    else:
        lo, hi, used_method = pct_lo, pct_hi, "percentile"
        k_le = int(np.sum(diffs <= 0.0))
        k_ge = int(np.sum(diffs >= 0.0))
        p_pct = min(1.0, 2.0 * (min(k_le, k_ge) + 1.0) / (n_boot + 1.0))
        p_val = p_pct

    return {
        "n_sites": n_sites,
        "point_diff": float(point_diff),
        "boot_mean_diff": float(np.mean(diffs)),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "ci_lower_percentile": pct_lo,
        "ci_upper_percentile": pct_hi,
        "ci_method": used_method,
        "p_value_two_sided": float(p_val),
        "p_value_percentile": float(p_pct),
    }


def compute_paired_comparisons_report(
    site_preds_dir: str = "experiments/logs/site_preds",
    output_path: str = "experiments/logs/paired_comparisons.json",
    reference_variant: str = "dinov2_lora",
    n_boot: int = 2000,
    ci: float = 95.0,
    seed: int = 42,
    method: str = "bca",
) -> dict:
    """Compute paired site-level delta-IoU CIs and Holm-adjusted p-values across planned comparisons."""
    from pathlib import Path
    import json

    pred_dir = Path(site_preds_dir)
    if not pred_dir.exists():
        raise FileNotFoundError(f"Site predictions directory not found: {pred_dir}")

    def _load_preds(filename: str):
        p = pred_dir / filename
        if not p.exists() and filename.startswith("unet_target_resnet50_seed"):
            alt = pred_dir / filename.replace("unet_target_resnet50_seed", "unet_target_resnet50_all_seed")
            if alt.exists():
                p = alt
        if not p.exists():
            return None
        data = np.load(p, allow_pickle=False)
        site_ids = [str(s) for s in data["site_ids"]]
        y_true = {sid: data[f"true_{i}"] for i, sid in enumerate(site_ids)}
        y_pred = {sid: data[f"pred_{i}"] for i, sid in enumerate(site_ids)}
        return y_true, y_pred

    # Planned pairwise comparisons on seed (primary) + multi-seed matching pairs
    pair_specs = [
        (f"{reference_variant}_vs_prithvi_6b_lora", f"{reference_variant}_all_seed{{s}}.npz", "prithvi_6b_lora_all_seed{s}.npz"),
        (f"{reference_variant}_vs_prithvi_rgb_lora", f"{reference_variant}_all_seed{{s}}.npz", "prithvi_rgb_lora_all_seed{s}.npz"),
        (f"{reference_variant}_vs_dinov2_probe", f"{reference_variant}_all_seed{{s}}.npz", "dinov2_probe_all_seed{s}.npz"),
        (f"{reference_variant}_vs_prithvi_6b_probe", f"{reference_variant}_all_seed{{s}}.npz", "prithvi_6b_probe_all_seed{s}.npz"),
        (f"{reference_variant}_vs_unet_target_resnet50", f"{reference_variant}_all_seed{{s}}.npz", "unet_target_resnet50_seed{s}.npz"),
        (f"{reference_variant}_vs_unet_source_resnet50", f"{reference_variant}_all_seed{{s}}.npz", "unet_source_resnet50_seed{s}.npz"),
        ("prithvi_rgb_lora_vs_prithvi_6b_lora", "prithvi_rgb_lora_all_seed{s}.npz", "prithvi_6b_lora_all_seed{s}.npz"),
    ]

    comparisons = {}
    for cname, pat_a, pat_b in pair_specs:
        loaded_a = _load_preds(pat_a.format(s=seed))
        loaded_b = _load_preds(pat_b.format(s=seed))
        if loaded_a is None or loaded_b is None:
            continue
        t_a, p_a = loaded_a
        _, p_b = loaded_b
        comparisons[cname] = paired_site_bootstrap_diff(
            t_a, p_a, p_b, n_boot=n_boot, ci=ci, seed=seed, method=method
        )

    if not comparisons:
        raise FileNotFoundError(f"No valid paired prediction archives found in {pred_dir} for seed={seed}")

    c_names = list(comparisons.keys())
    holm_ps = _holm_bonferroni([comparisons[k]["p_value_two_sided"] for k in c_names])
    for k, ph in zip(c_names, holm_ps):
        comparisons[k]["p_value_holm"] = float(ph)

    def _aggregate_pair_across_seeds(pat_a: str, pat_b: str, seed_list=None) -> Optional[dict]:
        per_seed = {}
        seeds_to_check = seed_list if seed_list is not None else (42, 7, 2024)
        for s_val in seeds_to_check:
            la = _load_preds(pat_a.format(s=s_val))
            lb = _load_preds(pat_b.format(s=s_val))
            if la is not None and lb is not None:
                per_seed[str(s_val)] = paired_site_bootstrap_diff(
                    la[0], la[1], lb[1], n_boot=n_boot, ci=ci, seed=s_val, method=method
                )
        if not per_seed:
            return None
        diffs_s = [v["point_diff"] for v in per_seed.values()]
        mean_d = float(np.mean(diffs_s))
        sign_matches = sum(1 for d in diffs_s if (d > 0 and mean_d > 0) or (d < 0 and mean_d < 0))
        return {
            "seeds": sorted([int(k) for k in per_seed.keys()]),
            "mean_point_diff": mean_d,
            "std_point_diff": float(np.std(diffs_s, ddof=1)) if len(diffs_s) > 1 else 0.0,
            "min_point_diff": float(min(diffs_s)),
            "max_point_diff": float(max(diffs_s)),
            "sign_consistent_seeds": f"{sign_matches}/{len(diffs_s)}",
            "per_seed": per_seed,
        }

    # Multi-seed summary across available seeds [42, 7, 2024]
    multi_seed = {}
    for cname, pat_a, pat_b in pair_specs:
        agg = _aggregate_pair_across_seeds(pat_a, pat_b)
        if agg is not None and len(agg["seeds"]) > 1:
            multi_seed[cname] = agg

    # Spatial-cluster sensitivity check (<2.5 km centroid clustering from active test GeoJSON)
    cluster_sensitivity = {}
    geo_path = next(
        (p for p in (Path("data/splits/test_curated_2022.geojson"), Path("data/splits/test.geojson")) if p.exists()),
        Path("data/splits/test.geojson"),
    )
    if geo_path.exists():
        import math
        geo = json.loads(geo_path.read_text(encoding="utf-8"))
        feats = {}
        for feat in geo.get("features", []):
            pr = feat.get("properties", {})
            uid = str(pr.get("unique_id") or pr.get("site_id") or pr.get("id") or "")
            pts = []
            def _walk(c):
                if isinstance(c[0], (int, float)):
                    pts.append(c)
                else:
                    for sub in c:
                        _walk(sub)
            _walk(feat["geometry"]["coordinates"])
            if uid and pts:
                feats[uid] = (sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts))

        def _hav_km(a, b):
            r = 6371.0
            p1, p2 = math.radians(a[0]), math.radians(b[0])
            dp, dl = p2 - p1, math.radians(b[1] - a[1])
            x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
            return 2.0 * r * math.asin(math.sqrt(x))

        # Re-aggregate per-site masks by <2.5 km spatial cluster and re-run paired BCa on seed
        def _cluster_pool(t_map, p_a_map, p_b_map):
            sids = sorted(set(t_map.keys()) & set(p_a_map.keys()) & set(p_b_map.keys()))
            coords = [feats.get(s.split("_")[-1]) for s in sids]
            parent = list(range(len(sids)))
            def _find(x):
                while parent[x] != x:
                    x = parent[x]
                return x
            for i in range(len(sids)):
                for j in range(i + 1, len(sids)):
                    if coords[i] is not None and coords[j] is not None and _hav_km(coords[i], coords[j]) < 2.5:
                        ri, rj = _find(i), _find(j)
                        if ri != rj:
                            parent[rj] = ri
            ct, ca, cb = {}, {}, {}
            for i, s in enumerate(sids):
                cid = f"cluster_{_find(i):02d}"
                ct.setdefault(cid, []).append(t_map[s].ravel())
                ca.setdefault(cid, []).append(p_a_map[s].ravel())
                cb.setdefault(cid, []).append(p_b_map[s].ravel())
            return (
                {k: np.concatenate(v) for k, v in ct.items()},
                {k: np.concatenate(v) for k, v in ca.items()},
                {k: np.concatenate(v) for k, v in cb.items()},
            )

        cl_raw = {}
        for cname, pat_a, pat_b in pair_specs:
            la = _load_preds(pat_a.format(s=seed))
            lb = _load_preds(pat_b.format(s=seed))
            if la is not None and lb is not None:
                ct, ca, cb = _cluster_pool(la[0], la[1], lb[1])
                cl_raw[cname] = paired_site_bootstrap_diff(ct, ca, cb, n_boot=n_boot, ci=ci, seed=seed, method=method)
        if cl_raw:
            cl_names = list(cl_raw.keys())
            cl_holm = _holm_bonferroni([cl_raw[k]["p_value_two_sided"] for k in cl_names])
            for k, ph in zip(cl_names, cl_holm):
                cl_raw[k]["p_value_holm"] = float(ph)
            cluster_sensitivity = cl_raw

    # Extended paired analyses (matched 3-seed U-Net at All sites, Prithvi HLS vs target_welford/DINOv2)
    ext_paired = {}
    ext_specs = [
        ("dinov2_lora_vs_unet_target_all_3seeds", f"{reference_variant}_all_seed{{s}}.npz", "unet_target_resnet50_all_seed{s}.npz"),
        ("prithvi_6b_lora_hls_vs_target_welford", "prithvi_6b_lora_pretrain_hls_all_seed{s}.npz", "prithvi_6b_lora_all_seed{s}.npz"),
        ("prithvi_rgb_lora_hls_vs_target_welford", "prithvi_rgb_lora_pretrain_hls_all_seed{s}.npz", "prithvi_rgb_lora_all_seed{s}.npz"),
        ("dinov2_lora_vs_prithvi_6b_lora_pretrain_hls", f"{reference_variant}_all_seed{{s}}.npz", "prithvi_6b_lora_pretrain_hls_all_seed{s}.npz"),
        ("dinov2_lora_vs_prithvi_rgb_lora_pretrain_hls", f"{reference_variant}_all_seed{{s}}.npz", "prithvi_rgb_lora_pretrain_hls_all_seed{s}.npz"),
    ]
    for cname, pat_a, pat_b in ext_specs:
        agg = _aggregate_pair_across_seeds(pat_a, pat_b)
        if agg is not None and len(agg["seeds"]) > 1:
            ext_paired[cname] = agg

    # Low-shot paired analyses (5 and 20 sites across all matching seeds whenever archived .npz files are present)
    import re
    def _discover_seeds(pattern: str) -> list[int]:
        if "{s}" not in pattern:
            return [42, 7, 2024]
        prefix, suffix = pattern.split("{s}")
        rx = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$")
        found = [int(m.group(1)) for p in pred_dir.glob("*.npz") for m in [rx.match(p.name)] if m]
        return sorted(set(found)) if found else [42, 7, 2024]

    low_shot_paired = {}
    for sc_tag in ("5", "20"):
        for cmp_name, pat_a, pat_b in (
            (f"{reference_variant}_vs_unet_target_{sc_tag}_sites", f"{reference_variant}_{sc_tag}_seed{{s}}.npz", f"unet_target_resnet50_{sc_tag}_seed{{s}}.npz"),
            (f"{reference_variant}_vs_unet_source_ft_{sc_tag}_sites", f"{reference_variant}_{sc_tag}_seed{{s}}.npz", f"unet_source_ft_resnet50_{sc_tag}_seed{{s}}.npz"),
            (f"unet_source_ft_vs_unet_target_{sc_tag}_sites", f"unet_source_ft_resnet50_{sc_tag}_seed{{s}}.npz", f"unet_target_resnet50_{sc_tag}_seed{{s}}.npz"),
        ):
            cand_seeds = _discover_seeds(pat_a)
            agg = _aggregate_pair_across_seeds(pat_a, pat_b, seed_list=cand_seeds)
            if agg is not None:
                low_shot_paired[cmp_name] = agg

    out = {
        "reference_variant": reference_variant,
        "seed": seed,
        "n_boot": n_boot,
        "ci_level": ci,
        "ci_method": method,
        "multiplicity_correction": "holm_bonferroni",
        "comparisons": comparisons,
        "multi_seed_summary": multi_seed,
        "cluster_sensitivity_2_5km": cluster_sensitivity,
        "extended_paired_comparisons": ext_paired,
        "low_shot_paired_comparisons": low_shot_paired,
    }
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp")
    with open(tmp_p, "w") as f:
        json.dump(out, f, indent=2)
    import os
    os.replace(tmp_p, out_p)
    return out


def save_site_predictions_npz(chip_records: List[dict], output_path: str, save_probs: bool = False) -> None:
    """Persist per-site ground-truth/predicted masks (and optional float16 probabilities) plus negative controls."""
    from pathlib import Path

    pos_records = [r for r in chip_records if bool(r.get("is_positive", True))]
    neg_records = [r for r in chip_records if not bool(r.get("is_positive", True))]
    records = pos_records if pos_records else chip_records
    by_site_true: Dict[str, list] = {}
    by_site_pred: Dict[str, list] = {}
    by_site_prob: Dict[str, list] = {}
    has_probs = bool(save_probs) and all("y_prob" in r and r["y_prob"] is not None for r in records)
    for r in records:
        sid = str(r["site_id"])
        by_site_true.setdefault(sid, []).append((r["y_true"].squeeze() > 0.5).astype(np.uint8).ravel())
        by_site_pred.setdefault(sid, []).append((r["y_pred"].squeeze() > 0.5).astype(np.uint8).ravel())
        if has_probs:
            by_site_prob.setdefault(sid, []).append(np.asarray(r["y_prob"]).squeeze().astype(np.float16).ravel())

    site_ids = sorted(by_site_true.keys())
    arrays: Dict[str, np.ndarray] = {"site_ids": np.array(site_ids)}
    for i, sid in enumerate(site_ids):
        arrays[f"true_{i}"] = np.concatenate(by_site_true[sid])
        arrays[f"pred_{i}"] = np.concatenate(by_site_pred[sid])
        if has_probs:
            arrays[f"prob_{i}"] = np.concatenate(by_site_prob[sid])

    def _chip_score(r: dict) -> float:
        if "y_prob" in r and r["y_prob"] is not None:
            return float(np.sort(np.asarray(r["y_prob"]).ravel())[-5:].mean())
        return float((r["y_pred"].squeeze() > 0.5).sum() >= 5)

    if pos_records:
        pos_sorted = sorted(pos_records, key=lambda r: str(r.get("chip_id", r.get("site_id", ""))))
        arrays["pos_chip_ids"] = np.array([str(r.get("chip_id", r.get("site_id", ""))) for r in pos_sorted])
        arrays["pos_pred_pixels"] = np.array([int((r["y_pred"].squeeze() > 0.5).sum()) for r in pos_sorted], dtype=np.int32)
        arrays["pos_top5_scores"] = np.array([_chip_score(r) for r in pos_sorted], dtype=np.float32)

    if neg_records:
        neg_sorted = sorted(neg_records, key=lambda r: str(r.get("chip_id", r.get("site_id", ""))))
        arrays["neg_chip_ids"] = np.array([str(r.get("chip_id", r.get("site_id", ""))) for r in neg_sorted])
        arrays["neg_pred_pixels"] = np.array([int((r["y_pred"].squeeze() > 0.5).sum()) for r in neg_sorted], dtype=np.int32)
        arrays["neg_top5_scores"] = np.array([_chip_score(r) for r in neg_sorted], dtype=np.float32)
        arrays["neg_regions"] = np.array([str(r.get("region", "unknown")) for r in neg_sorted])
        arrays["neg_strata"] = np.array([str(r.get("stratum", "unknown")) for r in neg_sorted])

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **arrays)


def compute_control_comparison_report(
    site_preds_dir: str = "experiments/logs/control_site_preds",
    output_path: str = "experiments/logs/control_mcnemar_comparisons.json",
    floors: Tuple[int, ...] = (5, 50, 500),
) -> dict:
    """Compute paired exact McNemar false-positive tests across archived desert-control predictions."""
    import json
    from pathlib import Path

    pred_dir = Path(site_preds_dir)

    def _load_ctrl(filename: str):
        p = pred_dir / filename
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as d:
            if "neg_chip_ids" not in d or "neg_pred_pixels" not in d:
                return None
            return {
                str(cid): int(px)
                for cid, px in zip(d["neg_chip_ids"], d["neg_pred_pixels"])
            }

    import re

    pair_templates = [
        ("dinov2_lora_vs_unet_target_5_sites", "dinov2_lora_5_seed{s}.npz", "unet_target_resnet50_5_seed{s}.npz"),
        ("dinov2_lora_vs_unet_target_20_sites", "dinov2_lora_20_seed{s}.npz", "unet_target_resnet50_20_seed{s}.npz"),
        ("dinov2_lora_vs_unet_target_all_sites", "dinov2_lora_all_seed{s}.npz", "unet_target_resnet50_all_seed{s}.npz"),
        ("dinov2_lora_vs_unet_source_ft_5_sites", "dinov2_lora_5_seed{s}.npz", "unet_source_ft_resnet50_5_seed{s}.npz"),
        ("dinov2_lora_vs_unet_source_ft_20_sites", "dinov2_lora_20_seed{s}.npz", "unet_source_ft_resnet50_20_seed{s}.npz"),
        ("unet_source_ft_vs_unet_target_5_sites", "unet_source_ft_resnet50_5_seed{s}.npz", "unet_target_resnet50_5_seed{s}.npz"),
        ("unet_source_ft_vs_unet_target_20_sites", "unet_source_ft_resnet50_20_seed{s}.npz", "unet_target_resnet50_20_seed{s}.npz"),
    ]

    def _matching_seeds(pat_a: str) -> list[int]:
        prefix, suffix = pat_a.split("{s}")
        rx = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$")
        found = []
        for p in pred_dir.glob("*.npz"):
            m = rx.match(p.name)
            if m:
                found.append(int(m.group(1)))
        return sorted(set(found))

    report: Dict[str, dict] = {}
    for cname, pat_a, pat_b in pair_templates:
        per_seed = {}
        for s_val in _matching_seeds(pat_a):
            ca = _load_ctrl(pat_a.format(s=s_val))
            cb = _load_ctrl(pat_b.format(s=s_val))
            if ca is None or cb is None:
                continue
            common_ids = sorted(set(ca.keys()) & set(cb.keys()))
            if not common_ids:
                continue
            arr_a = np.array([ca[cid] for cid in common_ids], dtype=np.int32)
            arr_b = np.array([cb[cid] for cid in common_ids], dtype=np.int32)
            by_floor = {}
            for fl in floors:
                by_floor[str(int(fl))] = mcnemar_control_comparison(arr_a >= fl, arr_b >= fl)
            per_seed[str(s_val)] = by_floor
        if per_seed:
            summary_by_floor = {}
            for fl in floors:
                fk = str(int(fl))
                fa = [per_seed[sk][fk]["fpr_a"] for sk in per_seed]
                fb = [per_seed[sk][fk]["fpr_b"] for sk in per_seed]
                n_a_lt_b = sum(1 for a, b in zip(fa, fb) if a < b)
                summary_by_floor[fk] = {
                    "mean_fpr_a": float(np.mean(fa)),
                    "mean_fpr_b": float(np.mean(fb)),
                    "seeds_a_lower_fpr": f"{n_a_lt_b}/{len(per_seed)}",
                }
            report[cname] = {
                "seeds": sorted(int(k) for k in per_seed.keys()),
                "summary_by_floor": summary_by_floor,
                "per_seed_by_floor": per_seed,
            }

    out = {"site_preds_dir": str(site_preds_dir), "floors": [int(f) for f in floors], "comparisons": report}
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp")
    with open(tmp_p, "w") as f:
        json.dump(out, f, indent=2)
    import os
    os.replace(tmp_p, out_p)
    return out


def summarize_site_predictions_npz(npz_path: str) -> Dict[str, float]:
    """Compute empirical pooled IoU and per-site mean/median/IQR IoU from an archived .npz file."""
    with np.load(npz_path, allow_pickle=False) as data:
        site_ids = [str(s) for s in data["site_ids"]]
        y_true = {sid: data[f"true_{i}"].astype(bool) for i, sid in enumerate(site_ids)}
        y_pred = {sid: data[f"pred_{i}"].astype(bool) for i, sid in enumerate(site_ids)}

    if not site_ids:
        return {"n_sites": 0, "point_iou": 0.0, "site_mean_iou": 0.0, "site_median_iou": 0.0, "site_iqr_iou": 0.0}

    per_site = [compute_iou(y_true[sid], y_pred[sid]) for sid in site_ids]
    pooled = compute_iou(
        np.concatenate([y_true[sid] for sid in site_ids]),
        np.concatenate([y_pred[sid] for sid in site_ids]),
    )
    return {
        "n_sites": len(site_ids),
        "point_iou": float(pooled),
        "site_mean_iou": float(np.mean(per_site)),
        "site_median_iou": float(np.median(per_site)),
        "site_iqr_iou": float(np.percentile(per_site, 75) - np.percentile(per_site, 25)),
    }


def _exact_wilcoxon_signed_rank_p(diffs: Sequence[float]) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value over paired differences."""
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = int(nz.size)
    if m == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(nz, zero_method="wilcox", method="exact" if m <= 20 else "auto").pvalue)
    except Exception:
        abs_nz = np.abs(nz)
        order = np.argsort(abs_nz, kind="mergesort")
        ranks = np.empty(m, dtype=np.float64)
        i = 0
        while i < m:
            j = i
            while j + 1 < m and abs_nz[order[j + 1]] == abs_nz[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * ((i + 1) + (j + 1))
            i = j + 1
        w_obs = float(np.sum(ranks[nz > 0]))
        total_w = float(np.sum(ranks))
        # Exact enumeration for small paired sample counts (n <= 20)
        dist_w = []
        for mask_bits in range(1 << m):
            w_val = sum(ranks[b] for b in range(m) if (mask_bits >> b) & 1)
            dist_w.append(w_val)
        n_ext = sum(1 for w in dist_w if min(w, total_w - w) <= min(w_obs, total_w - w_obs) + 1e-12)
        return min(1.0, float(n_ext / (1 << m)))


def paired_chip_auc_bootstrap(
    pos_scores_a: np.ndarray,
    pos_scores_b: np.ndarray,
    neg_scores_a: np.ndarray,
    neg_scores_b: np.ndarray,
    pos_cluster_ids: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, dict]:
    """Paired site-clustered test-chip bootstrap for mean delta ROC-AUC and PR-AUC."""
    pa = np.atleast_2d(np.asarray(pos_scores_a, dtype=np.float64))
    pb = np.atleast_2d(np.asarray(pos_scores_b, dtype=np.float64))
    na = np.atleast_2d(np.asarray(neg_scores_a, dtype=np.float64))
    nb = np.atleast_2d(np.asarray(neg_scores_b, dtype=np.float64))
    if pa.shape != pb.shape or na.shape != nb.shape or pa.shape[0] != na.shape[0]:
        raise ValueError("Score arrays must share seed and chip dimensions.")

    n_seeds, n_pos = pa.shape
    n_neg = na.shape[1]
    if pos_cluster_ids is None:
        cluster_groups = [np.array([i], dtype=np.int64) for i in range(n_pos)]
    else:
        if len(pos_cluster_ids) != n_pos:
            raise ValueError("pos_cluster_ids length must match number of positive chips.")
        cmap: Dict[str, List[int]] = {}
        for idx, cid in enumerate(pos_cluster_ids):
            cmap.setdefault(str(cid), []).append(idx)
        cluster_groups = [np.array(cmap[k], dtype=np.int64) for k in sorted(cmap.keys())]
    n_clusters = len(cluster_groups)

    def _mean_diff_auc(p_idx: np.ndarray, n_idx: np.ndarray) -> Tuple[float, float]:
        yt = np.r_[np.ones(p_idx.size, dtype=np.int64), np.zeros(n_idx.size, dtype=np.int64)]
        roc_diffs = []
        pr_diffs = []
        for s_i in range(n_seeds):
            sa = np.r_[pa[s_i, p_idx], na[s_i, n_idx]]
            sb = np.r_[pb[s_i, p_idx], nb[s_i, n_idx]]
            ra, p_a = _roc_pr_from_scores(yt, sa)
            rb, p_b = _roc_pr_from_scores(yt, sb)
            if ra is not None and rb is not None:
                roc_diffs.append(ra - rb)
            if p_a is not None and p_b is not None:
                pr_diffs.append(p_a - p_b)
        return float(np.mean(roc_diffs)), float(np.mean(pr_diffs))

    all_p = np.arange(n_pos, dtype=np.int64)
    all_n = np.arange(n_neg, dtype=np.int64)
    pt_roc, pt_pr = _mean_diff_auc(all_p, all_n)

    rng = np.random.default_rng(int(seed))
    boot_roc = np.empty(n_boot, dtype=np.float64)
    boot_pr = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        c_draw = rng.integers(0, n_clusters, size=n_clusters)
        p_idx = np.concatenate([cluster_groups[c] for c in c_draw])
        n_idx = rng.integers(0, n_neg, size=n_neg)
        boot_roc[b_i], boot_pr[b_i] = _mean_diff_auc(p_idx, n_idx)

    def _summarize(pt: float, arr: np.ndarray) -> dict:
        floor_p = 2.0 / (n_boot + 1)
        p_le = float(np.mean(arr <= 0.0))
        p_ge = float(np.mean(arr >= 0.0))
        p_two = max(floor_p, min(1.0, 2.0 * min(p_le, p_ge)))
        return {
            "point_diff": float(pt),
            "boot_mean": float(np.mean(arr)),
            "boot_sd": float(np.std(arr, ddof=1)),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
            "p_two_sided": float(p_two),
        }

    return {
        "n_seeds": n_seeds,
        "n_positive_chips": n_pos,
        "n_positive_clusters": n_clusters,
        "n_negative_chips": n_neg,
        "n_boot": int(n_boot),
        "roc_auc_diff": _summarize(pt_roc, boot_roc),
        "pr_auc_diff": _summarize(pt_pr, boot_pr),
    }


def compute_lowshot_auc_and_multiplicity_report(
    logs_dir: str = "experiments/logs",
    site_preds_dir: str = "experiments/logs/control_site_preds",
    manifest_path: str = "data/processed/chips/manifest.json",
    output_path: str = "experiments/logs/auc_bootstrap_report.json",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Compute final-epoch AUCs, predicted-area AUCs, chip-bootstrap AUC CIs, Holm tests, and audit sensitivity."""
    import json
    from pathlib import Path

    ldir = Path(logs_dir)
    pdir = Path(site_preds_dir)
    mp = Path(manifest_path)
    manifest_hash = None
    chip_to_site = {}
    if mp.exists():
        import hashlib

        manifest_bytes = mp.read_bytes()
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        for rec in json.loads(manifest_bytes.decode("utf-8")):
            if rec.get("split") == "test" and rec.get("is_positive"):
                chip_to_site[str(rec["chip_id"])] = str(rec["site_id"])

    def _load_runs(fname: str) -> list:
        p = ldir / fname
        if not p.exists():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        return d["runs"] if isinstance(d, dict) and "runs" in d else list(d)

    def _npz_metrics(fp: Path) -> dict:
        if not fp.exists():
            return {}
        with np.load(fp, allow_pickle=False) as d:
            pos_px = np.asarray(d["pos_pred_pixels"], dtype=np.float64)
            neg_px = np.asarray(d["neg_pred_pixels"], dtype=np.float64)
            pos_top5 = np.asarray(d["pos_top5_scores"], dtype=np.float64) if "pos_top5_scores" in d else None
            neg_top5 = np.asarray(d["neg_top5_scores"], dtype=np.float64) if "neg_top5_scores" in d else None
            pos_cids = [str(c) for c in d["pos_chip_ids"]]
            neg_cids = [str(c) for c in d["neg_chip_ids"]]
        yt = np.r_[np.ones(pos_px.size, dtype=np.int64), np.zeros(neg_px.size, dtype=np.int64)]
        area_roc, area_pr = _roc_pr_from_scores(yt, np.r_[pos_px, neg_px])
        top5_roc, top5_pr = (
            _roc_pr_from_scores(yt, np.r_[pos_top5, neg_top5])
            if (pos_top5 is not None and neg_top5 is not None)
            else (None, None)
        )
        return {
            "pos_cids": pos_cids,
            "neg_cids": neg_cids,
            "pos_px": pos_px,
            "neg_px": neg_px,
            "pos_top5": pos_top5,
            "neg_top5": neg_top5,
            "area_roc_auc": area_roc,
            "area_pr_auc": area_pr,
            "top5_roc_auc": top5_roc,
            "top5_pr_auc": top5_pr,
        }

    def _summarize_10s_cohort(
        rmap: Dict[int, dict],
        seeds_list: List[int],
        npz_dir: Path,
        npz_pat: str,
        final_npz_sub: bool = False,
    ) -> Tuple[dict, Dict[int, dict]]:
        ncache = {s: _npz_metrics(npz_dir / npz_pat.format(s=s)) for s in seeds_list}
        fcache = (
            {s: _npz_metrics(npz_dir / "final_epoch" / npz_pat.format(s=s)) for s in seeds_list}
            if final_npz_sub
            else {}
        )
        best_ious = [float(rmap[s]["test_point_iou"]) for s in seeds_list]
        fin_ious = [float(rmap[s]["final_epoch_metrics"]["test_point_iou"]) for s in seeds_list]
        best_rocs = [float(rmap[s]["chip_presence_roc_auc"]) for s in seeds_list]
        fin_rocs = [float(rmap[s]["final_epoch_metrics"]["chip_presence_roc_auc"]) for s in seeds_list]
        best_prs = [float(rmap[s]["chip_presence_pr_auc"]) for s in seeds_list]
        fin_prs = [float(rmap[s]["final_epoch_metrics"]["chip_presence_pr_auc"]) for s in seeds_list]
        best_fprs = [float(rmap[s]["neg_chip_fp_rate"]) for s in seeds_list]
        fin_fprs = [float(rmap[s]["final_epoch_metrics"]["neg_chip_fp_rate"]) for s in seeds_list]
        area_rocs = [float(ncache[s]["area_roc_auc"]) for s in seeds_list if ncache.get(s)]
        area_prs = [float(ncache[s]["area_pr_auc"]) for s in seeds_list if ncache.get(s)]
        fin_area_rocs = [float(fcache[s]["area_roc_auc"]) for s in seeds_list if fcache.get(s)]
        fin_area_prs = [float(fcache[s]["area_pr_auc"]) for s in seeds_list if fcache.get(s)]
        summary = {
            "seeds": seeds_list,
            "best_val_iou": {"mean": float(np.mean(best_ious)), "sd": float(np.std(best_ious, ddof=1))},
            "final_ep_iou": {"mean": float(np.mean(fin_ious)), "sd": float(np.std(fin_ious, ddof=1))},
            "best_val_top5_roc_auc": {"mean": float(np.mean(best_rocs)), "sd": float(np.std(best_rocs, ddof=1))},
            "final_ep_top5_roc_auc": {"mean": float(np.mean(fin_rocs)), "sd": float(np.std(fin_rocs, ddof=1))},
            "best_val_top5_pr_auc": {"mean": float(np.mean(best_prs)), "sd": float(np.std(best_prs, ddof=1))},
            "final_ep_top5_pr_auc": {"mean": float(np.mean(fin_prs)), "sd": float(np.std(fin_prs, ddof=1))},
            "area_roc_auc": {"mean": float(np.mean(area_rocs)), "sd": float(np.std(area_rocs, ddof=1))} if area_rocs else None,
            "area_pr_auc": {"mean": float(np.mean(area_prs)), "sd": float(np.std(area_prs, ddof=1))} if area_prs else None,
            "final_ep_area_roc_auc": {"mean": float(np.mean(fin_area_rocs)), "sd": float(np.std(fin_area_rocs, ddof=1))} if fin_area_rocs else None,
            "final_ep_area_pr_auc": {"mean": float(np.mean(fin_area_prs)), "sd": float(np.std(fin_area_prs, ddof=1))} if fin_area_prs else None,
            "best_val_fpr5": {"mean": float(np.mean(best_fprs)), "sd": float(np.std(best_fprs, ddof=1))},
            "final_ep_fpr5": {"mean": float(np.mean(fin_fprs)), "sd": float(np.std(fin_fprs, ddof=1))},
        }
        return summary, ncache

    def _compute_pairwise_block(
        rmap_a: Dict[int, dict],
        ncache_a: Dict[int, dict],
        rmap_b: Dict[int, dict],
        ncache_b: Dict[int, dict],
        seeds_list: List[int],
    ) -> Tuple[dict, dict]:
        rows_cmp = [
            ("best_val_iou", [rmap_a[s]["test_point_iou"] - rmap_b[s]["test_point_iou"] for s in seeds_list]),
            ("final_ep_iou", [rmap_a[s]["final_epoch_metrics"]["test_point_iou"] - rmap_b[s]["final_epoch_metrics"]["test_point_iou"] for s in seeds_list]),
            ("best_val_top5_roc_auc", [rmap_a[s]["chip_presence_roc_auc"] - rmap_b[s]["chip_presence_roc_auc"] for s in seeds_list]),
            ("final_ep_top5_roc_auc", [rmap_a[s]["final_epoch_metrics"]["chip_presence_roc_auc"] - rmap_b[s]["final_epoch_metrics"]["chip_presence_roc_auc"] for s in seeds_list]),
            ("area_roc_auc", [ncache_a[s]["area_roc_auc"] - ncache_b[s]["area_roc_auc"] for s in seeds_list]),
            ("best_val_top5_pr_auc", [rmap_a[s]["chip_presence_pr_auc"] - rmap_b[s]["chip_presence_pr_auc"] for s in seeds_list]),
            ("final_ep_top5_pr_auc", [rmap_a[s]["final_epoch_metrics"]["chip_presence_pr_auc"] - rmap_b[s]["final_epoch_metrics"]["chip_presence_pr_auc"] for s in seeds_list]),
            ("area_pr_auc", [ncache_a[s]["area_pr_auc"] - ncache_b[s]["area_pr_auc"] for s in seeds_list]),
            ("best_val_fpr5", [rmap_a[s]["neg_chip_fp_rate"] - rmap_b[s]["neg_chip_fp_rate"] for s in seeds_list]),
            ("final_ep_fpr5", [rmap_a[s]["final_epoch_metrics"]["neg_chip_fp_rate"] - rmap_b[s]["final_epoch_metrics"]["neg_chip_fp_rate"] for s in seeds_list]),
        ]
        raw_ps = [_exact_wilcoxon_signed_rank_p(diffs) for _, diffs in rows_cmp]
        adj_ps = _holm_bonferroni(raw_ps)
        exp_out = {}
        for (metric_k, diffs), p_raw, p_adj in zip(rows_cmp, raw_ps, adj_ps):
            exp_out[metric_k] = {
                "mean_diff": float(np.mean(diffs)),
                "sd_diff": float(np.std(diffs, ddof=1)),
                "dinov2_wins": int(sum(1 for d in diffs if (d < 0 if "fpr" in metric_k else d > 0))),
                "n_seeds": len(seeds_list),
                "p_wilcoxon_raw": float(p_raw),
                "p_holm": float(p_adj),
            }

        boot_out = {}
        ref_pos_cids = ncache_a[seeds_list[0]]["pos_cids"]
        ref_neg_cids = ncache_a[seeds_list[0]]["neg_cids"]
        if (
            all(ncache_a[s]["pos_cids"] == ref_pos_cids for s in seeds_list)
            and all(ncache_b[s]["pos_cids"] == ref_pos_cids for s in seeds_list)
            and all(ncache_a[s]["neg_cids"] == ref_neg_cids for s in seeds_list)
            and all(ncache_b[s]["neg_cids"] == ref_neg_cids for s in seeds_list)
        ):
            pos_cl = [chip_to_site.get(cid, cid) for cid in ref_pos_cids] if chip_to_site else None
            boot_out["top5"] = paired_chip_auc_bootstrap(
                np.stack([ncache_a[s]["pos_top5"] for s in seeds_list]),
                np.stack([ncache_b[s]["pos_top5"] for s in seeds_list]),
                np.stack([ncache_a[s]["neg_top5"] for s in seeds_list]),
                np.stack([ncache_b[s]["neg_top5"] for s in seeds_list]),
                pos_cluster_ids=pos_cl,
                n_boot=n_boot,
                seed=seed,
            )
            boot_out["area"] = paired_chip_auc_bootstrap(
                np.stack([ncache_a[s]["pos_px"] for s in seeds_list]),
                np.stack([ncache_b[s]["pos_px"] for s in seeds_list]),
                np.stack([ncache_a[s]["neg_px"] for s in seeds_list]),
                np.stack([ncache_b[s]["neg_px"] for s in seeds_list]),
                pos_cluster_ids=pos_cl,
                n_boot=n_boot,
                seed=seed,
            )
        return exp_out, boot_out

    # Build 10-seed 20-site cohort records across DINOv2-LoRA (30ep), Source-FT U-Net (50ep), and Target U-Net (50ep)
    dn_rows = [r for r in _load_runs("dinov2_controls_ep30.json") if str(r.get("site_count")) == "20"] + _load_runs("ten_seed_dinov2_20_ep30.json")
    sf_rows = [r for r in _load_runs("unet_source_ft_ep50.json") if str(r.get("site_count")) == "20"] + _load_runs("ten_seed_unet_source_ft_20.json")
    ut_rows = [r for r in _load_runs("unet_target_controls_ep50.json") if str(r.get("site_count")) == "20"] + _load_runs("ten_seed_unet_target_20.json")

    by_seed_dn = {int(r["seed"]): r for r in dn_rows}
    by_seed_sf = {int(r["seed"]): r for r in sf_rows}
    by_seed_ut = {int(r["seed"]): r for r in ut_rows}
    common_seeds = sorted(set(by_seed_dn) & set(by_seed_sf) & set(by_seed_ut))

    ten_seed_summary = {}
    cohort_specs = [
        ("dinov2_lora_20_10s", by_seed_dn, pdir, "dinov2_lora_20_seed{s}.npz", False),
        ("unet_source_ft_20_10s", by_seed_sf, pdir, "unet_source_ft_resnet50_20_seed{s}.npz", False),
        ("unet_target_20_10s", by_seed_ut, pdir, "unet_target_resnet50_20_seed{s}.npz", False),
    ]
    npz_cache: Dict[str, Dict[int, dict]] = {}
    for cname, rmap, np_dir, pat, has_fin in cohort_specs:
        if common_seeds:
            ten_seed_summary[cname], npz_cache[cname] = _summarize_10s_cohort(rmap, common_seeds, np_dir, pat, has_fin)

    # 50-epoch DINOv2-LoRA (constant LR & cosine LR) extensions
    dn50_rows = _load_runs("ten_seed_dinov2_20_ep50.json")
    dn50_cos_rows = _load_runs("ten_seed_dinov2_20_ep50_cosine.json")
    by_seed_dn50 = {int(r["seed"]): r for r in dn50_rows}
    by_seed_dn50_cos = {int(r["seed"]): r for r in dn50_cos_rows}
    if common_seeds and all(s in by_seed_dn50 for s in common_seeds):
        ten_seed_summary["dinov2_lora_20_10s_ep50"], npz_cache["dinov2_lora_20_10s_ep50"] = _summarize_10s_cohort(
            by_seed_dn50, common_seeds, ldir / "dinov2_20_ep50_preds", "dinov2_lora_20_seed{s}.npz", final_npz_sub=True
        )
    if common_seeds and all(s in by_seed_dn50_cos for s in common_seeds):
        ten_seed_summary["dinov2_lora_20_10s_ep50_cosine"], npz_cache["dinov2_lora_20_10s_ep50_cosine"] = _summarize_10s_cohort(
            by_seed_dn50_cos, common_seeds, ldir / "dinov2_20_ep50_cosine_preds", "dinov2_lora_20_seed{s}.npz", final_npz_sub=True
        )

    exploratory_tests: Dict[str, dict] = {}
    chip_auc_boot: Dict[str, dict] = {}
    if common_seeds and all(npz_cache.get(c) for c in ("dinov2_lora_20_10s", "unet_source_ft_20_10s", "unet_target_20_10s")):
        for b_key, label_b in [("unet_source_ft_20_10s", "vs_unet_source_ft"), ("unet_target_20_10s", "vs_unet_target")]:
            rmap_b = by_seed_sf if b_key == "unet_source_ft_20_10s" else by_seed_ut
            exploratory_tests[label_b], b_res = _compute_pairwise_block(by_seed_dn, npz_cache["dinov2_lora_20_10s"], rmap_b, npz_cache[b_key], common_seeds)
            if "top5" in b_res:
                chip_auc_boot[f"top5_{label_b}_20_10s"] = b_res["top5"]
                chip_auc_boot[f"area_{label_b}_20_10s"] = b_res["area"]

    exploratory_ep50_tests: Dict[str, dict] = {}
    chip_auc_boot_ep50: Dict[str, dict] = {}
    ep50_control_mcnemar: Dict[str, dict] = {}
    if common_seeds and "dinov2_lora_20_10s_ep50" in npz_cache and all(c in npz_cache for c in ("unet_source_ft_20_10s", "unet_target_20_10s")):
        nc_d50 = npz_cache["dinov2_lora_20_10s_ep50"]
        nc_d50_fin = {s: _npz_metrics(ldir / "dinov2_20_ep50_preds" / "final_epoch" / f"dinov2_lora_20_seed{s}.npz") for s in common_seeds}
        for b_key, label_b in [("unet_source_ft_20_10s", "vs_unet_source_ft"), ("unet_target_20_10s", "vs_unet_target")]:
            rmap_b = by_seed_sf if b_key == "unet_source_ft_20_10s" else by_seed_ut
            exploratory_ep50_tests[label_b], b_res50 = _compute_pairwise_block(by_seed_dn50, nc_d50, rmap_b, npz_cache[b_key], common_seeds)
            if "top5" in b_res50:
                chip_auc_boot_ep50[f"top5_{label_b}_20_10s_ep50"] = b_res50["top5"]
                chip_auc_boot_ep50[f"area_{label_b}_20_10s_ep50"] = b_res50["area"]
            # Paired McNemar on matched checkpoints: Best-Val vs Best-Val and Final-Epoch vs Final-Epoch
            b_pat = "unet_source_ft_resnet50_20_seed{s}.npz" if b_key == "unet_source_ft_20_10s" else "unet_target_resnet50_20_seed{s}.npz"
            nc_b_fin = {s: _npz_metrics(pdir / "final_epoch" / b_pat.format(s=s)) for s in common_seeds}
            for mode_lbl, nc_src, nc_base, proto in [
                ("best_val", nc_d50, npz_cache[b_key], "best_val_vs_best_val"),
                ("final_ep", nc_d50_fin, nc_b_fin, "final_epoch_vs_final_epoch"),
            ]:
                per_s = {}
                for s_val in common_seeds:
                    if not nc_src.get(s_val) or not nc_base.get(s_val):
                        continue
                    ma = {cid: int(px) for cid, px in zip(nc_src[s_val]["neg_cids"], nc_src[s_val]["neg_px"])}
                    mb = {cid: int(px) for cid, px in zip(nc_base[s_val]["neg_cids"], nc_base[s_val]["neg_px"])}
                    cids = sorted(set(ma) & set(mb))
                    per_s[str(s_val)] = mcnemar_control_comparison(
                        np.array([ma[c] >= 5 for c in cids]),
                        np.array([mb[c] >= 5 for c in cids]),
                    )
                if per_s:
                    ep50_control_mcnemar[f"dinov2_ep50_{mode_lbl}_{label_b}"] = {
                        "comparison_protocol": proto,
                        "mean_fpr_a": float(np.mean([v["fpr_a"] for v in per_s.values()])),
                        "mean_fpr_b": float(np.mean([v["fpr_b"] for v in per_s.values()])),
                        "seeds_a_lower_fpr": f"{sum(1 for v in per_s.values() if v['fpr_a'] < v['fpr_b'])}/{len(per_s)}",
                        "seeds_a_sig_lower_005": f"{sum(1 for v in per_s.values() if v['fpr_a'] < v['fpr_b'] and v['p_value_exact'] < 0.05)}/{len(per_s)}",
                        "seeds_b_sig_lower_005": f"{sum(1 for v in per_s.values() if v['fpr_b'] < v['fpr_a'] and v['p_value_exact'] < 0.05)}/{len(per_s)}",
                    }

    # Control-exclusion / relabel sensitivity for unlabeled built compound test_55537_chip0005 & 20-site 10-seed flagged union
    relabel_target_id = "test_55537_chip0005"
    relabel_sensitivity: Dict[str, dict] = {}
    flagged_union_20: Dict[str, dict] = {}
    single_models = [
        ("dinov2_lora_all_s42", "dinov2_lora_all_seed42.npz"),
        ("dinov2_lora_20_s42", "dinov2_lora_20_seed42.npz"),
        ("unet_target_all_s42", "unet_target_resnet50_all_seed42.npz"),
        ("unet_target_20_s42", "unet_target_resnet50_20_seed42.npz"),
        ("unet_source_ft_20_s42", "unet_source_ft_resnet50_20_seed42.npz"),
    ]
    for mlabel, fname in single_models:
        rec = _npz_metrics(pdir / fname)
        if not rec:
            continue
        neg_map = {cid: int(px) for cid, px in zip(rec["neg_cids"], rec["neg_px"])}
        n_orig = len(neg_map)
        if n_orig == 0:
            continue
        k_orig = sum(1 for px in neg_map.values() if px >= 5)
        k_excl = sum(1 for cid, px in neg_map.items() if cid != relabel_target_id and px >= 5)
        n_excl = max(1, n_orig - (1 if relabel_target_id in neg_map else 0))
        relabel_sensitivity[mlabel] = {
            "fp_count_142": k_orig,
            "fpr5_142": float(k_orig / n_orig),
            "fp_count_excl_55537_0005": k_excl,
            "fpr5_excl_55537_0005": float(k_excl / n_excl),
            "target_chip_pred_pixels": neg_map.get(relabel_target_id, 0),
        }

    for cname in ("dinov2_lora_20_10s", "unet_source_ft_20_10s", "unet_target_20_10s"):
        if cname not in npz_cache:
            continue
        freq: Dict[str, dict] = {}
        fpr_orig, fpr_excl = [], []
        for s_val, rec in npz_cache[cname].items():
            if not rec:
                continue
            neg_map = {cid: int(px) for cid, px in zip(rec["neg_cids"], rec["neg_px"])}
            k_o = sum(1 for px in neg_map.values() if px >= 5)
            k_e = sum(1 for cid, px in neg_map.items() if cid != relabel_target_id and px >= 5)
            fpr_orig.append(k_o / len(neg_map))
            fpr_excl.append(k_e / (len(neg_map) - (1 if relabel_target_id in neg_map else 0)))
            for cid, px in neg_map.items():
                if px >= 5:
                    ent = freq.setdefault(cid, {"chip_id": cid, "seeds_flagged": 0, "max_pixels": 0, "mean_pixels_when_flagged": []})
                    ent["seeds_flagged"] += 1
                    ent["max_pixels"] = max(ent["max_pixels"], px)
                    ent["mean_pixels_when_flagged"].append(px)
        ranked = sorted(
            [
                {
                    "chip_id": v["chip_id"],
                    "seeds_flagged": v["seeds_flagged"],
                    "max_pixels": v["max_pixels"],
                    "mean_pixels_when_flagged": float(np.mean(v["mean_pixels_when_flagged"])),
                }
                for v in freq.values()
            ],
            key=lambda x: (-x["seeds_flagged"], -x["mean_pixels_when_flagged"], x["chip_id"]),
        )
        flagged_union_20[cname] = {"union_count": len(ranked), "top_recurring": ranked[:20]}
        relabel_sensitivity[cname] = {
            "mean_fpr5_142": float(np.mean(fpr_orig)),
            "mean_fpr5_excl_55537_0005": float(np.mean(fpr_excl)),
        }

    # Summarize logged footprint_area_median_rel_err across primary/sweep JSONs
    med_rel_errors: Dict[str, dict] = {}
    for src_file, key_prefix in [
        ("adaptation_results.json", "adapt"),
        ("unet_target_sweep_results.json", "target_unet_sweep"),
        ("prithvi_hls_norm_check.json", "prithvi_hls"),
    ]:
        grouped: Dict[Tuple[str, str], List[float]] = {}
        for r in _load_runs(src_file):
            if r.get("footprint_area_median_rel_err") is not None:
                grouped.setdefault((str(r.get("variant", r.get("model"))), str(r.get("site_count"))), []).append(float(r["footprint_area_median_rel_err"]))
        for (vname, sc), vals in sorted(grouped.items()):
            med_rel_errors[f"{key_prefix}:{vname}:{sc}"] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": vals,
            }

    tost_tests: Dict[str, dict] = {}
    if common_seeds and all(s in by_seed_sf for s in common_seeds):
        if all(s in by_seed_dn50 for s in common_seeds):
            dn50_fin = [float(by_seed_dn50[s]["final_epoch_metrics"]["test_point_iou"]) for s in common_seeds]
            sf_fin = [float(by_seed_sf[s]["final_epoch_metrics"]["test_point_iou"]) for s in common_seeds]
            dn50_bst = [float(by_seed_dn50[s]["test_point_iou"]) for s in common_seeds]
            sf_bst = [float(by_seed_sf[s]["test_point_iou"]) for s in common_seeds]
            for margin in (0.04, 0.05):
                tag = str(int(round(margin * 100)))
                tost_tests[f"dinov2_ep50_vs_source_ft_final_pm{tag}pp"] = tost_paired_equivalence(
                    np.array(dn50_fin) - np.array(sf_fin), margin=margin
                )
                tost_tests[f"dinov2_ep50_vs_source_ft_best_pm{tag}pp"] = tost_paired_equivalence(
                    np.array(dn50_bst) - np.array(sf_bst), margin=margin
                )

    report = {
        "dataset_manifest_hash": manifest_hash,
        "site_preds_dir": str(site_preds_dir),
        "ten_seed_20_site_summary": ten_seed_summary,
        "exploratory_10seed_wilcoxon_holm": exploratory_tests,
        "tost_equivalence_tests": tost_tests,
        "chip_bootstrap_auc_diffs": chip_auc_boot,
        "exploratory_ep50_wilcoxon_holm": exploratory_ep50_tests,
        "chip_bootstrap_ep50_auc_diffs": chip_auc_boot_ep50,
        "ep50_control_mcnemar": ep50_control_mcnemar,
        "test_55537_chip0005_sensitivity": relabel_sensitivity,
        "flagged_control_union_20_sites": flagged_union_20,
        "footprint_area_median_rel_err": med_rel_errors,
    }
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp")
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    import os
    os.replace(tmp_p, out_p)
    return report


# ---------------------------------------------------------------------------
# Normal distribution helpers for BCa bootstrap
# ---------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    try:
        from scipy.special import ndtr
        return float(ndtr(x))
    except ImportError:
        import math
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Standard normal quantile function Phi^{-1}(p) for p in (0, 1)."""
    p = min(max(p, 1e-10), 1.0 - 1e-10)
    try:
        from scipy.special import ndtri
        return float(ndtri(p))
    except ImportError:
        import math
        # Rational approximation for normal quantile (Acklam's algorithm)
        a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00]
        q = p - 0.5
        if abs(q) <= 0.42:
            r = q * q
            return q * (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) / \
                   (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
        r = p if q < 0 else 1.0 - p
        r = math.sqrt(-math.log(r))
        x = (((((c[0]*r + c[1])*r + c[2])*r + c[3])*r + c[4])*r + c[5]) / \
            ((((d[0]*r + d[1])*r + d[2])*r + d[3])*r + 1.0)
        return -x if q < 0 else x


# ---------------------------------------------------------------------------
# Bootstrap CI Result Container
# ---------------------------------------------------------------------------

class SiteBootstrapResult(tuple):
    """Structured tuple for site bootstrap evaluation results.

    Unpacks as ``(mean_iou, ci_lower, ci_upper)`` for 100% backwards compatibility,
    while exposing explicit attributes:
      - ``point_iou``: direct empirical pooled dataset IoU (no resampling)
      - ``boot_mean_iou``: mean of bootstrap replicate distribution
      - ``mean_iou``: alias for boot_mean_iou
      - ``ci_lower``: lower confidence bound (BCa or percentile)
      - ``ci_upper``: upper confidence bound (BCa or percentile)
    """

    def __new__(cls, mean_iou: float, ci_lower: float, ci_upper: float, point_iou: float = 0.0):
        obj = super().__new__(cls, (float(mean_iou), float(ci_lower), float(ci_upper)))
        obj.point_iou = float(point_iou)
        obj.boot_mean_iou = float(mean_iou)
        obj.mean_iou = float(mean_iou)
        obj.ci_lower = float(ci_lower)
        obj.ci_upper = float(ci_upper)
        return obj

    def to_dict(self) -> Dict[str, float]:
        return {
            "point_iou": self.point_iou,
            "boot_mean_iou": self.boot_mean_iou,
            "mean_iou": self.mean_iou,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
        }


# ---------------------------------------------------------------------------
# Bootstrap CI (BCa and Percentile)
# ---------------------------------------------------------------------------

def site_bootstrap_iou(
    y_true_by_site: Dict[str, np.ndarray],
    y_pred_by_site: Dict[str, np.ndarray],
    n_boot: int = 2000,
    ci: float = 95.0,
    seed: int = 0,
    method: str = "bca",
) -> SiteBootstrapResult:
    """Estimate IoU mean and bootstrap confidence interval using site resampling.

    The *site* is the resampling unit: in each bootstrap replicate, sites are
    sampled with replacement and all pixels from the selected sites are pooled
    before computing IoU. This correctly accounts for spatial autocorrelation.

    When ``method="bca"``, Bias-Corrected and Accelerated (BCa) bootstrap
    intervals (Efron 1987) are computed using jackknife acceleration across sites.
    Falls back gracefully to percentile bootstrap if the sample variance is zero
    or jackknife acceleration is indeterminate.

    Parameters
    ----------
    y_true_by_site:
        Dict mapping site_id → ground-truth mask (any shape).
    y_pred_by_site:
        Dict mapping site_id → predicted mask (same shape as truth).
    n_boot:
        Number of bootstrap replicates.
    ci:
        Confidence level in percent (e.g. 95.0 → 95 % CI).
    seed:
        Random seed for reproducibility.
    method:
        Bootstrap interval method: ``"bca"`` (default) or ``"percentile"``.

    Returns
    -------
    SiteBootstrapResult
        A 3-tuple ``(mean_iou, ci_lower, ci_upper)`` with additional attributes
        ``.point_iou`` (direct dataset IoU) and ``.boot_mean_iou``.
    """
    site_ids = list(y_true_by_site.keys())
    n_sites = len(site_ids)
    if n_sites == 0:
        return SiteBootstrapResult(0.0, 0.0, 0.0, point_iou=0.0)

    # Precompute exact per-site intersection and union pixel counts once.
    # For binary masks, sum(inter_s) / sum(union_s) over sampled sites is
    # mathematically identical to pooling concatenated site masks.
    inter_s = np.empty(n_sites, dtype=np.int64)
    union_s = np.empty(n_sites, dtype=np.int64)
    for i, s in enumerate(site_ids):
        t = y_true_by_site[s].ravel() > 0.5
        p = y_pred_by_site[s].ravel() > 0.5
        inter_s[i] = int(np.logical_and(t, p).sum())
        union_s[i] = int(np.logical_or(t, p).sum())

    tot_inter = int(inter_s.sum())
    tot_union = int(union_s.sum())
    point_iou = float(tot_inter) / float(tot_union) if tot_union > 0 else 0.0

    rng = np.random.default_rng(seed)
    boot_ious = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_indices = rng.integers(0, n_sites, size=n_sites)
        u_sum = int(union_s[sampled_indices].sum())
        i_sum = int(inter_s[sampled_indices].sum())
        boot_ious[b] = float(i_sum) / float(u_sum) if u_sum > 0 else 0.0

    boot_arr = boot_ious
    mean_iou = float(np.mean(boot_arr))
    alpha_nominal = (100.0 - ci) / 200.0  # e.g., 0.025 for 95% CI

    # BCa or Percentile Method via shared helper
    if method == "percentile" or n_sites < 3 or np.all(boot_arr == boot_arr[0]):
        ci_lower = float(np.percentile(boot_arr, 100.0 * alpha_nominal))
        ci_upper = float(np.percentile(boot_arr, 100.0 * (1.0 - alpha_nominal)))
        return SiteBootstrapResult(mean_iou, ci_lower, ci_upper, point_iou=point_iou)

    jackknife_ious = np.empty(n_sites, dtype=np.float64)
    for i in range(n_sites):
        i_rem = tot_inter - int(inter_s[i])
        u_rem = tot_union - int(union_s[i])
        jackknife_ious[i] = float(i_rem) / float(u_rem) if u_rem > 0 else 0.0

    ci_lower, ci_upper, _ = _bca_interval(boot_arr, point_iou, jackknife_ious, ci=ci)
    return SiteBootstrapResult(mean_iou, ci_lower, ci_upper, point_iou=point_iou)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report_results(metrics: Dict[str, float], ci: Tuple[float, float, float]) -> None:
    """Print a formatted evaluation result row.

    Parameters
    ----------
    metrics:
        Dict with keys ``"iou"``, ``"f1"``, ``"precision"``, ``"recall"``.
    ci:
        Tuple ``(mean_iou, ci_lower, ci_upper)`` from
        :func:`site_bootstrap_iou`.
    """
    _, ci_lower, ci_upper = ci
    print(
        f"IoU: {metrics['iou']:.2f} [{ci_lower:.2f}, {ci_upper:.2f}] | "
        f"F1: {metrics['f1']:.2f} | "
        f"Prec: {metrics['precision']:.2f} | "
        f"Rec: {metrics['recall']:.2f}"
    )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluation self-test and paired bootstrap comparison generator")
    parser.add_argument("--paired-report", action="store_true",
                        help="Compute paired site-level delta-IoU comparisons from saved site_preds/*.npz")
    parser.add_argument("--control-report", action="store_true",
                        help="Compute paired McNemar control FPR comparisons from saved site_preds/*.npz")
    parser.add_argument("--auc-report", action="store_true",
                        help="Compute final-epoch AUCs, predicted-area AUCs, chip-bootstrap AUC CIs, Holm tests, and control sensitivity")
    parser.add_argument(
        "--site-preds-dir",
        type=str,
        default=None,
        help="Prediction NPZ directory (default: experiments/logs/control_site_preds for --auc-report or standalone --control-report; experiments/logs/site_preds otherwise)",
    )
    parser.add_argument("--output", type=str, default="experiments/logs/paired_comparisons.json")
    parser.add_argument("--control-output", type=str, default="experiments/logs/control_mcnemar_comparisons.json")
    parser.add_argument("--auc-output", type=str, default="experiments/logs/auc_bootstrap_report.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    ran_report = False
    if args.paired_report:
        paired_dir = args.site_preds_dir or "experiments/logs/site_preds"
        rep = compute_paired_comparisons_report(
            site_preds_dir=paired_dir,
            output_path=args.output,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        print(f"Saved paired site-level comparisons to {args.output}:")
        for name, stats in rep["comparisons"].items():
            print(f"  {name}: diff={stats['point_diff']:+.4f} [95% CI: {stats['ci_lower']:+.4f}, {stats['ci_upper']:+.4f}], p={stats['p_value_two_sided']:.4f}")
        ran_report = True

    if args.control_report:
        ctrl_dir = args.site_preds_dir or "experiments/logs/control_site_preds"
        cre = compute_control_comparison_report(
            site_preds_dir=ctrl_dir,
            output_path=args.control_output,
        )
        print(f"Saved paired McNemar control report to {args.control_output} ({len(cre['comparisons'])} pairs)")
        ran_report = True

    if args.auc_report:
        auc_dir = args.site_preds_dir or "experiments/logs/control_site_preds"
        arep = compute_lowshot_auc_and_multiplicity_report(
            site_preds_dir=auc_dir,
            output_path=args.auc_output,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        print(f"Saved AUC/bootstrap/multiplicity report to {args.auc_output}")
        for ck, cv in arep.get("chip_bootstrap_auc_diffs", {}).items():
            rd = cv["roc_auc_diff"]
            print(f"  {ck}: dROC={rd['point_diff']:+.4f} [95% CI: {rd['ci_lower']:+.4f}, {rd['ci_upper']:+.4f}], p={rd['p_two_sided']:.4f}")
        ran_report = True

    if ran_report:
        raise SystemExit(0)

    all_pass = True

    # Test 1: identical masks → IoU = 1.0
    mask = np.array([1, 1, 0, 0, 1])
    iou = compute_iou(mask, mask)
    ok = abs(iou - 1.0) < 1e-9
    print(f"Test identical masks   → IoU={iou:.4f}  {'PASS' if ok else 'FAIL'}")
    all_pass = all_pass and ok

    # Test 2: non-overlapping masks → IoU = 0.0
    t = np.array([1, 1, 0, 0])
    p = np.array([0, 0, 1, 1])
    iou = compute_iou(t, p)
    ok = abs(iou - 0.0) < 1e-9
    print(f"Test non-overlapping   → IoU={iou:.4f}  {'PASS' if ok else 'FAIL'}")
    all_pass = all_pass and ok

    # Test 3: 1/3 overlap → IoU ≈ 0.333
    # truth=[1,1,1,0,0,0], pred=[0,0,1,1,1,0]
    # intersection=1, union=5 → 1/5 = 0.2 … actually let's be precise:
    # truth=[1,1,1,0,0,0,0], pred=[0,0,0,1,1,1,1]  → 0 overlap
    # Better: truth=[1,1,1,0], pred=[1,0,0,0] → I=1, U=3 → 1/3
    t = np.array([1, 1, 1, 0])
    p = np.array([1, 0, 0, 0])
    iou = compute_iou(t, p)
    ok = abs(iou - 1.0 / 3.0) < 1e-6
    print(f"Test 1/3 overlap       → IoU={iou:.4f}  {'PASS' if ok else 'FAIL'}")
    all_pass = all_pass and ok

    print()
    print("Overall:", "PASS" if all_pass else "FAIL")

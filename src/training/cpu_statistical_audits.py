"""Pure-stdlib + NumPy supplemental audits for Round 2 review (no GPU, no scipy).

Computes and verifies:
1. Exact Student-t TOST equivalence tests and minimal equivalence margins without scipy.
2. Spearman rank correlations with exact permutation p-values for Morocco validation.
3. Anchor-clustered control CIs (n_clusters=12 adjacent, n_clusters=162 overall) plus
   209-control (excluding confirmed Siwa expansion test_30042_chip0001) and 208-control
   sensitivity rates across Best-Val and Fixed-Final protocols.
4. Verification of Table IX Anthro+Adjacent (116 vs 56) pooling and Fixed-Final FPR ratios.
5. Percentile vs. BCa interval audits on 39-site / 33-cluster comparisons.
6. Symmetric Algeria (30 sites / 37 chips) vs. Egypt (4 utility + 5 small) GT area and
   install-date audits, manifest site-overlap accounting, and v1->v2 comparison ledger.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Pure-stdlib Student-t CDF & TOST equivalence (zero scipy dependency)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta via modified Lentz method."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_val: float, df: int) -> float:
    """Cumulative distribution function of Student's t-distribution."""
    if df <= 0:
        raise ValueError("df must be positive")
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    ib = _betainc(0.5 * df, 0.5, x)
    return 1.0 - 0.5 * ib if t_val > 0.0 else 0.5 * ib


def student_t_ppf(q: float, df: int) -> float:
    """Quantile of Student's t-distribution by bisection."""
    if q <= 0.0 or q >= 1.0:
        raise ValueError("q must be in (0, 1)")
    if abs(q - 0.5) < 1e-15:
        return 0.0
    lo, hi = -100.0, 100.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tost_pure(diffs: Sequence[float], margin: float = 0.05) -> Dict[str, float | bool | int]:
    """Paired Two One-Sided Tests without scipy, plus minimal passing equivalence margin."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return {"n": n, "margin": float(margin), "p_tost": 1.0, "equivalent": False}
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    if se_d < 1e-12:
        eq = abs(mean_d) < margin
        return {
            "n": n,
            "margin": float(margin),
            "mean_diff": mean_d,
            "sd_diff": sd_d,
            "se_diff": se_d,
            "ci_90_lower": mean_d,
            "ci_90_upper": mean_d,
            "p_tost": 0.0 if eq else 1.0,
            "min_margin_90": abs(mean_d),
            "equivalent": bool(eq),
        }
    t_crit_90 = student_t_ppf(0.95, df)
    ci90_lo = mean_d - t_crit_90 * se_d
    ci90_hi = mean_d + t_crit_90 * se_d
    t_low = (mean_d - (-margin)) / se_d
    t_high = (margin - mean_d) / se_d
    p_low = 1.0 - student_t_cdf(t_low, df)
    p_high = 1.0 - student_t_cdf(t_high, df)
    p_tost = max(p_low, p_high)
    min_margin = max(abs(ci90_lo), abs(ci90_hi))
    return {
        "n": n,
        "margin": float(margin),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "ci_90_lower": float(ci90_lo),
        "ci_90_upper": float(ci90_hi),
        "p_lower": float(p_low),
        "p_upper": float(p_high),
        "p_tost": float(p_tost),
        "min_margin_for_p05": float(min_margin),
        "equivalent": bool(p_tost < 0.05),
    }


def tost_from_summary(
    mean_d: float, se_d: float, df: int, margin: float = 0.05
) -> Dict[str, float | bool | int]:
    """One-sample / cluster-level TOST using summary point estimate and SE."""
    t_crit_90 = student_t_ppf(0.95, df)
    ci90_lo = mean_d - t_crit_90 * se_d
    ci90_hi = mean_d + t_crit_90 * se_d
    t_low = (mean_d + margin) / se_d
    t_high = (margin - mean_d) / se_d
    p_tost = max(1.0 - student_t_cdf(t_low, df), 1.0 - student_t_cdf(t_high, df))
    return {
        "df": int(df),
        "margin": float(margin),
        "mean_diff": float(mean_d),
        "se_diff": float(se_d),
        "ci_90_lower": float(ci90_lo),
        "ci_90_upper": float(ci90_hi),
        "p_tost": float(p_tost),
        "min_margin_for_p05": float(max(abs(ci90_lo), abs(ci90_hi))),
        "equivalent": bool(p_tost < 0.05),
    }


def _avg_ranks(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg
        i = j + 1
    return ranks


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0.0 and dy > 0.0 else 0.0


def spearman_exact(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float | int]:
    """Spearman rho and exact two-sided permutation p-value (for small n <= 8)."""
    rx = _avg_ranks(xs)
    ry = _avg_ranks(ys)
    rho = _pearson(rx, ry)
    n = len(xs)
    extreme = 0
    total = 0
    for perm in itertools.permutations(ry):
        total += 1
        if abs(_pearson(rx, perm)) >= abs(rho) - 1e-12:
            extreme += 1
    return {"n": n, "rho": float(rho), "p_exact_two_sided": float(extreme / total)}


def wilson_ci_pure(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    """Return 95% Wilson binomial confidence interval [lo, hi] in pure Python."""
    if n <= 0:
        return None
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return [max(0.0, center - margin), min(1.0, center + margin)]


def holm_adjust_pure(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, cand)
        adjusted[orig_idx] = float(running_max)
    return adjusted


def exact_wilcoxon_pure(diffs: Sequence[float]) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value in pure NumPy + stdlib (no scipy)."""
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = int(nz.size)
    if m == 0:
        return 1.0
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
    dist_w = []
    for mask_bits in range(1 << m):
        w_val = sum(ranks[b] for b in range(m) if (mask_bits >> b) & 1)
        dist_w.append(w_val)
    n_ext = sum(1 for w in dist_w if min(w, total_w - w) <= min(w_obs, total_w - w_obs) + 1e-12)
    return min(1.0, float(n_ext / (1 << m)))


def paired_t_and_wilcoxon(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, object]:
    """Compute paired mean/SD delta, 95% t-CI, two-sided paired t p-value, and exact Wilcoxon p-value."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    n = int(d.size)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    df = max(1, n - 1)
    if se_d < 1e-12:
        p_t = 1.0 if abs(mean_d) < 1e-12 else 0.0
        t_ci = [mean_d, mean_d]
    else:
        t_stat = mean_d / se_d
        p_t = float(2.0 * (1.0 - student_t_cdf(abs(t_stat), df)))
        t_crit = student_t_ppf(0.975, df)
        t_ci = [float(mean_d - t_crit * se_d), float(mean_d + t_crit * se_d)]
    return {
        "n": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci_95_t": t_ci,
        "p_t_two_sided": p_t,
        "p_wilcoxon_exact": float(exact_wilcoxon_pure(d)),
        "wins_a_gt_b": int(np.sum(d > 1e-12)),
        "wins_a_lt_b": int(np.sum(d < -1e-12)),
    }


# ---------------------------------------------------------------------------
# Clustered binomial / control audits
# ---------------------------------------------------------------------------

def cluster_fpr_bootstrap(
    chip_flags_by_cluster: Sequence[Tuple[int, int]],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, object]:
    """Bootstrap FPR (%) resampling spatial clusters (anchors / independent sites).

    Parameters
    ----------
    chip_flags_by_cluster:
        Sequence of ``(n_flagged_chips, n_total_chips)`` per spatial cluster.
    """
    n_cl = len(chip_flags_by_cluster)
    flags = np.array([x[0] for x in chip_flags_by_cluster], dtype=np.float64)
    tots = np.array([x[1] for x in chip_flags_by_cluster], dtype=np.float64)
    k_tot = int(flags.sum())
    n_tot = int(tots.sum())
    rate = float(k_tot / n_tot) if n_tot > 0 else 0.0

    # Cluster-robust sandwich variance for ratio k/n across unequal cluster sizes
    if n_cl > 1 and n_tot > 0:
        mean_m = n_tot / float(n_cl)
        resids = flags - rate * tots
        var_cl = (n_cl / float(n_cl - 1)) * float(np.sum(resids ** 2)) / (float(n_cl * mean_m) ** 2)
        se_cl = math.sqrt(max(0.0, var_cl))
    else:
        se_cl = 0.0

    rng = np.random.default_rng(seed)
    boot_rates = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_cl, size=n_cl)
        boot_rates[b] = float(flags[idx].sum() / tots[idx].sum())
    ci_lo = float(np.percentile(boot_rates, 2.5))
    ci_hi = float(np.percentile(boot_rates, 97.5))

    # Naive Wilson CI assuming chip independence for direct comparison
    z = 1.959963984540054
    p = rate
    denom = 1.0 + z * z / n_tot
    center = (p + z * z / (2.0 * n_tot)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n_tot)) / n_tot) / denom
    naive_se = math.sqrt(p * (1.0 - p) / n_tot) if n_tot > 0 else 0.0
    deff = (se_cl / naive_se) ** 2 if naive_se > 1e-12 else 1.0

    return {
        "n_flagged": k_tot,
        "n_chips": n_tot,
        "n_clusters": n_cl,
        "fpr": rate,
        "cluster_se": se_cl,
        "cluster_boot_ci_95": [ci_lo, ci_hi],
        "naive_wilson_ci_95": [max(0.0, center - half), min(1.0, center + half)],
        "design_effect": float(deff),
    }


def apply_hierarchical_bootstrap_floor_to_drive_report(da_full: dict) -> dict:
    """Enforce the 2/(B+1) finite-sample floor on hierarchical bootstrap p-values and recompute Holm families."""
    import copy

    out = copy.deepcopy(da_full)

    def _floor_pair_block(block: dict) -> None:
        h = block.get("hierarchical_clusters_x_seeds")
        if not isinstance(h, dict):
            return
        n_boot = int(h.get("n_boot", 0) or 0)
        if n_boot <= 0:
            return
        floor_p = min(1.0, 2.0 / (float(n_boot) + 1.0))
        h["p_two_sided_floor"] = floor_p
        for p_key in ("pooled_p_two_sided", "site_mean_p_two_sided", "site39_mean_p_two_sided"):
            if p_key in h and h[p_key] is not None:
                h[p_key] = float(max(floor_p, float(h[p_key])))

    pairs = out.get("hierarchical_and_cluster_fpr_pairs") or {}
    for block in pairs.values():
        if isinstance(block, dict):
            _floor_pair_block(block)

    s42 = out.get("table_v_fixed_final_single_seed42") or {}
    for block in s42.values():
        if isinstance(block, dict):
            _floor_pair_block(block)

    t5_old = out.get("table_v_fixed_final_holm")
    if isinstance(t5_old, dict) and t5_old:
        t5_keys = [k for k in t5_old.keys() if k in pairs]
        if t5_keys:
            p_raws = [float(pairs[k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"]) for k in t5_keys]
            p_holms = holm_adjust_pure(p_raws)
            out["table_v_fixed_final_holm"] = {
                k: {"p_cl_raw": pr, "p_cl_holm": ph}
                for k, pr, ph in zip(t5_keys, p_raws, p_holms)
            }

    t6_old = out.get("table_vi_holm_primary")
    if isinstance(t6_old, dict) and t6_old:
        t6_keys = [k for k in t6_old.keys() if k in pairs]
        if t6_keys:
            iou_ps = [float(pairs[k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"]) for k in t6_keys]
            iou_hs = holm_adjust_pure(iou_ps)
            fpr_ps = [
                float(
                    (pairs[k].get("cluster_aware_fpr_tests") or {})
                    .get("clean_209", {})
                    .get("cluster_boot_p_two_sided", 1.0)
                )
                for k in t6_keys
            ]
            fpr_hs = holm_adjust_pure(fpr_ps)
            out["table_vi_holm_primary"] = {
                k: {"iou_p": ip, "iou_p_holm": ih, "clean209_boot_p": fp, "clean209_boot_p_holm": fh}
                for k, ip, ih, fp, fh in zip(t6_keys, iou_ps, iou_hs, fpr_ps, fpr_hs)
            }

    return out


def summarize_external_eval_ex_oman(ext_eval: dict) -> dict:
    """Compute ex-Oman external desert metrics, protocol tags, and per-checkpoint CIs from external_test_eval.json."""
    ckpts = ext_eval.get("checkpoints") or {}
    ex_omn_countries = ("ISR", "TUN", "MRT", "NAM", "PER")

    checkpoints_summary = {}
    for k, v in ckpts.items():
        bc = v.get("by_country") or {}
        tbr = v.get("test_by_region") or {}

        present_ex = [r for r in ex_omn_countries if r in bc and bc[r].get("pos_iou") is not None]
        ex_macro = (
            float(statistics.mean(float(bc[r]["pos_iou"]) for r in present_ex))
            if present_ex
            else None
        )
        tot_ex_pos_chips = sum(int(bc[r].get("n_pos", 0)) for r in present_ex)
        ex_chip_wt = (
            float(sum(float(bc[r]["pos_iou"]) * int(bc[r].get("n_pos", 0)) for r in present_ex) / tot_ex_pos_chips)
            if tot_ex_pos_chips > 0
            else None
        )
        present_ex_sites = [r for r in ex_omn_countries if r in tbr and tbr[r].get("point_iou") is not None]
        tot_ex_sites = sum(int(tbr[r].get("n_sites", 0)) for r in present_ex_sites)
        ex_site_wt = (
            float(sum(float(tbr[r]["point_iou"]) * int(tbr[r].get("n_sites", 0)) for r in present_ex_sites) / tot_ex_sites)
            if tot_ex_sites > 0
            else None
        )

        neg_ex_countries = [r for r in ex_omn_countries if r in bc and int(bc[r].get("n_neg", 0)) > 0]
        tot_ex_neg = sum(int(bc[r]["n_neg"]) for r in neg_ex_countries)
        ex_neg_fp_cnt = sum(
            int(round(float(bc[r]["neg_fpr5"]) * int(bc[r]["n_neg"])))
            for r in neg_ex_countries
            if bc[r].get("neg_fpr5") is not None
        )
        ex_neg_fpr5 = float(ex_neg_fp_cnt / tot_ex_neg) if tot_ex_neg > 0 else None
        ex_neg_fp_ha = float(sum(float(bc[r].get("neg_fp_area_ha") or 0.0) for r in neg_ex_countries))
        ex_neg_area_km2 = float(tot_ex_neg) * 6.5536
        ex_neg_fp_ha_100 = float(ex_neg_fp_ha / (ex_neg_area_km2 / 100.0)) if ex_neg_area_km2 > 0 else None

        checkpoints_summary[k] = {
            "dir_name": v.get("dir_name"),
            "ckpt_kind": v.get("ckpt_kind"),
            "norm_mode": v.get("norm_mode"),
            "arch": v.get("arch"),
            "bands": v.get("bands"),
            "pos_iou": v["test_point_iou"],
            "ci_lower": v["test_ci_lower"],
            "ci_upper": v["test_ci_upper"],
            "all_iou": v["test_all_pooled_iou"],
            "all_ap": v["test_all_pixel_ap"],
            "fpr5": v["neg_chip_fp_rate"],
            "fp_area_ha": v["neg_fp_area_ha"],
            "true_ha": v["footprint_total_true_ha"],
            "pred_ha": v["footprint_total_pred_ha"],
            "pred_true_ratio": round(v["footprint_total_pred_ha"] / max(1e-9, v["footprint_total_true_ha"]), 4),
            "ex_oman_country_macro_pos_iou": ex_macro,
            "ex_oman_chip_weighted_pos_iou": ex_chip_wt,
            "ex_oman_site_weighted_pos_iou": ex_site_wt,
            "ex_oman_neg_fpr5": ex_neg_fpr5,
            "ex_oman_neg_fp_area_ha": ex_neg_fp_ha,
            "ex_oman_neg_fp_area_ha_per_100km2": ex_neg_fp_ha_100,
            "by_region": {rk: round(rv["point_iou"], 4) for rk, rv in tbr.items()},
            "by_region_ci": {
                rk: {
                    "point_iou": round(float(rv["point_iou"]), 4),
                    "ci_lower": round(float(rv["ci_lower"]), 4),
                    "ci_upper": round(float(rv["ci_upper"]), 4),
                    "n_sites": int(rv.get("n_sites", 0)),
                    "n_chips": int(rv.get("n_chips", 0)),
                }
                for rk, rv in tbr.items()
            },
        }

    # Aggregate both multi-seed groups and key singletons for complete auditability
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
        group_defs.append((gname, list(mg[gname].get("members") or [])))

    cohort_table = {}
    for gname, members in group_defs:
        recs = [checkpoints_summary[m] for m in members if m in checkpoints_summary]
        if not recs:
            continue
        all_countries = ("ISR", "TUN", "MRT", "NAM", "PER", "OMN")
        by_country_mean = {}
        for rc in all_countries:
            vals = [r["by_region"][rc] for r in recs if rc in r["by_region"]]
            if vals:
                by_country_mean[rc] = float(statistics.mean(vals))
        cohort_table[gname] = {
            "n_seeds": len(recs),
            "members": [m for m in members if m in checkpoints_summary],
            "ckpt_kinds": sorted({str(r["ckpt_kind"]) for r in recs}),
            "norm_modes": sorted({str(r["norm_mode"]) for r in recs}),
            "pos_iou_mean": float(statistics.mean(r["pos_iou"] for r in recs)),
            "pos_iou_sd": float(statistics.stdev(r["pos_iou"] for r in recs)) if len(recs) > 1 else None,
            "mean_ckpt_site_ci_95": [
                float(statistics.mean(r["ci_lower"] for r in recs)),
                float(statistics.mean(r["ci_upper"] for r in recs)),
            ],
            "all_iou_mean": float(statistics.mean(r["all_iou"] for r in recs)),
            "all_ap_mean": float(statistics.mean(r["all_ap"] for r in recs)),
            "fpr5_mean": float(statistics.mean(r["fpr5"] for r in recs)),
            "pred_true_ratio_mean": float(statistics.mean(r["pred_true_ratio"] for r in recs)),
            "ex_oman_country_macro_pos_iou_mean": float(statistics.mean(r["ex_oman_country_macro_pos_iou"] for r in recs if r["ex_oman_country_macro_pos_iou"] is not None)),
            "ex_oman_chip_weighted_pos_iou_mean": float(statistics.mean(r["ex_oman_chip_weighted_pos_iou"] for r in recs if r["ex_oman_chip_weighted_pos_iou"] is not None)),
            "ex_oman_site_weighted_pos_iou_mean": float(statistics.mean(r["ex_oman_site_weighted_pos_iou"] for r in recs if r["ex_oman_site_weighted_pos_iou"] is not None)),
            "ex_oman_neg_fpr5_mean": float(statistics.mean(r["ex_oman_neg_fpr5"] for r in recs if r["ex_oman_neg_fpr5"] is not None)),
            "ex_oman_neg_fp_area_ha_per_100km2_mean": float(statistics.mean(r["ex_oman_neg_fp_area_ha_per_100km2"] for r in recs if r["ex_oman_neg_fp_area_ha_per_100km2"] is not None)),
            "by_country_mean_pos_iou": by_country_mean,
        }

    return {
        "ex_oman_countries": list(ex_omn_countries),
        "ex_oman_positive_chips": 29,
        "ex_oman_negative_chips": 32,
        "limitation_note": (
            "Pooled pixel-level ex-Oman Pos-IoU and joint complex x seed bootstrap CIs require Drive .npz "
            "prediction masks; locally, ex-Oman country-macro Pos-IoU (5 countries), chip-weighted Pos-IoU "
            "(29 pos chips), site-weighted Pos-IoU (13 non-Oman complexes), and exact ex-Oman FPR@5 / FP area "
            "(32 neg chips) are computed directly from external_test_eval.json alongside per-checkpoint "
            "protocol tags (final vs best) and site-bootstrap CIs."
        ),
        "checkpoints_summary": checkpoints_summary,
        "cohort_table": cohort_table,
    }


# ---------------------------------------------------------------------------
# Main audit orchestration
# ---------------------------------------------------------------------------

def run_cpu_statistical_audits(
    repo_root: str | Path = ".",
    output_path: str | Path = "experiments/logs/cpu_supplemental_audits.json",
) -> dict:
    """Compute all zero-GPU Round 2 statistical, control, and regional audits."""
    root = Path(repo_root)
    logs = root / "experiments/logs"
    man = json.loads((root / "data/processed/chips/manifest.json").read_text(encoding="utf-8"))
    dlock = json.loads((root / "data/processed/chips/dataset_lock.json").read_text(encoding="utf-8"))

    # 1. Manifest site-overlap reconciliation
    site_accounting = {}
    for sp in ("source", "train", "val", "test"):
        sub = [c for c in man if c.get("split") == sp]
        all_s = {c["site_id"] for c in sub}
        pos_s = {c["site_id"] for c in sub if c.get("is_positive")}
        neg_s = {c["site_id"] for c in sub if not c.get("is_positive")}
        site_accounting[sp] = {
            "total_chips": len(sub),
            "pos_chips": sum(1 for c in sub if c.get("is_positive")),
            "neg_chips": sum(1 for c in sub if not c.get("is_positive")),
            "unique_sites_total": len(all_s),
            "pos_sites": len(pos_s),
            "neg_sites": len(neg_s),
            "dual_role_overlap_sites": len(pos_s & neg_s),
        }

    # 2. Symmetric DZ vs EG-utility vs EG-small GT breakdown and DZ 2018-cutoff check
    eg_util_ids = {"test_10916", "test_10931", "test_10951", "test_62848"}
    curated_geo = json.loads((root / "data/splits/test_curated_2022.geojson").read_text(encoding="utf-8"))
    geo_props = {f"test_{f['properties'].get('unique_id')}": f["properties"] for f in curated_geo["features"]}

    dz_records = []
    eg_records = []
    pos_by_site: Dict[str, dict] = {}
    for c in man:
        if c.get("split") != "test" or not c.get("is_positive"):
            continue
        sid = c["site_id"]
        area_ha = float(c.get("panel_pixel_fraction", 0.0) * 65536 * 0.01)
        rec = pos_by_site.setdefault(
            sid,
            {
                "site_id": sid,
                "region": c.get("region"),
                "n_chips": 0,
                "gt_ha": 0.0,
                "confidence": geo_props.get(sid, {}).get("confidence"),
                "install_da": geo_props.get(sid, {}).get("install_da"),
            },
        )
        rec["n_chips"] += 1
        rec["gt_ha"] += area_ha

    for sid, rec in sorted(pos_by_site.items()):
        rec["gt_ha"] = round(rec["gt_ha"], 2)
        if rec["region"] == "DZ":
            dz_records.append(rec)
        else:
            rec["eg_stratum"] = "utility" if sid in eg_util_ids else "small_conf_b"
            eg_records.append(rec)

    dz_areas = sorted(r["gt_ha"] for r in dz_records)
    eg_util_areas = sorted(r["gt_ha"] for r in eg_records if r["eg_stratum"] == "utility")
    eg_small_areas = sorted(r["gt_ha"] for r in eg_records if r["eg_stratum"] == "small_conf_b")
    total_gt_ha = sum(dz_areas) + sum(eg_util_areas) + sum(eg_small_areas)
    dz_install_summary = {}
    for r in dz_records:
        dt = str(r["install_da"] or "")
        dz_install_summary[dt] = dz_install_summary.get(dt, 0) + 1

    # 3. Load v2 JSON run logs for control exclusion (209/208) + anchor-clustered FPR + Fixed-Final
    neg_man = [c for c in man if c.get("split") == "test" and not c.get("is_positive")]
    # Spatial cluster unit for controls: site_id (groups 60 adjacent into 12 anchors, leaves 150 pure-neg distinct)
    neg_cluster_map = {c["chip_id"]: c["site_id"] for c in neg_man}
    adj_chips = [c for c in neg_man if c.get("stratum") == "hard_negative_adjacent"]

    def _summarize_runs_controls(runs: List[dict], label: str) -> dict:
        n_runs = len(runs)
        all_210, cln_209, cln_55537, cln_208, bar_94, ant_56, p150, non_bar_116, fin_210 = [], [], [], [], [], [], [], [], []
        adj_cluster_rates = []
        all_cluster_rates = []
        adj_cluster_info = None
        all_cluster_info = None
        for r in runs:
            flagged_ids = {f["chip_id"] for f in r.get("flagged_neg_chips", [])}
            all_210.append(len(flagged_ids) / 210.0)
            cln_209.append(len(flagged_ids - {"test_30042_chip0001"}) / 209.0)
            cln_55537.append(len(flagged_ids - {"test_55537_chip0005"}) / 209.0)
            cln_208.append(len(flagged_ids - {"test_30042_chip0001", "test_55537_chip0005"}) / 208.0)
            bar_94.append(r.get("neg_fp_rate_pure_barren", 0.0))
            st = r.get("neg_fp_by_stratum", {})
            ant_56_k = st.get("desert_agriculture", {}).get("n_fp_chips", 0) + st.get("arid_settlements_roads", {}).get("n_fp_chips", 0)
            adj_60_k = st.get("hard_negative_adjacent", {}).get("n_fp_chips", 0)
            ant_56.append(ant_56_k / 56.0)
            p150.append((r.get("neg_chip_fp_count", 0) - adj_60_k) / 150.0)
            non_bar_116.append((ant_56_k + adj_60_k) / 116.0)
            fin = r.get("final_epoch_metrics") or {}
            if "neg_chip_fp_rate" in fin and fin["neg_chip_fp_rate"] is not None:
                fin_210.append(float(fin["neg_chip_fp_rate"]))

            # Compute anchor-clustered FPR stats per run (averaged across seeds, plus seed=42 representative)
            cl_adj: Dict[str, List[int]] = {}
            for c in adj_chips:
                sid = c["site_id"]
                cl_adj.setdefault(sid, [0, 0])
                cl_adj[sid][1] += 1
                if c["chip_id"] in flagged_ids:
                    cl_adj[sid][0] += 1
            adj_info = cluster_fpr_bootstrap(list(cl_adj.values()), n_boot=3000, seed=42)
            cl_all: Dict[str, List[int]] = {}
            for c in neg_man:
                sid = neg_cluster_map[c["chip_id"]]
                cl_all.setdefault(sid, [0, 0])
                cl_all[sid][1] += 1
                if c["chip_id"] in flagged_ids:
                    cl_all[sid][0] += 1
            all_info = cluster_fpr_bootstrap(list(cl_all.values()), n_boot=3000, seed=42)
            adj_cluster_rates.append(adj_info["cluster_boot_ci_95"])
            all_cluster_rates.append(all_info["cluster_boot_ci_95"])
            if r.get("seed", 42) == 42 or adj_cluster_info is None:
                adj_cluster_info = adj_info
                all_cluster_info = all_info

        return {
            "label": label,
            "n_runs": n_runs,
            "best_val_fpr5_all_210": float(statistics.mean(all_210)),
            "best_val_fpr5_clean_209_excl_30042": float(statistics.mean(cln_209)),
            "best_val_fpr5_clean_209_excl_55537": float(statistics.mean(cln_55537)),
            "best_val_fpr5_clean_208_excl_both": float(statistics.mean(cln_208)),
            "best_val_fpr5_pure_150": float(statistics.mean(p150)),
            "best_val_fpr5_pure_barren_94": float(statistics.mean(bar_94)),
            "best_val_fpr5_pure_anthro_56": float(statistics.mean(ant_56)),
            "best_val_fpr5_nonbarren_plus_adj_116": float(statistics.mean(non_bar_116)),
            "final_ep_fpr5_all_210": float(statistics.mean(fin_210)) if fin_210 else None,
            "seed42_or_rep_adj_60_clustered": adj_cluster_info,
            "seed42_or_rep_all_210_clustered": all_cluster_info,
            "mean_adj_cluster_ci_95": [
                float(statistics.mean(x[0] for x in adj_cluster_rates)),
                float(statistics.mean(x[1] for x in adj_cluster_rates)),
            ],
            "mean_all_cluster_ci_95": [
                float(statistics.mean(x[0] for x in all_cluster_rates)),
                float(statistics.mean(x[1] for x in all_cluster_rates)),
            ],
        }

    ad = json.loads((logs / "adaptation_results.json").read_text(encoding="utf-8"))
    dc = json.loads((logs / "dinov2_controls_ep30.json").read_text(encoding="utf-8"))
    ut = json.loads((logs / "unet_target_sweep_results.json").read_text(encoding="utf-8"))
    s50 = json.loads((logs / "unet_source_ft_ep50.json").read_text(encoding="utf-8"))
    t50 = json.loads((logs / "ten_seed_dinov2_20_ep50.json").read_text(encoding="utf-8"))
    t50c = json.loads((logs / "ten_seed_dinov2_20_ep50_cosine.json").read_text(encoding="utf-8"))
    t80 = json.loads((logs / "ablation_dinov2_20_ep80_const.json").read_text(encoding="utf-8"))
    t30_7 = json.loads((logs / "ten_seed_dinov2_20_ep30.json").read_text(encoding="utf-8"))
    tsft_7 = json.loads((logs / "ten_seed_unet_source_ft_20.json").read_text(encoding="utf-8"))
    tsft_c = json.loads((logs / "ablation_source_ft_20_const.json").read_text(encoding="utf-8"))
    ttgt_7 = json.loads((logs / "ten_seed_unet_target_20.json").read_text(encoding="utf-8"))
    tta = json.loads((logs / "source_unet_tta.json").read_text(encoding="utf-8"))["conditions"]

    # Reconcile ep30 10-seed with dinov2_controls_ep30 (matching auc_bootstrap_report & Table IX = 4.52%)
    t30_10 = t30_7 + [r for r in dc if r["site_count"] == 20]
    tsft_10 = tsft_7 + [r for r in s50 if r["site_count"] == 20]
    ttgt_10 = ttgt_7 + [r for r in ut if r["site_count"] == 20]

    control_audit = {
        "dinov2_lora_all_3s": _summarize_runs_controls([r for r in ad if r["variant"] == "dinov2_lora" and r["site_count"] == "all"], "DINOv2-LoRA (All, 3s)"),
        "dinov2_lora_20_3s": _summarize_runs_controls([r for r in ad if r["variant"] == "dinov2_lora" and r["site_count"] == 20], "DINOv2-LoRA (20, 3s)"),
        "dinov2_ctrl_all_3s": _summarize_runs_controls([r for r in dc if r["site_count"] == "all"], "DINOv2-Ctrl (All, 3s)"),
        "dinov2_probe_all_3s": _summarize_runs_controls([r for r in ad if r["variant"] == "dinov2_probe" and r["site_count"] == "all"], "DINOv2-ConvProbe (All, 3s)"),
        "prithvi_6b_lora_all_3s": _summarize_runs_controls([r for r in ad if r["variant"] == "prithvi_6b_lora" and r["site_count"] == "all"], "Prithvi-6B LoRA (All, 3s)"),
        "prithvi_rgb_lora_all_3s": _summarize_runs_controls([r for r in ad if r["variant"] == "prithvi_rgb_lora" and r["site_count"] == "all"], "Prithvi-RGB LoRA (All, 3s)"),
        "prithvi_6b_probe_all_3s": _summarize_runs_controls([r for r in ad if r["variant"] == "prithvi_6b_probe" and r["site_count"] == "all"], "Prithvi-6B Probe (All, 3s)"),
        "unet_target_all_3s": _summarize_runs_controls([r for r in ut if r["site_count"] == "all"], "Target U-Net (All, 3s)"),
        "source_ft_20_50ep_3s": _summarize_runs_controls([r for r in s50 if r["site_count"] == 20], "Source-FT U-Net (20, 50ep cos, 3s)"),
        "dinov2_20_ep30_10s": _summarize_runs_controls(t30_10, "DINOv2-LoRA (20, 30ep const, 10s)"),
        "dinov2_20_ep50_10s": _summarize_runs_controls(t50, "DINOv2-LoRA (20, 50ep const, 10s)"),
        "dinov2_20_ep50_cos_10s": _summarize_runs_controls(t50c, "DINOv2-LoRA (20, 50ep cos, 10s)"),
        "dinov2_20_ep80_10s": _summarize_runs_controls(t80, "DINOv2-LoRA (20, 80ep const, 10s)"),
        "source_ft_20_cos_10s": _summarize_runs_controls(tsft_10, "Source-FT U-Net (20, 50ep cos, 10s)"),
        "source_ft_20_const_10s": _summarize_runs_controls(tsft_c, "Source-FT U-Net (20, 50ep const, 10s)"),
        "unet_target_20_cos_10s": _summarize_runs_controls(ttgt_10, "Target U-Net (20, 50ep cos, 10s)"),
        "source_unet_source_welford": _summarize_runs_controls([tta["source_welford_base"]], "Source U-Net (Source-Welford, 0 steps)"),
        "source_unet_target_welford": _summarize_runs_controls([tta["target_welford_base"]], "Source U-Net (Target-Welford, 0 steps)"),
        "source_unet_adabn": _summarize_runs_controls([tta["source_welford_adabn"]], "Source U-Net (Src-Welford+AdaBN)"),
        "source_unet_tent": _summarize_runs_controls([tta["source_welford_tent"]], "Source U-Net (Src-Welford+TENT)"),
        "source_unet_tgt_adabn": _summarize_runs_controls([tta["target_welford_adabn"]], "Source U-Net (Tgt-Welford+AdaBN)"),
        "source_unet_tgt_tent": _summarize_runs_controls([tta["target_welford_tent"]], "Source U-Net (Tgt-Welford+TENT)"),
    }

    # Check flagged_control_details.json per-chip 5-model details for 30042_chip0001, 55537_chip0005, and 8120_chip0003
    fcd = json.loads((logs / "flagged_control_details.json").read_text(encoding="utf-8"))
    anomaly_details = {
        item["chip_id"]: item
        for item in fcd.get("flagged_chips", [])
        if item.get("chip_id") in {"test_30042_chip0001", "test_55537_chip0005", "test_8120_chip0003"}
    }

    # Build frozen control adjudication & curation lock referencing manifest ee8a3c5d...
    import hashlib
    def _sha_list(items: List[str]) -> str:
        return hashlib.sha256(json.dumps(sorted(items), ensure_ascii=True).encode("utf-8")).hexdigest()

    barren_strata = {"quartz_sand_dunes", "rocky_hamada", "salt_flats_sabkha"}
    anthro_strata = {"desert_agriculture", "arid_settlements_roads"}
    barren_94_ids = sorted(c["chip_id"] for c in neg_man if c.get("stratum") in barren_strata)
    anthro_56_ids = sorted(c["chip_id"] for c in neg_man if c.get("stratum") in anthro_strata)
    adj_60_ids = sorted(c["chip_id"] for c in neg_man if c.get("stratum") == "hard_negative_adjacent")
    excluded_known_pv = ["test_30042_chip0001"]
    uncertain_adj_anthro = ["test_55537_chip0005", "test_8120_chip0003"]
    all_210_ids = sorted(c["chip_id"] for c in neg_man)
    clean_209_ids = sorted(cid for cid in all_210_ids if cid not in excluded_known_pv)
    strict_208_ids = sorted(cid for cid in clean_209_ids if cid != "test_55537_chip0005")
    pos_39_sites = sorted({c["site_id"] for c in man if c.get("split") == "test" and c.get("is_positive")})
    control_adjudication_lock = {
        "base_manifest_sha256": dlock["manifest_sha256"],
        "curated_geojson_path": "data/splits/test_curated_2022.geojson",
        "curation_rules": {
            "step_1_spatial_dedup": "Drop redundant co-located polygons sharing canonical Siwa footprint (30045, 30046, 30048, 30049, 30051, 30063 -> retain canonical 30042).",
            "step_2_non_pv_visual_exclusion": "Drop polygon verified as non-PV land cover in 2022 imagery regardless of confidence/date (test_10942 conf=C wetland). Retain conf=D test_64566 (<2016-06) and conf=C DZ polygons visually corresponding to mapped solar arrays.",
            "step_3_commissioning_cutoff": "Drop polygons with explicit install_da > 2018-08-31 post-cutoff incomplete status (test_10922 install_da=2018-10-13 Benban); retain <=2018-07-30 (e.g. test_8109) and undated conf=B arrays verified on 2022 imagery.",
            "step_4_footprint_threshold": "Assign curated features with panel_pixel_fraction >= 0.001 (65 px) to positive evaluation sites (39 sites / 46 chips / 33 clusters <2.5 km) and sub-threshold anchors (7 EG + 5 DZ = 12 anchors) to adjacent buffer controls (60 chips).",
        },
        "adjudicated_control_roles": {
            "test_30042_chip0001": "confirmed_expanded_pv_excluded_in_209_primary",
            "test_55537_chip0005": "uncertain_suez_rectilinear_compound_retained_in_209_excluded_in_208_never_mixed_with_barren94",
            "test_8120_chip0003": "uncertain_dz_adjacent_compound_in_adj60_never_mixed_with_barren94",
        },
        "denominators": {
            "pos_test_sites": {"count": len(pos_39_sites), "sha256": _sha_list(pos_39_sites), "site_ids": pos_39_sites},
            "primary_clean_209": {"count": len(clean_209_ids), "sha256": _sha_list(clean_209_ids), "excluded": excluded_known_pv},
            "strict_clean_208": {"count": len(strict_208_ids), "sha256": _sha_list(strict_208_ids), "excluded": ["test_30042_chip0001", "test_55537_chip0005"]},
            "unfiltered_210": {"count": len(all_210_ids), "sha256": _sha_list(all_210_ids)},
            "confirmed_barren_94": {"count": len(barren_94_ids), "sha256": _sha_list(barren_94_ids), "strata": sorted(barren_strata)},
            "confirmed_pure_anthro_56": {"count": len(anthro_56_ids), "sha256": _sha_list(anthro_56_ids), "strata": sorted(anthro_strata)},
            "adjacent_hard_negatives_60": {"count": len(adj_60_ids), "sha256": _sha_list(adj_60_ids), "n_anchors": 12},
        },
    }
    adj_lock_path = root / "data/splits/control_adjudication_v2.json"
    adj_lock_path.write_text(json.dumps(control_adjudication_lock, indent=2), encoding="utf-8")

    # 4. Fixed-Final FPR ratios cleanly computed
    dino_all_fin_fpr = control_audit["dinov2_lora_all_3s"]["final_ep_fpr5_all_210"]
    tgt_all_fin_fpr = control_audit["unet_target_all_3s"]["final_ep_fpr5_all_210"]
    fixed_final_ratios = {
        "all_113_sites_3s": {
            "dinov2_lora_fin_fpr5": dino_all_fin_fpr,
            "target_unet_fin_fpr5": tgt_all_fin_fpr,
            "ratio_target_over_dinov2": tgt_all_fin_fpr / dino_all_fin_fpr,
            "best_val_ratio": control_audit["unet_target_all_3s"]["best_val_fpr5_all_210"] / control_audit["dinov2_lora_all_3s"]["best_val_fpr5_all_210"],
        },
        "20_sites_10s": {
            "target_unet_fin_fpr5": control_audit["unet_target_20_cos_10s"]["final_ep_fpr5_all_210"],
            "dinov2_30_fin_fpr5": control_audit["dinov2_20_ep30_10s"]["final_ep_fpr5_all_210"],
            "dinov2_50_const_fin_fpr5": control_audit["dinov2_20_ep50_10s"]["final_ep_fpr5_all_210"],
            "dinov2_50_cos_fin_fpr5": control_audit["dinov2_20_ep50_cos_10s"]["final_ep_fpr5_all_210"],
            "dinov2_80_const_fin_fpr5": control_audit["dinov2_20_ep80_10s"]["final_ep_fpr5_all_210"],
            "ratios_target_over_dinov2": {
                "ep30_const": control_audit["unet_target_20_cos_10s"]["final_ep_fpr5_all_210"] / control_audit["dinov2_20_ep30_10s"]["final_ep_fpr5_all_210"],
                "ep50_const": control_audit["unet_target_20_cos_10s"]["final_ep_fpr5_all_210"] / control_audit["dinov2_20_ep50_10s"]["final_ep_fpr5_all_210"],
                "ep50_cos": control_audit["unet_target_20_cos_10s"]["final_ep_fpr5_all_210"] / control_audit["dinov2_20_ep50_cos_10s"]["final_ep_fpr5_all_210"],
                "ep80_const": control_audit["unet_target_20_cos_10s"]["final_ep_fpr5_all_210"] / control_audit["dinov2_20_ep80_10s"]["final_ep_fpr5_all_210"],
            },
        },
    }

    # 5. TOST equivalence & Spearman permutation checks
    def _pair_diffs(a_runs: List[dict], b_runs: List[dict]) -> Tuple[List[float], List[float]]:
        a_map = {r["seed"]: r for r in a_runs}
        b_map = {r["seed"]: r for r in b_runs}
        seeds = sorted(set(a_map) & set(b_map))
        best_d = [float(a_map[s]["test_point_iou"] - b_map[s]["test_point_iou"]) for s in seeds]
        fin_d = [
            float(a_map[s]["final_epoch_metrics"]["test_point_iou"] - b_map[s]["final_epoch_metrics"]["test_point_iou"])
            for s in seeds
        ]
        return best_d, fin_d

    tost_results = {}
    for cname, ra, rb in [
        ("dinov2_80_const_vs_sft_50_cos_10s", t80, tsft_10),
        ("dinov2_80_const_vs_sft_50_const_10s", t80, tsft_c),
        ("dinov2_50_const_vs_sft_50_cos_10s", t50, tsft_10),
        ("dinov2_50_const_vs_target_50_cos_10s", t50, ttgt_10),
        ("dinov2_80_const_vs_target_50_cos_10s", t80, ttgt_10),
        ("dinov2_all_3s_vs_target_all_3s", [r for r in ad if r["variant"] == "dinov2_lora" and r["site_count"] == "all"], [r for r in ut if r["site_count"] == "all"]),
    ]:
        bd, fd = _pair_diffs(ra, rb)
        tost_results[cname] = {
            "best_val_tost_05": tost_pure(bd, margin=0.05),
            "best_val_tost_10": tost_pure(bd, margin=0.10),
            "final_ep_tost_05": tost_pure(fd, margin=0.05),
            "final_ep_tost_10": tost_pure(fd, margin=0.10),
        }

    # Add 33-cluster TOST approximation at 113 sites (s=42 paired_comparisons.json cluster CI)
    pc = json.loads((logs / "paired_comparisons.json").read_text(encoding="utf-8"))
    cl_dt = pc["cluster_sensitivity_2_5km"]["dinov2_lora_vs_unet_target_resnet50"]
    # Estimate normal SE from 95% percentile CI width / (2 * 1.96)
    cl_se_approx = (cl_dt["ci_upper_percentile"] - cl_dt["ci_lower_percentile"]) / (2.0 * 1.959963984540054)
    tost_results["dinov2_vs_target_all_s42_33cluster_approx"] = {
        "point_diff": cl_dt["point_diff"],
        "bca_ci_95": [cl_dt["ci_lower"], cl_dt["ci_upper"]],
        "percentile_ci_95": [cl_dt["ci_lower_percentile"], cl_dt["ci_upper_percentile"]],
        "p_bca": cl_dt["p_value_two_sided"],
        "p_percentile": cl_dt["p_value_percentile"],
        "tost_05": tost_from_summary(cl_dt["point_diff"], cl_se_approx, df=32, margin=0.05),
        "tost_10": tost_from_summary(cl_dt["point_diff"], cl_se_approx, df=32, margin=0.10),
        "tost_15": tost_from_summary(cl_dt["point_diff"], cl_se_approx, df=32, margin=0.15),
    }

    # Spearman exact checks (10-seed n=7 + zero-step n=6)
    ten_seed_pairs = []
    for name, runs_list in [
        ("dinov2_30_const", t30_10),
        ("dinov2_50_const", t50),
        ("dinov2_50_cos", t50c),
        ("dinov2_80_const", t80),
        ("sft_50_cos", tsft_10),
        ("sft_50_const", tsft_c),
        ("target_50_cos", ttgt_10),
    ]:
        v = sum(r.get("best_val_iou", r.get("best_val_iou_micro", 0.0)) for r in runs_list) / 10.0
        t = sum(r["test_point_iou"] for r in runs_list) / 10.0
        ten_seed_pairs.append({"name": name, "ma_val_iou": v, "test_iou": t})

    vs = json.loads((logs / "source_unet_val_selection.json").read_text(encoding="utf-8"))
    val_conds = [c for c in vs.get("conditions", {}).values() if not c.get("condition", "").endswith("blue_zeroed")]
    # Wait: check exact non-collapsed conditions used in rho = +0.3143
    vs_pairs = [
        {
            "condition": k,
            "ma_val_all_iou": v["val"]["val_all_pooled_iou"],
            "test_iou": v["test"]["test_point_iou"],
        }
        for k, v in vs.get("conditions", {}).items()
        if "blue_zeroed" not in k and "exact_66" not in k
    ]
    spearman_checks = {
        "ten_seed_best_val_n7": spearman_exact(
            [x["ma_val_iou"] for x in ten_seed_pairs],
            [x["test_iou"] for x in ten_seed_pairs],
        ),
        "ten_seed_pairs": ten_seed_pairs,
        "zero_step_val_selection_n6": spearman_exact(
            [x["ma_val_all_iou"] for x in vs_pairs],
            [x["test_iou"] for x in vs_pairs],
        ),
        "zero_step_pairs": vs_pairs,
    }

    # 6. Historical v1 (777-chip, 1356ef29ca34) vs v2 (1,629-chip, ee8a3c5d) ledger
    v1_dir = root / "archive/v1_pre_bundle_20261130"
    v1_comparison = {}
    if (v1_dir / "data_old/data/processed/chips/dataset_lock.json").exists():
        v1_lock = json.loads((v1_dir / "data_old/data/processed/chips/dataset_lock.json").read_text(encoding="utf-8"))
        v1_logs = v1_dir / "experiments/logs"
        v1_us = json.loads((v1_logs / "unet_source_results.json").read_text(encoding="utf-8"))
        v1_sft50 = json.loads((v1_logs / "unet_source_ft_ep50.json").read_text(encoding="utf-8"))
        v1_sft30 = json.loads((v1_logs / "unet_source_ft_ep30.json").read_text(encoding="utf-8"))
        v1_tgt = json.loads((v1_logs / "unet_target_sweep_results.json").read_text(encoding="utf-8"))
        v1_ad = json.loads((v1_logs / "adaptation_results.json").read_text(encoding="utf-8"))

        def _m(rows, b, key="test_point_iou"):
            vals = [r[key] for r in rows if str(r.get("site_count")) == str(b)]
            return float(statistics.mean(vals)) if vals else None

        v1_comparison = {
            "v1_total_chips": v1_lock["total_chips"],
            "v1_manifest_sha256": v1_lock["manifest_sha256"],
            "v1_splits": v1_lock["splits"],
            "v2_total_chips": dlock["total_chips"],
            "v2_manifest_sha256": dlock["manifest_sha256"],
            "v2_splits": dlock["splits"],
            "metrics_v1_vs_v2": {
                "source_unet_zero_shot": {"v1": v1_us["test_point_iou"], "v2": json.loads((logs / "unet_source_results.json").read_text())["test_point_iou"]},
                "source_unet_source_val": {"v1": v1_us["source_val_iou"], "v2": json.loads((logs / "unet_source_results.json").read_text())["source_val_iou"]},
                "source_ft_5_50ep": {"v1": _m(v1_sft50, 5), "v2": _m(s50, 5)},
                "source_ft_20_50ep": {"v1": _m(v1_sft50, 20), "v2": _m(s50, 20)},
                "source_ft_20_30ep": {"v1": _m(v1_sft30, 20), "v2": _m(json.loads((logs / "unet_source_ft_ep30.json").read_text()), 20)},
                "target_unet_all": {"v1": _m(v1_tgt, "all"), "v2": _m(ut, "all")},
                "dinov2_lora_5": {"v1": _m([r for r in v1_ad if r["variant"] == "dinov2_lora"], 5), "v2": _m([r for r in ad if r["variant"] == "dinov2_lora"], 5)},
                "dinov2_lora_20": {"v1": _m([r for r in v1_ad if r["variant"] == "dinov2_lora"], 20), "v2": _m([r for r in ad if r["variant"] == "dinov2_lora"], 20)},
                "dinov2_lora_all": {"v1": _m([r for r in v1_ad if r["variant"] == "dinov2_lora"], "all"), "v2": _m([r for r in ad if r["variant"] == "dinov2_lora"], "all")},
            },
        }

    # 7. Check paired deltas (primary archive vs control archive)
    sf50_5 = {r["seed"]: r["test_point_iou"] for r in s50 if r["site_count"] == 5}
    d5_pri = {r["seed"]: r["test_point_iou"] for r in ad if r["variant"] == "dinov2_lora" and r["site_count"] == 5}
    d5_ctr = {r["seed"]: r["test_point_iou"] for r in dc if r["site_count"] == 5}
    u5_pri = {r["seed"]: r["test_point_iou"] for r in ut if r["site_count"] == 5}
    utc = json.loads((logs / "unet_target_controls_ep50.json").read_text(encoding="utf-8"))
    u5_ctr = {r["seed"]: r["test_point_iou"] for r in utc if r["site_count"] == 5}
    paired_archive_reconciliation = {
        "primary_archive_5_dinov2_minus_target": {
            "mean": float(statistics.mean(d5_pri[s] - u5_pri[s] for s in (7, 42, 2024))),
            "sd": float(statistics.stdev(d5_pri[s] - u5_pri[s] for s in (7, 42, 2024))),
        },
        "control_archive_5_dinov2_minus_target": {
            "mean": float(statistics.mean(d5_ctr[s] - u5_ctr[s] for s in (7, 42, 2024))),
            "sd": float(statistics.stdev(d5_ctr[s] - u5_ctr[s] for s in (7, 42, 2024))),
        },
        "primary_archive_5_dinov2_minus_source_ft50": {
            "mean": float(statistics.mean(d5_pri[s] - sf50_5[s] for s in (7, 42, 2024))),
            "sd": float(statistics.stdev(d5_pri[s] - sf50_5[s] for s in (7, 42, 2024))),
        },
        "control_archive_5_dinov2_minus_source_ft50": {
            "mean": float(statistics.mean(d5_ctr[s] - sf50_5[s] for s in (7, 42, 2024))),
            "sd": float(statistics.stdev(d5_ctr[s] - sf50_5[s] for s in (7, 42, 2024))),
        },
        "all_113_s42_percentile_vs_bca": {
            k: {
                "point_diff": v["point_diff"],
                "bca_ci": [v["ci_lower"], v["ci_upper"]],
                "percentile_ci": [v["ci_lower_percentile"], v["ci_upper_percentile"]],
                "p_bca": v["p_value_two_sided"],
                "p_holm": v["p_value_holm"],
            }
            for k, v in pc["comparisons"].items()
        },
        "cluster_33_s42_percentile_vs_bca": {
            k: {
                "point_diff": v["point_diff"],
                "bca_ci": [v["ci_lower"], v["ci_upper"]],
                "percentile_ci": [v["ci_lower_percentile"], v["ci_upper_percentile"]],
                "p_bca": v["p_value_two_sided"],
                "p_holm": v["p_value_holm"],
            }
            for k, v in pc["cluster_sensitivity_2_5km"].items()
        },
    }

    # 8. Protocol-matched Fixed-Final Master Grid, Site-Mean, AP & Control Wilson CIs
    def _summarize_protocol_grid(runs: List[dict], label: str) -> Dict[str, object]:
        fe = [r["final_epoch_metrics"] for r in runs if r.get("final_epoch_metrics")]
        n_neg_each = int(runs[0].get("n_test_negative_chips", 210))
        ma_k_tot = sum(int(r["neg_chip_fp_count"]) for r in runs)
        ma_n_tot = len(runs) * n_neg_each
        out: Dict[str, object] = {
            "label": label,
            "n_runs": len(runs),
            "ma_point_iou": float(statistics.mean(r["test_point_iou"] for r in runs)),
            "ma_point_iou_sd": float(statistics.stdev(r["test_point_iou"] for r in runs)) if len(runs) > 1 else 0.0,
            "ma_site_mean_iou": float(statistics.mean(r["test_site_mean_iou"] for r in runs)),
            "ma_pixel_ap": float(statistics.mean(r["test_pixel_ap"] for r in runs)),
            "ma_all_pooled_iou": float(statistics.mean(r["test_all_pooled_iou"] for r in runs)),
            "ma_all_pixel_ap": float(statistics.mean(r["test_all_pixel_ap"] for r in runs)),
            "ma_fpr5": float(statistics.mean(r["neg_chip_fp_rate"] for r in runs)),
            "ma_fp_tot": ma_k_tot,
            "ma_n_neg_tot": ma_n_tot,
            "ma_fpr5_wilson_ci_95": wilson_ci_pure(ma_k_tot, ma_n_tot),
            "ma_fpr5_barren94": float(statistics.mean(r["neg_fp_rate_pure_barren"] for r in runs)),
            "ma_top5_roc": float(statistics.mean(r["chip_presence_roc_auc"] for r in runs)),
        }
        if fe:
            fin_k_tot = sum(int(x["neg_chip_fp_count"]) for x in fe)
            fin_n_tot = len(fe) * n_neg_each
            fin_fprs = [float(x["neg_chip_fp_rate"]) for x in fe]
            q25, med, q75 = [float(v) for v in np.percentile(fin_fprs, [25.0, 50.0, 75.0])]
            out.update({
                "fin_point_iou": float(statistics.mean(x["test_point_iou"] for x in fe)),
                "fin_point_iou_sd": float(statistics.stdev(x["test_point_iou"] for x in fe)) if len(fe) > 1 else 0.0,
                "fin_site_mean_iou": float(statistics.mean(x["test_site_mean_iou"] for x in fe)),
                "fin_site_median_iou": float(statistics.mean(x["test_site_median_iou"] for x in fe)),
                "fin_pixel_ap": float(statistics.mean(x["test_pixel_ap"] for x in fe)),
                "fin_fpr5": float(statistics.mean(fin_fprs)),
                "fin_fpr5_median": med,
                "fin_fpr5_q25": q25,
                "fin_fpr5_q75": q75,
                "fin_fpr5_iqr": float(q75 - q25),
                "fin_fp_tot": fin_k_tot,
                "fin_n_neg_tot": fin_n_tot,
                "fin_fpr5_wilson_ci_95": wilson_ci_pure(fin_k_tot, fin_n_tot),
                "fin_top5_roc": float(statistics.mean(x["chip_presence_roc_auc"] for x in fe)),
            })
        return out

    s30 = json.loads((logs / "unet_source_ft_ep30.json").read_text(encoding="utf-8"))
    ph = json.loads((logs / "prithvi_hls_norm_check.json").read_text(encoding="utf-8"))
    bal5_d = json.loads((logs / "ablation_balanced5_dinov2_lora.json").read_text(encoding="utf-8"))
    bal5_s = json.loads((logs / "ablation_balanced5_unet_source_ft.json").read_text(encoding="utf-8"))
    bal5_t = json.loads((logs / "ablation_balanced5_unet_target.json").read_text(encoding="utf-8"))
    ba_s = json.loads((logs / "ablation_brightaug_unet_source_ft.json").read_text(encoding="utf-8"))
    ba_t = json.loads((logs / "ablation_brightaug_unet_target.json").read_text(encoding="utf-8"))
    fb_runs = json.loads((logs / "unet_source_ft_frozen_bn.json").read_text(encoding="utf-8"))
    pr_d = json.loads((logs / "ablation_dinov2_probe_lr1e3.json").read_text(encoding="utf-8"))
    pr_p = json.loads((logs / "ablation_prithvi_probe_lr1e3.json").read_text(encoding="utf-8"))
    fft = json.loads((logs / "ablation_dinov2_full_ft.json").read_text(encoding="utf-8"))
    nswir = json.loads((logs / "ablation_prithvi_noswir_lora.json").read_text(encoding="utf-8"))

    fixed_final_master_grid: Dict[str, dict] = {}
    for var_name, disp in [
        ("dinov2_lora", "DINOv2-LoRA"),
        ("dinov2_probe", "DINOv2-ConvProbe (3e-4)"),
        ("prithvi_6b_lora", "Prithvi-6B LoRA (Welford)"),
        ("prithvi_rgb_lora", "Prithvi-RGB LoRA (Welford)"),
        ("prithvi_6b_probe", "Prithvi-6B ConvProbe (3e-4)"),
    ]:
        for bgt in (5, 20, "all"):
            fixed_final_master_grid[f"{var_name}_{bgt}"] = _summarize_protocol_grid(
                [r for r in ad if r["variant"] == var_name and r["site_count"] == bgt],
                f"{disp} ({bgt})",
            )
    fixed_final_master_grid["dinov2_ctrl_all"] = _summarize_protocol_grid(
        [r for r in dc if r["site_count"] == "all"], "DINOv2-Ctrl (all)"
    )
    for bgt in (5, 20, "all"):
        fixed_final_master_grid[f"unet_target_{bgt}"] = _summarize_protocol_grid(
            [r for r in ut if r["site_count"] == bgt], f"Target U-Net 50ep ({bgt})"
        )
    for ep_lbl, src_d in (("30ep", s30), ("50ep", s50)):
        for bgt in (5, 20):
            fixed_final_master_grid[f"source_ft_{ep_lbl}_{bgt}"] = _summarize_protocol_grid(
                [r for r in src_d if r["site_count"] == bgt], f"Source-FT U-Net {ep_lbl} cos ({bgt})"
            )
    fixed_final_master_grid["prithvi_6b_hls_all"] = _summarize_protocol_grid(
        [r for r in ph if r["variant"] == "prithvi_6b_lora"], "Prithvi-6B LoRA (HLS)"
    )
    fixed_final_master_grid["prithvi_rgb_hls_all"] = _summarize_protocol_grid(
        [r for r in ph if r["variant"] == "prithvi_rgb_lora"], "Prithvi-RGB LoRA (HLS)"
    )
    fixed_final_master_grid["ten_seed_dinov2_20_ep30"] = _summarize_protocol_grid(t30_10, "DINOv2-LoRA (20, 30ep const, 10s)")
    fixed_final_master_grid["ten_seed_dinov2_20_ep50_const"] = _summarize_protocol_grid(t50, "DINOv2-LoRA (20, 50ep const, 10s)")
    fixed_final_master_grid["ten_seed_dinov2_20_ep50_cos"] = _summarize_protocol_grid(t50c, "DINOv2-LoRA (20, 50ep cos, 10s)")
    fixed_final_master_grid["ten_seed_dinov2_20_ep80_const"] = _summarize_protocol_grid(t80, "DINOv2-LoRA (20, 80ep const, 10s)")
    fixed_final_master_grid["ten_seed_sft_20_ep50_cos"] = _summarize_protocol_grid(tsft_10, "Source-FT U-Net (20, 50ep cos, 10s)")
    fixed_final_master_grid["ten_seed_sft_20_ep50_const"] = _summarize_protocol_grid(tsft_c, "Source-FT U-Net (20, 50ep const, 10s)")
    fixed_final_master_grid["ten_seed_target_20_ep50_cos"] = _summarize_protocol_grid(ttgt_10, "Target U-Net (20, 50ep cos, 10s)")
    for bgt in (5, 20):
        fixed_final_master_grid[f"frozen_bn_sft_{bgt}"] = _summarize_protocol_grid(
            [r for r in fb_runs if r["site_count"] == bgt], f"Frozen-BN Source-FT ({bgt})"
        )
        fixed_final_master_grid[f"brightaug_sft_{bgt}"] = _summarize_protocol_grid(
            [r for r in ba_s if r["site_count"] == bgt], f"BrightAug Source-FT ({bgt})"
        )
        fixed_final_master_grid[f"brightaug_target_{bgt}"] = _summarize_protocol_grid(
            [r for r in ba_t if r["site_count"] == bgt], f"BrightAug Target U-Net ({bgt})"
        )
    fixed_final_master_grid["balanced5_dinov2"] = _summarize_protocol_grid(bal5_d, "Balanced-5 DINOv2-LoRA")
    fixed_final_master_grid["balanced5_sft"] = _summarize_protocol_grid(bal5_s, "Balanced-5 Source-FT")
    fixed_final_master_grid["balanced5_target"] = _summarize_protocol_grid(bal5_t, "Balanced-5 Target U-Net")
    fixed_final_master_grid["dinov2_probe_lr1e3_20"] = _summarize_protocol_grid(pr_d, "DINOv2-ConvProbe (lr=1e-3, 20)")
    fixed_final_master_grid["prithvi_probe_lr1e3_20"] = _summarize_protocol_grid(pr_p, "Prithvi-6B ConvProbe (lr=1e-3, 20)")
    for bgt in (5, 20, "all"):
        fixed_final_master_grid[f"dinov2_full_ft_{bgt}"] = _summarize_protocol_grid(
            [r for r in fft if r["site_count"] == bgt], f"DINOv2 Full-FT (5e-5, {bgt})"
        )
        fixed_final_master_grid[f"prithvi_noswir_{bgt}"] = _summarize_protocol_grid(
            [r for r in nswir if r["site_count"] == bgt], f"Prithvi-4B No-SWIR ({bgt})"
        )

    # Follow-up source-controlled GPU runs (Source-FT All 113, Source->Target DINOv2-LoRA, AdaBN->Source-FT)
    fu_specs = [
        ("follow_up_dinov2_source.json", [("dinov2_source_zero", "all", "DINOv2-LoRA Source (687 src -> 0 tgt)")]),
        ("follow_up_source_ft_all.json", [("source_ft_50ep_all", "all", "Source-FT U-Net 50ep cos (all)")]),
        (
            "follow_up_dinov2_src_init.json",
            [
                ("dinov2_src_init_5", 5, "DINOv2-LoRA Source->Target (5)"),
                ("dinov2_src_init_20", 20, "DINOv2-LoRA Source->Target (20)"),
                ("dinov2_src_init_all", "all", "DINOv2-LoRA Source->Target (all)"),
            ],
        ),
        (
            "follow_up_source_ft_bn_init.json",
            [
                ("source_ft_bn_init_5", 5, "AdaBN->Source-FT U-Net 50ep (5)"),
                ("source_ft_bn_init_20", 20, "AdaBN->Source-FT U-Net 50ep (20)"),
                ("source_ft_bn_init_all", "all", "AdaBN->Source-FT U-Net 50ep (all)"),
            ],
        ),
        ("ablation_unet_source_rgb.json", [("unet_source_rgb_zero", "all", "Source U-Net RGB (687 src -> 0 tgt)")]),
        (
            "ablation_unet_target_rgb.json",
            [
                ("unet_target_rgb_5", 5, "Target U-Net RGB 50ep (5)"),
                ("unet_target_rgb_20", 20, "Target U-Net RGB 50ep (20)"),
                ("unet_target_rgb_all", "all", "Target U-Net RGB 50ep (all)"),
            ],
        ),
        (
            "ablation_unet_source_ft_rgb.json",
            [
                ("source_ft_rgb_5", 5, "Source-FT U-Net RGB 50ep (5)"),
                ("source_ft_rgb_20", 20, "Source-FT U-Net RGB 50ep (20)"),
                ("source_ft_rgb_all", "all", "Source-FT U-Net RGB 50ep (all)"),
            ],
        ),
        (
            "ablation_adabn_frozen_bn.json",
            [
                ("adabn_frozen_bn_sft_5", 5, "AdaBN-Init+Frozen-BN Source-FT (5)"),
                ("adabn_frozen_bn_sft_20", 20, "AdaBN-Init+Frozen-BN Source-FT (20)"),
                ("adabn_frozen_bn_sft_all", "all", "AdaBN-Init+Frozen-BN Source-FT (all)"),
            ],
        ),
        ("ablation_source_ft_lr5e5.json", [("source_ft_50ep_lr5e5_20", 20, "Source-FT U-Net 50ep lr=5e-5 (20)")]),
        ("ablation_dinov2_src_init_lr5e5.json", [("dinov2_src_init_lr5e5_20", 20, "DINOv2-LoRA Src->Tgt lr=5e-5 (20)")]),
        ("fp32_all_dinov2_lora.json", [("table5_backfill_dinov2_lora_all", "all", "Table-V Backfill DINOv2-LoRA (all)")]),
        ("fp32_all_dinov2_probe.json", [("table5_backfill_dinov2_probe_all", "all", "Table-V Backfill DINOv2-Probe (all)")]),
        ("fp32_all_prithvi_6b_lora.json", [("table5_backfill_prithvi_6b_lora_all", "all", "Table-V Backfill Prithvi-6B LoRA (all)")]),
        ("fp32_all_prithvi_rgb_lora.json", [("table5_backfill_prithvi_rgb_lora_all", "all", "Table-V Backfill Prithvi-RGB LoRA (all)")]),
        ("fp32_all_prithvi_6b_probe.json", [("table5_backfill_prithvi_6b_probe_all", "all", "Table-V Backfill Prithvi-6B Probe (all)")]),
    ]
    for fn, items in fu_specs:
        fp = logs / fn
        if not fp.is_file():
            continue
        rows = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = [rows]
        for key_name, bgt, disp in items:
            sub = [r for r in rows if str(r.get("site_count")) == str(bgt)]
            if sub:
                fixed_final_master_grid[key_name] = _summarize_protocol_grid(sub, disp)
                control_audit[key_name] = _summarize_runs_controls(sub, disp)

    drive_audit_summary = {}
    da_path = logs / "drive_audit_report.json"
    if da_path.is_file():
        da = json.loads(da_path.read_text(encoding="utf-8"))
        grp_summary = {}
        for k, v in (da.get("single_and_group_npz_breakdowns") or {}).items():
            grp_summary[k] = {
                "n_seeds": v.get("n_seeds"),
                "mean_regional_breakdown": v.get("mean_regional_breakdown"),
                "mean_control_denominators": v.get("mean_control_denominators"),
            }
        drive_audit_summary = {
            "cluster_inventory": {
                k: v for k, v in (da.get("cluster_inventory") or {}).items() if k != "dz_clusters"
            } | {"n_dz_clusters": len((da.get("cluster_inventory") or {}).get("dz_clusters", {}))},
            "morocco_split_summaries": (da.get("morocco_val_raster_audit") or {}).get("split_summaries"),
            "npz_cohort_breakdowns": grp_summary,
            "tta_zero_step_breakdowns": da.get("tta_zero_step_breakdowns"),
            "hierarchical_and_cluster_fpr_pairs": da.get("hierarchical_and_cluster_fpr_pairs"),
        }

    # Zero-step and non-neural full metric summaries
    sb = json.loads((logs / "spectral_baselines_results.json").read_text(encoding="utf-8"))
    us_res = json.loads((logs / "unet_source_results.json").read_text(encoding="utf-8"))
    na_conds = json.loads((logs / "source_unet_norm_ablation.json").read_text(encoding="utf-8"))["conditions"]
    zero_step_full_metrics = {}
    for zkey, zrec in [
        ("spectral_threshold_raw", sb["spectral_threshold"]),
        ("pixel_rf_raw", sb["random_forest"]),
        ("source_unet_amp_src_welford", us_res),
        *[(f"norm_{k}", v) for k, v in na_conds.items()],
        *[(f"tta_{k}", v) for k, v in tta.items()],
    ]:
        k_fp = int(zrec["neg_chip_fp_count"])
        n_neg_z = int(zrec.get("n_test_negative_chips", 210))
        zero_step_full_metrics[zkey] = {
            "point_iou": float(zrec["test_point_iou"]),
            "site_mean_iou": float(zrec["test_site_mean_iou"]),
            "site_median_iou": float(zrec.get("test_site_median_iou", 0.0)),
            "pixel_ap": zrec.get("test_pixel_ap"),
            "all_pooled_iou": zrec.get("test_all_pooled_iou"),
            "all_pixel_ap": zrec.get("test_all_pixel_ap"),
            "fpr5": float(zrec["neg_chip_fp_rate"]),
            "fp_count": k_fp,
            "fpr5_wilson_ci_95": wilson_ci_pure(k_fp, n_neg_z),
            "barren94_fpr5": zrec.get("neg_fp_rate_pure_barren"),
            "top5_roc": zrec.get("chip_presence_roc_auc"),
            "val_th_iou": zrec.get("test_iou_at_val_threshold"),
            "val_th_fpr5": zrec.get("neg_fpr5_at_val_threshold"),
        }

    # Complete 10-seed paired suite across Fixed-Final & Test@MA (incl. cosine Source-FT)
    ten_seed_paired_suite = {}
    for p_name, ra, rb in [
        ("dinov2_50_const_vs_sft_50_cos", t50, tsft_10),
        ("dinov2_80_const_vs_sft_50_cos", t80, tsft_10),
        ("dinov2_80_const_vs_sft_50_const", t80, tsft_c),
        ("dinov2_30_const_vs_sft_50_cos", t30_10, tsft_10),
        ("dinov2_50_const_vs_target_50_cos", t50, ttgt_10),
        ("dinov2_80_const_vs_target_50_cos", t80, ttgt_10),
        ("sft_50_cos_vs_target_50_cos", tsft_10, ttgt_10),
        ("sft_50_const_vs_sft_50_cos", tsft_c, tsft_10),
        ("dinov2_80_const_vs_dinov2_50_const", t80, t50),
    ]:
        am = {r["seed"]: r for r in ra}
        bm = {r["seed"]: r for r in rb}
        common = sorted(set(am) & set(bm))
        ten_seed_paired_suite[p_name] = {
            "fin_point_iou": paired_t_and_wilcoxon(
                [am[s]["final_epoch_metrics"]["test_point_iou"] for s in common],
                [bm[s]["final_epoch_metrics"]["test_point_iou"] for s in common],
            ),
            "fin_site_mean_iou": paired_t_and_wilcoxon(
                [am[s]["final_epoch_metrics"]["test_site_mean_iou"] for s in common],
                [bm[s]["final_epoch_metrics"]["test_site_mean_iou"] for s in common],
            ),
            "fin_pixel_ap": paired_t_and_wilcoxon(
                [am[s]["final_epoch_metrics"]["test_pixel_ap"] for s in common],
                [bm[s]["final_epoch_metrics"]["test_pixel_ap"] for s in common],
            ),
            "fin_fpr5": paired_t_and_wilcoxon(
                [am[s]["final_epoch_metrics"]["neg_chip_fp_rate"] for s in common],
                [bm[s]["final_epoch_metrics"]["neg_chip_fp_rate"] for s in common],
            ),
            "fin_top5_roc": paired_t_and_wilcoxon(
                [am[s]["final_epoch_metrics"]["chip_presence_roc_auc"] for s in common],
                [bm[s]["final_epoch_metrics"]["chip_presence_roc_auc"] for s in common],
            ),
            "ma_point_iou": paired_t_and_wilcoxon(
                [am[s]["test_point_iou"] for s in common],
                [bm[s]["test_point_iou"] for s in common],
            ),
            "ma_all_pixel_ap": paired_t_and_wilcoxon(
                [am[s]["test_all_pixel_ap"] for s in common],
                [bm[s]["test_all_pixel_ap"] for s in common],
            ),
        }

    report = {
        "dataset_manifest_hash": dlock["manifest_sha256"],
        "site_accounting": site_accounting,
        "regional_gt_composition": {
            "total_gt_ha": round(total_gt_ha, 2),
            "DZ": {
                "n_sites": len(dz_records),
                "n_chips": sum(r["n_chips"] for r in dz_records),
                "n_clusters": 24,
                "gt_ha": round(sum(dz_areas), 2),
                "gt_share_pct": round(100.0 * sum(dz_areas) / total_gt_ha, 2),
                "min_ha": dz_areas[0],
                "max_ha": dz_areas[-1],
                "median_ha": round(float(statistics.median(dz_areas)), 2),
                "install_date_counts": dz_install_summary,
                "sites": dz_records,
            },
            "EG_utility": {
                "n_sites": len(eg_util_areas),
                "n_chips": len(eg_util_areas),
                "gt_ha": round(sum(eg_util_areas), 2),
                "gt_share_pct": round(100.0 * sum(eg_util_areas) / total_gt_ha, 2),
                "min_ha": eg_util_areas[0],
                "max_ha": eg_util_areas[-1],
                "median_ha": round(float(statistics.median(eg_util_areas)), 2),
            },
            "EG_small_conf_b": {
                "n_sites": len(eg_small_areas),
                "n_chips": len(eg_small_areas),
                "gt_ha": round(sum(eg_small_areas), 2),
                "gt_share_pct": round(100.0 * sum(eg_small_areas) / total_gt_ha, 2),
                "min_ha": eg_small_areas[0],
                "max_ha": eg_small_areas[-1],
                "median_ha": round(float(statistics.median(eg_small_areas)), 2),
                "pixel_range_at_10m": [round(eg_small_areas[0] * 100), round(eg_small_areas[-1] * 100)],
            },
            "eg_all_sites": eg_records,
        },
        "control_audit_clean_and_clustered": control_audit,
        "control_adjudication_summary": {k: v for k, v in control_adjudication_lock.items() if k != "denominators"} | {
            "denominators_counts_and_sha256": {
                k: {kk: vv for kk, vv in d.items() if kk != "site_ids"}
                for k, d in control_adjudication_lock["denominators"].items()
            }
        },
        "anomaly_chips_flagged_details": anomaly_details,
        "fixed_final_fpr_ratios": fixed_final_ratios,
        "fixed_final_master_grid": fixed_final_master_grid,
        "follow_up_and_drive_summary": drive_audit_summary,
        "zero_step_full_metrics": zero_step_full_metrics,
        "ten_seed_paired_suite": ten_seed_paired_suite,
        "tost_equivalence_audits": tost_results,
        "spearman_exact_checks": spearman_checks,
        "paired_archive_reconciliation": paired_archive_reconciliation,
        "v1_vs_v2_historical_ledger": v1_comparison,
    }

    # Revision 5 backfill, paired Holm/mechanism contrasts, 54-polygon sensitivity & Option A external summary
    bf_p = logs / "fp32_fixed_final_metrics.json"
    if bf_p.is_file():
        bf_raw = json.loads(bf_p.read_text(encoding="utf-8"))
        bf_groups: Dict[str, List[dict]] = defaultdict(list)
        for ck_key, ck_rec in (bf_raw.get("checkpoints") or {}).items():
            gk = re.sub(r"_seed\d+", "", ck_key)
            bf_groups[gk].append(ck_rec)
        bf_sum = {}
        for gk, items in sorted(bf_groups.items()):
            bf_sum[gk] = {
                "n": len(items),
                "pos_iou_mean": float(statistics.mean(x["test_point_iou"] for x in items)),
                "pos_iou_sd": float(statistics.stdev(x["test_point_iou"] for x in items)) if len(items) > 1 else 0.0,
                "all_iou_mean": float(statistics.mean(x["test_all_pooled_iou"] for x in items)),
                "all_ap_mean": float(statistics.mean(x["test_all_pixel_ap"] for x in items)),
                "eg_u_iou_mean": float(statistics.mean(x["regional_breakdown"]["EG_utility"]["pooled_iou"] for x in items)),
                "eg_s_iou_mean": float(statistics.mean(x["regional_breakdown"]["EG_small"]["pooled_iou"] for x in items)),
                "dz_iou_mean": float(statistics.mean(x["regional_breakdown"]["DZ"]["pooled_iou"] for x in items)),
                "fpr5_210_mean": float(statistics.mean(x["neg_chip_fp_rate"] for x in items)),
                "fpr5_clean209_mean": float(statistics.mean(x["control_denominators"]["clean_209"]["fpr5"] for x in items)),
                "fpr5_barren94_mean": float(statistics.mean(x["control_denominators"]["barren_94"]["fpr5"] for x in items)),
                "fpr5_anthro56_mean": float(statistics.mean(x["control_denominators"]["anthro_56"]["fpr5"] for x in items)),
            }
        report["revision5_backfill_summary"] = bf_sum

    if da_path.is_file():
        da_full = apply_hierarchical_bootstrap_floor_to_drive_report(
            json.loads(da_path.read_text(encoding="utf-8"))
        )
        sng = da_full.get("single_and_group_npz_breakdowns") or {}
        grid_to_sng = {
            "dinov2_lora_5": "primary_dinov2_lora_5_3s_final",
            "dinov2_lora_20": "primary_dinov2_lora_20_3s_final",
            "dinov2_lora_all": "primary_dinov2_lora_all_3s_final",
            "dinov2_probe_all": "primary_dinov2_probe_all_3s_final",
            "prithvi_6b_lora_all": "primary_prithvi_6b_lora_all_3s_final",
            "prithvi_rgb_lora_all": "primary_prithvi_rgb_lora_all_3s_final",
            "prithvi_6b_probe_all": "primary_prithvi_6b_probe_all_3s_final",
            "dinov2_ctrl_all": "dinov2_ctrl_all_3s_final",
            "unet_target_5": "primary_unet_target_5_3s_final",
            "unet_target_all": "primary_unet_target_all_3s_final",
            "source_ft_50ep_5": "unet_source_ft_5_3s_final",
            "source_ft_50ep_20": "unet_source_ft_20_3s_final",
            "source_ft_50ep_all": "source_ft_all_3s_final",
            "ten_seed_dinov2_20_ep50_const": "dinov2_20_ep50_10s_final",
            "ten_seed_dinov2_20_ep50_cos": "dinov2_20_ep50_cos_10s_final",
            "ten_seed_dinov2_20_ep80_const": "dinov2_20_ep80_10s_final",
            "ten_seed_sft_20_ep50_cos": "source_ft_20_cos_10s_final",
            "ten_seed_sft_20_ep50_const": "source_ft_20_const_10s_final",
            "ten_seed_target_20_ep50_cos": "unet_target_20_10s_final",
            "dinov2_src_init_5": "dinov2_src_init_5_3s_final",
            "dinov2_src_init_20": "dinov2_src_init_20_3s_final",
            "dinov2_src_init_all": "dinov2_src_init_all_3s_final",
            "unet_target_rgb_5": "unet_target_rgb_5_3s_final",
            "unet_target_rgb_20": "unet_target_rgb_20_3s_final",
            "unet_target_rgb_all": "unet_target_rgb_all_3s_final",
            "source_ft_rgb_5": "unet_source_ft_rgb_5_3s_final",
            "source_ft_rgb_20": "unet_source_ft_rgb_20_3s_final",
            "source_ft_rgb_all": "unet_source_ft_rgb_all_3s_final",
            "adabn_frozen_bn_sft_5": "adabn_frozen_bn_5_3s_final",
            "adabn_frozen_bn_sft_20": "adabn_frozen_bn_20_3s_final",
            "adabn_frozen_bn_sft_all": "adabn_frozen_bn_all_3s_final",
            "source_ft_50ep_lr5e5_20": "sft_lr5e5_20_3s_final",
            "dinov2_src_init_lr5e5_20": "dinov2_src_init_lr5e5_20_3s_final",
            "table5_backfill_dinov2_lora_all": "table5_backfill_dinov2_lora_all_3s_final",
            "table5_backfill_dinov2_probe_all": "table5_backfill_dinov2_probe_all_3s_final",
            "table5_backfill_prithvi_6b_lora_all": "table5_backfill_prithvi_6b_lora_all_3s_final",
            "table5_backfill_prithvi_rgb_lora_all": "table5_backfill_prithvi_rgb_lora_all_3s_final",
            "table5_backfill_prithvi_6b_probe_all": "table5_backfill_prithvi_6b_probe_all_3s_final",
        }
        for gkey, grow in report["fixed_final_master_grid"].items():
            sng_rec = sng.get(grid_to_sng.get(gkey, ""), {})
            mcd = sng_rec.get("mean_control_denominators", {})
            all210 = mcd.get("all_210", {})
            c209 = mcd.get("clean_209", {})
            if all210.get("cluster_162_boot_ci_95"):
                grow["fin_fpr5_cluster_162_ci_95"] = all210["cluster_162_boot_ci_95"]
            if c209:
                grow["fin_clean209_fpr5"] = c209.get("mean_fpr5")
                grow["fin_clean209_cluster_162_ci_95"] = c209.get("cluster_162_boot_ci_95")

        pairs_raw = da_full.get("hierarchical_and_cluster_fpr_pairs") or {}
        panel_b_keys = [
            "final_sft_5_vs_target_5_3s",
            "final_dinov2_src_init_5_vs_scratch_5_3s",
            "final_dinov2_src_init_all_vs_scratch_all_3s",
            "final_dinov2_src_init_all_vs_sft_all_3s",
            "final_sft_rgb_all_vs_sft_6b_all",
            "final_sft_lr5e5_vs_lr3e4_20",
            "final_dinov2_src_init_lr5e5_vs_sft_20_lr5e5",
        ]
        pb_pooled = [float(pairs_raw[k]["hierarchical_clusters_x_seeds"]["pooled_p_two_sided"]) for k in panel_b_keys if k in pairs_raw]
        pb_sitemn = [float(pairs_raw[k]["hierarchical_clusters_x_seeds"]["site_mean_p_two_sided"]) for k in panel_b_keys if k in pairs_raw]
        pb_c209 = [float(pairs_raw[k]["cluster_aware_fpr_tests"]["clean_209"]["cluster_boot_p_two_sided"]) for k in panel_b_keys if k in pairs_raw]
        pb_keys_ok = [k for k in panel_b_keys if k in pairs_raw]
        pb_pooled_h = holm_adjust_pure(pb_pooled)
        pb_sitemn_h = holm_adjust_pure(pb_sitemn)
        pb_c209_h = holm_adjust_pure(pb_c209)
        table_v_panel_b_holm = {
            k: {
                "pooled_p_raw": pb_pooled[i],
                "pooled_p_holm": pb_pooled_h[i],
                "cluster_mean_p_raw": pb_sitemn[i],
                "cluster_mean_p_holm": pb_sitemn_h[i],
                "clean209_boot_p_raw": pb_c209[i],
                "clean209_boot_p_holm": pb_c209_h[i],
            }
            for i, k in enumerate(pb_keys_ok)
        }

        tvi_keys = [
            "final_dinov2_50_vs_sft_20_10s",
            "final_dinov2_80_vs_sft_20_10s",
            "final_sft_20_vs_target_unet_20_10s",
            "final_primary_dinov2_all_vs_target_all_3s",
            "final_sft_all_vs_primary_dinov2_all_3s",
            "final_dinov2_src_init_all_vs_sft_all_3s",
        ]
        tvi_cm_keys = [k for k in tvi_keys if k in pairs_raw]
        tvi_cm_raw = [float(pairs_raw[k]["hierarchical_clusters_x_seeds"]["site_mean_p_two_sided"]) for k in tvi_cm_keys]
        tvi_cm_h = holm_adjust_pure(tvi_cm_raw)
        table_vi_cluster_mean_holm = {
            k: {"cluster_mean_p_raw": tvi_cm_raw[i], "cluster_mean_p_holm": tvi_cm_h[i]}
            for i, k in enumerate(tvi_cm_keys)
        }

        txiii_specs = [
            ("sft_const_vs_cos_fin_iou", "sft_50_const_vs_sft_50_cos", "fin_point_iou"),
            ("dinov2_80_vs_50_fin_iou", "dinov2_80_const_vs_dinov2_50_const", "fin_point_iou"),
            ("dinov2_80_vs_sft_const_fin_iou", "dinov2_80_const_vs_sft_50_const", "fin_point_iou"),
            ("dinov2_50_vs_sft_cos_fin_iou", "dinov2_50_const_vs_sft_50_cos", "fin_point_iou"),
            ("dinov2_80_vs_sft_cos_fin_iou", "dinov2_80_const_vs_sft_50_cos", "fin_point_iou"),
            ("dinov2_80_vs_sft_cos_fin_fpr5", "dinov2_80_const_vs_sft_50_cos", "fin_fpr5"),
            ("dinov2_50_vs_sft_cos_fin_roc", "dinov2_50_const_vs_sft_50_cos", "fin_top5_roc"),
            ("sft_cos_vs_target_cos_fin_iou", "sft_50_cos_vs_target_50_cos", "fin_point_iou"),
            ("dinov2_80_vs_target_cos_fin_iou", "dinov2_80_const_vs_target_50_cos", "fin_point_iou"),
            ("dinov2_50_vs_target_cos_fin_ap", "dinov2_50_const_vs_target_50_cos", "fin_pixel_ap"),
            ("dinov2_50_vs_target_cos_fin_fpr5", "dinov2_50_const_vs_target_50_cos", "fin_fpr5"),
        ]
        txiii_raw = [float(ten_seed_paired_suite[pair_k][metric_k]["p_wilcoxon_exact"]) for _, pair_k, metric_k in txiii_specs]
        txiii_h = holm_adjust_pure(txiii_raw)
        table_xiii_ten_seed_holm = {
            row_id: {
                "pair": pair_k,
                "metric": metric_k,
                "p_wilcoxon_raw": txiii_raw[i],
                "p_holm_11": txiii_h[i],
            }
            for i, (row_id, pair_k, metric_k) in enumerate(txiii_specs)
        }

        report["revision5_paired_and_sensitivity"] = {
            "table_v_fixed_final_holm": da_full.get("table_v_fixed_final_holm", {}),
            "table_v_panel_b_holm": table_v_panel_b_holm,
            "table_vi_holm_primary": da_full.get("table_vi_holm_primary", {}),
            "table_vi_cluster_mean_holm": table_vi_cluster_mean_holm,
            "table_xiii_ten_seed_holm": table_xiii_ten_seed_holm,
            "table_v_fixed_final_single_seed42": {
                k: {
                    "hierarchical_clusters_x_seeds": v.get("hierarchical_clusters_x_seeds", {}),
                    "cluster_aware_fpr_tests": v.get("cluster_aware_fpr_tests", {}),
                }
                for k, v in (da_full.get("table_v_fixed_final_single_seed42") or {}).items()
            },
            "poly54_uncurated_sensitivity": {
                "summary": {k: v for k, v in (da_full.get("poly54_uncurated_sensitivity") or {}).items() if k != "models"},
                "models": (da_full.get("poly54_uncurated_sensitivity") or {}).get("models", {}),
            },
            "mechanism_paired_contrasts": {
                k: {
                    "hierarchical_clusters_x_seeds": v.get("hierarchical_clusters_x_seeds", {}),
                    "clean_209_fpr_test": (v.get("cluster_aware_fpr_tests") or {}).get("clean_209", {}),
                }
                for k, v in pairs_raw.items()
            },
        }

    ext_p = logs / "external_test_eval.json"
    ext_lock_p = root / "data/external_test/external_lock.json"
    ext_disj_p = root / "data/external_test/disjointness_audit.json"
    if ext_p.is_file():
        ext_eval = json.loads(ext_p.read_text(encoding="utf-8"))
        ext_ex_oman = summarize_external_eval_ex_oman(ext_eval)
        ext_out: Dict[str, object] = {
            "protocol": ext_eval.get("protocol"),
            "external_lock_manifest_sha256": ext_eval.get("external_lock_manifest_sha256"),
            "external_partition_summary": ext_eval.get("external_partition_summary"),
            "multi_seed_group_means": ext_eval.get("multi_seed_group_means"),
            "paired_contrasts": ext_eval.get("paired_contrasts"),
            "ex_oman_countries": ext_ex_oman["ex_oman_countries"],
            "ex_oman_positive_chips": ext_ex_oman["ex_oman_positive_chips"],
            "ex_oman_negative_chips": ext_ex_oman["ex_oman_negative_chips"],
            "limitation_note": ext_ex_oman["limitation_note"],
            "cohort_table": ext_ex_oman["cohort_table"],
            "checkpoints_summary": ext_ex_oman["checkpoints_summary"],
        }
        ext_man_p = root / "data/external_test/manifest.json"
        if ext_lock_p.is_file():
            el_d = json.loads(ext_lock_p.read_text(encoding="utf-8"))
            ext_out["sites_geojson_sha256"] = el_d.get("sites_geojson_sha256")
            ext_out["manifest_sha256"] = el_d.get("manifest_sha256")
        if ext_disj_p.is_file():
            ed_d = json.loads(ext_disj_p.read_text(encoding="utf-8"))
            ext_out["disjointness_status"] = ed_d.get("status")
            ext_out["min_clearance_km_observed"] = ed_d.get("min_clearance_km_observed")
            ext_out["n_audited_sites_in_disjointness"] = ed_d.get("n_external_sites")
            if ext_man_p.is_file():
                em_d = json.loads(ext_man_p.read_text(encoding="utf-8"))
                eval_sids = {str(c.get("site_id", "")).replace("external_test_", "", 1) for c in em_d if c.get("is_positive", True)}
                aud_sids = {str(s.get("unique_id", "")) for s in (ed_d.get("sites") or [])}
                ext_out["evaluated_complex_ids"] = sorted(eval_sids)
                ext_out["audited_but_unexported_site_ids"] = sorted(aud_sids - eval_sids)
                ext_out["max_constructed_before_evaluated"] = max(
                    (str(s.get("constructed_before", "")) for s in (ed_d.get("sites") or []) if str(s.get("unique_id", "")) in eval_sids),
                    default=None,
                )
        report["option_a_external_desert"] = ext_out

    out = root / output_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure-CPU supplemental statistical and control audits.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output", default="experiments/logs/cpu_supplemental_audits.json")
    args = parser.parse_args()
    rep = run_cpu_statistical_audits(args.repo_root, args.output)
    print(f"Saved CPU supplemental audit report -> {args.output}")
    print("Spearman 10-seed (n=7):", rep["spearman_exact_checks"]["ten_seed_best_val_n7"])
    print("Spearman 0-step (n=6):", rep["spearman_exact_checks"]["zero_step_val_selection_n6"])
    print("Fixed-Final FPR ratios All:", rep["fixed_final_fpr_ratios"]["all_113_sites_3s"])
    print("Fixed-Final FPR ratios 20s:", rep["fixed_final_fpr_ratios"]["20_sites_10s"])
    ca = rep["control_audit_clean_and_clustered"]
    for k in ("dinov2_lora_all_3s", "unet_target_all_3s", "dinov2_20_ep80_10s", "source_ft_20_cos_10s", "unet_target_20_cos_10s"):
        v = ca[k]
        print(
            f"  {v['label']:34s}: 210={v['best_val_fpr5_all_210']:.2%} | 209(-30042)={v['best_val_fpr5_clean_209_excl_30042']:.2%} | "
            f"All-ClCI={v['mean_all_cluster_ci_95']} | Adj60-ClCI={v['mean_adj_cluster_ci_95']} | Anthro56={v['best_val_fpr5_pure_anthro_56']:.2%} | Anthro+Adj116={v['best_val_fpr5_nonbarren_plus_adj_116']:.2%}"
        )


if __name__ == "__main__":
    main()

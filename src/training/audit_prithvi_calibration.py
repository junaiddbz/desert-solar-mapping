"""Prithvi-100M vs. DINOv2-LoRA probability-calibration and threshold-sweep audit.

Reads archived Fixed-Final FP32 `.npz` probability maps (zero retraining; CPU-only
by default) for 113-site 3-seed cohorts (`dinov2_lora`, `prithvi_6b_lora`,
`prithvi_rgb_lora`, `prithvi_6b_probe`) to quantify:
  1. Foreground (`y_true == 1`) vs. positive-chip background (`y_true == 0`) predicted
     probability histograms (50 bins in [0, 1]), quantiles (p10/p25/p50/p75/p90), and
     under-confidence mass (`p < 0.50` and `0.10 <= p < 0.50`).
  2. Threshold sweep across `tau in [0.05, 0.95]` (step 0.05): pooled Pos-IoU,
     precision, recall, F1, predicted-to-GT footprint area ratio, optimal threshold
     `tau*`, and negative-control FPR curve (top-5 score upper bound from `.npz`, plus
     optional exact pixel-level `FPR@5(tau)` when `--eval-neg-exact` is enabled).

Outputs:
  - JSON report: ``experiments/logs/prithvi_calibration_audit.json``
  - 300-DPI 2-panel diagnostic figure: ``reports/figures/fig9_prithvi_calibration.png``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.evaluate import PX_AREA_HA

DEFAULT_SEEDS: Tuple[int, ...] = (42, 7, 2024)
THRESH_GRID: Tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 20))  # 0.05..0.95
HIST_BINS: int = 50

COHORT_SPECS: Tuple[Dict[str, str], ...] = (
    {"key": "dinov2_lora", "label": "DINOv2-LoRA (RGB)", "color": "#1f77b4"},
    {"key": "prithvi_6b_lora", "label": "Prithvi-100M 6B LoRA", "color": "#d62728"},
    {"key": "prithvi_rgb_lora", "label": "Prithvi-100M RGB LoRA", "color": "#ff7f0e"},
    {"key": "prithvi_6b_probe", "label": "Prithvi-100M 6B Probe", "color": "#9467bd"},
)

DEFAULT_NPZ_SEARCH_DIRS: Tuple[str, ...] = (
    "experiments/logs/revision5_preds/backfill/final_epoch",
    "experiments/logs/revision5_preds/table5_all_backfill/final_epoch",
    "experiments/logs/site_preds/final_epoch",
)


def discover_cohort_prob_npz(
    repo_root: Path,
    variant: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    search_dirs: Sequence[str] = DEFAULT_NPZ_SEARCH_DIRS,
) -> List[Path]:
    """Locate 3-seed Fixed-Final `.npz` archives containing float16 `prob_*` arrays."""
    for rel_dir in search_dirs:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        cands = [base / f"{variant}_all_seed{int(s)}.npz" for s in seeds]
        if all(p.is_file() for p in cands):
            has_probs = True
            for p in cands:
                with np.load(p, allow_pickle=True) as d:
                    if "prob_0" not in d:
                        has_probs = False
                        break
            if has_probs:
                return cands
    return []


def analyze_single_npz_calibration(
    npz_path: Path,
    thresholds: Sequence[float] = THRESH_GRID,
    n_bins: int = HIST_BINS,
) -> dict:
    """Compute probability histograms, quantiles, and threshold sweep from one `.npz` file."""
    edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    fg_counts = np.zeros(n_bins, dtype=np.int64)
    bg_counts = np.zeros(n_bins, dtype=np.int64)

    fg_probs_list: List[np.ndarray] = []
    tp_by_t = np.zeros(len(thresholds), dtype=np.int64)
    fp_by_t = np.zeros(len(thresholds), dtype=np.int64)
    fn_by_t = np.zeros(len(thresholds), dtype=np.int64)
    total_gt_px = 0

    with np.load(npz_path, allow_pickle=True) as d:
        site_ids = [str(s) for s in d["site_ids"]]
        for i in range(len(site_ids)):
            yt = d[f"true_{i}"].astype(bool).ravel()
            yp = d[f"prob_{i}"].astype(np.float32).ravel()
            yp = np.clip(yp, 0.0, 1.0)
            fg = yp[yt]
            bg = yp[~yt]
            total_gt_px += int(fg.size)
            if fg.size:
                fg_probs_list.append(fg)
                fg_counts += np.histogram(fg, bins=edges)[0]
            if bg.size:
                bg_counts += np.histogram(bg, bins=edges)[0]
            for ti, tau in enumerate(thresholds):
                pred_pos = yp > tau
                tp_by_t[ti] += int(np.logical_and(yt, pred_pos).sum())
                fp_by_t[ti] += int(np.logical_and(~yt, pred_pos).sum())
                fn_by_t[ti] += int(np.logical_and(yt, ~pred_pos).sum())

        neg_top5 = np.asarray(d["neg_top5_scores"], dtype=np.float64) if "neg_top5_scores" in d else np.array([], dtype=np.float64)
        neg_pred_px_050 = np.asarray(d["neg_pred_pixels"], dtype=np.int64) if "neg_pred_pixels" in d else np.array([], dtype=np.int64)

    all_fg = np.concatenate(fg_probs_list) if fg_probs_list else np.array([], dtype=np.float32)
    fg_total = max(1, int(fg_counts.sum()))
    bg_total = max(1, int(bg_counts.sum()))
    bin_width = 1.0 / float(n_bins)

    fg_quantiles = {}
    if all_fg.size > 0:
        for q_name, q_val in (("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90)):
            fg_quantiles[q_name] = float(np.percentile(all_fg, q_val))
        fg_mean = float(np.mean(all_fg))
        fg_frac_lt_050 = float(np.mean(all_fg < 0.50))
        fg_frac_010_050 = float(np.mean((all_fg >= 0.10) & (all_fg < 0.50)))
        fg_frac_ge_050 = float(np.mean(all_fg >= 0.50))
    else:
        fg_mean = fg_frac_lt_050 = fg_frac_010_050 = fg_frac_ge_050 = 0.0

    sweep: List[dict] = []
    for ti, tau in enumerate(thresholds):
        tp = int(tp_by_t[ti])
        fp = int(fp_by_t[ti])
        fn = int(fn_by_t[ti])
        union = tp + fp + fn
        iou = float(tp / union) if union > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        pred_px = tp + fp
        pred_area_ha = float(pred_px * PX_AREA_HA)
        gt_area_ha = float(total_gt_px * PX_AREA_HA)
        ratio = float(pred_px / total_gt_px) if total_gt_px > 0 else 0.0
        neg_top5_fpr = float(np.mean(neg_top5 >= tau)) if neg_top5.size > 0 else None
        exact_fpr5_050 = (
            float(np.mean(neg_pred_px_050 >= 5))
            if (abs(tau - 0.50) < 1e-6 and neg_pred_px_050.size > 0)
            else None
        )
        sweep.append({
            "threshold": float(tau),
            "pos_iou": iou,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "pred_area_ha": pred_area_ha,
            "gt_area_ha": gt_area_ha,
            "pred_gt_area_ratio": ratio,
            "neg_top5_fpr_upper": neg_top5_fpr,
            "neg_exact_fpr5_at_050": exact_fpr5_050,
        })

    return {
        "npz_path": str(npz_path),
        "n_pos_sites": len(site_ids),
        "n_neg_chips": int(neg_top5.size),
        "total_gt_px": int(total_gt_px),
        "total_gt_area_ha": float(total_gt_px * PX_AREA_HA),
        "bin_edges": [float(x) for x in edges],
        "fg_hist_density": [float(c / (fg_total * bin_width)) for c in fg_counts],
        "fg_hist_fraction": [float(c / fg_total) for c in fg_counts],
        "bg_hist_fraction": [float(c / bg_total) for c in bg_counts],
        "fg_mean_prob": fg_mean,
        "fg_quantiles": fg_quantiles,
        "fg_frac_lt_050": fg_frac_lt_050,
        "fg_frac_010_to_050": fg_frac_010_050,
        "fg_frac_ge_050": fg_frac_ge_050,
        "sweep": sweep,
    }


def _eval_exact_negative_fpr_sweep(
    repo_root: Path,
    variant: str,
    seeds: Sequence[int],
    thresholds: Sequence[float],
    manifest_path: Path,
    device_str: str = "cuda",
    batch_size: int = 16,
) -> Optional[Dict[str, List[float]]]:
    """Optional GPU/CPU pass over the 210 negative test chips for exact FPR@5(tau) curves."""
    import torch
    from src.data.normalization import CANONICAL_S2_BANDS, resolve_norm_stats
    from src.training.eval_external_partition import _build_model_from_entry

    ckpt_paths = [repo_root / f"experiments/checkpoints/{variant}_all_seed{int(s)}/final_model.pt" for s in seeds]
    if not all(p.is_file() for p in ckpt_paths):
        return None
    if not manifest_path.is_file():
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    neg_entries = sorted(
        [c for c in manifest if c.get("split") == "test" and not bool(c.get("is_positive", True))],
        key=lambda c: c["chip_id"],
    )
    if not neg_entries:
        return None
    if not (repo_root / str(neg_entries[0]["img_path"]).replace("\\", "/")).is_file():
        return None

    raw_imgs = [np.load(repo_root / str(c["img_path"]).replace("\\", "/")).astype(np.float32) for c in neg_entries]
    norm_stats, _ = resolve_norm_stats("target_welford", base_dir=repo_root)
    band_to_idx = {b: i for i, b in enumerate(CANONICAL_S2_BANDS)}
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    per_seed_fpr5: List[List[float]] = []
    per_seed_fpha: List[List[float]] = []
    for ckpt_p in ckpt_paths:
        entry = {"dir_name": ckpt_p.parent.name, "ckpt_kind": "final", "ckpt_path": str(ckpt_p)}
        try:
            payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(ckpt_p, map_location="cpu")
        model, bands, _, _ = _build_model_from_entry(entry, payload, repo_root, device)
        idxs = [band_to_idx[b] for b in bands]
        means = np.array([norm_stats[b]["mean"] for b in bands], dtype=np.float32)[:, None, None]
        stds = np.array([max(1e-6, norm_stats[b]["std"]) for b in bands], dtype=np.float32)[:, None, None]
        x_all = np.stack([(im[idxs] - means) / stds for im in raw_imgs], axis=0)

        probs_chunks = []
        with torch.no_grad():
            for st in range(0, len(x_all), batch_size):
                xb = torch.from_numpy(x_all[st : st + batch_size]).to(device)
                lg = model(xb).float()
                if lg.ndim == 4 and lg.shape[1] == 1:
                    lg = lg[:, 0]
                probs_chunks.append(torch.sigmoid(lg).cpu().numpy())
        probs_neg = np.concatenate(probs_chunks, axis=0)  # (N_neg, H, W)
        fpr_curve = []
        ha_curve = []
        for tau in thresholds:
            fp_px_per_chip = (probs_neg > tau).sum(axis=(1, 2))
            fpr_curve.append(float(np.mean(fp_px_per_chip >= 5)))
            ha_curve.append(float(fp_px_per_chip.sum() * PX_AREA_HA))
        per_seed_fpr5.append(fpr_curve)
        per_seed_fpha.append(ha_curve)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    arr_fpr = np.asarray(per_seed_fpr5, dtype=np.float64)
    arr_ha = np.asarray(per_seed_fpha, dtype=np.float64)
    return {
        "n_neg_chips": len(neg_entries),
        "exact_fpr5_mean": [float(x) for x in arr_fpr.mean(axis=0)],
        "exact_fpr5_sd": [float(x) for x in (arr_fpr.std(axis=0, ddof=1) if arr_fpr.shape[0] > 1 else np.zeros(arr_fpr.shape[1]))],
        "exact_fp_area_ha_mean": [float(x) for x in arr_ha.mean(axis=0)],
    }


def aggregate_cohort_calibration(
    seed_analyses: List[dict],
    seeds: Sequence[int],
    exact_neg_sweep: Optional[Dict[str, List[float]]] = None,
) -> dict:
    """Aggregate 3-seed probability histograms and threshold-sweep statistics."""
    n_s = len(seed_analyses)
    edges = seed_analyses[0]["bin_edges"]
    fg_dens = np.array([a["fg_hist_density"] for a in seed_analyses], dtype=np.float64)
    fg_frac = np.array([a["fg_hist_fraction"] for a in seed_analyses], dtype=np.float64)
    bg_frac = np.array([a["bg_hist_fraction"] for a in seed_analyses], dtype=np.float64)

    n_th = len(seed_analyses[0]["sweep"])
    agg_sweep: List[dict] = []
    for ti in range(n_th):
        tau = float(seed_analyses[0]["sweep"][ti]["threshold"])
        ious = [float(a["sweep"][ti]["pos_iou"]) for a in seed_analyses]
        precs = [float(a["sweep"][ti]["precision"]) for a in seed_analyses]
        recs = [float(a["sweep"][ti]["recall"]) for a in seed_analyses]
        ratios = [float(a["sweep"][ti]["pred_gt_area_ratio"]) for a in seed_analyses]
        pred_has = [float(a["sweep"][ti]["pred_area_ha"]) for a in seed_analyses]
        top5_fprs = [a["sweep"][ti]["neg_top5_fpr_upper"] for a in seed_analyses if a["sweep"][ti]["neg_top5_fpr_upper"] is not None]
        rec_row = {
            "threshold": tau,
            "pos_iou_mean": float(np.mean(ious)),
            "pos_iou_sd": float(np.std(ious, ddof=1)) if n_s > 1 else 0.0,
            "precision_mean": float(np.mean(precs)),
            "recall_mean": float(np.mean(recs)),
            "pred_area_ha_mean": float(np.mean(pred_has)),
            "pred_gt_area_ratio_mean": float(np.mean(ratios)),
            "neg_top5_fpr_upper_mean": float(np.mean(top5_fprs)) if top5_fprs else None,
        }
        if exact_neg_sweep is not None:
            rec_row["neg_exact_fpr5_mean"] = float(exact_neg_sweep["exact_fpr5_mean"][ti])
            rec_row["neg_exact_fpr5_sd"] = float(exact_neg_sweep["exact_fpr5_sd"][ti])
            rec_row["neg_exact_fp_area_ha_mean"] = float(exact_neg_sweep["exact_fp_area_ha_mean"][ti])
        agg_sweep.append(rec_row)

    best_row = max(agg_sweep, key=lambda r: r["pos_iou_mean"])
    row_050 = min(agg_sweep, key=lambda r: abs(r["threshold"] - 0.50))

    return {
        "n_seeds": n_s,
        "seeds": [int(s) for s in seeds[:n_s]],
        "bin_edges": edges,
        "fg_hist_density_mean": [float(x) for x in fg_dens.mean(axis=0)],
        "fg_hist_fraction_mean": [float(x) for x in fg_frac.mean(axis=0)],
        "bg_hist_fraction_mean": [float(x) for x in bg_frac.mean(axis=0)],
        "fg_mean_prob_mean": float(np.mean([a["fg_mean_prob"] for a in seed_analyses])),
        "fg_median_prob_mean": float(np.mean([a["fg_quantiles"].get("p50", 0.0) for a in seed_analyses])),
        "fg_frac_lt_050_mean": float(np.mean([a["fg_frac_lt_050"] for a in seed_analyses])),
        "fg_frac_010_to_050_mean": float(np.mean([a["fg_frac_010_to_050"] for a in seed_analyses])),
        "fg_frac_ge_050_mean": float(np.mean([a["fg_frac_ge_050"] for a in seed_analyses])),
        "iou_at_050_mean": float(row_050["pos_iou_mean"]),
        "pred_gt_area_ratio_at_050": float(row_050["pred_gt_area_ratio_mean"]),
        "optimal_threshold_tau_star": float(best_row["threshold"]),
        "iou_at_tau_star_mean": float(best_row["pos_iou_mean"]),
        "delta_iou_tau_star_minus_050": float(best_row["pos_iou_mean"] - row_050["pos_iou_mean"]),
        "has_exact_neg_sweep": exact_neg_sweep is not None,
        "sweep": agg_sweep,
        "per_seed": {
            str(int(s)): {
                "fg_mean_prob": a["fg_mean_prob"],
                "fg_quantiles": a["fg_quantiles"],
                "fg_frac_lt_050": a["fg_frac_lt_050"],
                "iou_at_050": min(a["sweep"], key=lambda r: abs(r["threshold"] - 0.50))["pos_iou"],
                "iou_at_010": min(a["sweep"], key=lambda r: abs(r["threshold"] - 0.10))["pos_iou"],
                "pred_area_ha_at_050": min(a["sweep"], key=lambda r: abs(r["threshold"] - 0.50))["pred_area_ha"],
            }
            for s, a in zip(seeds, seed_analyses)
        },
    }


def render_calibration_figure(report: dict, output_png: Path) -> Optional[str]:
    """Render 2-panel 300-DPI diagnostic figure (probability histogram + threshold/FPR sweep)."""
    cohorts = report.get("cohorts") or {}
    if not cohorts:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
    })

    fig = plt.figure(figsize=(12.4, 4.85), dpi=300)
    gs = GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.35, 1.0], wspace=0.33, hspace=0.14)
    ax_hist = fig.add_subplot(gs[:, 0])
    ax_iou = fig.add_subplot(gs[0, 1])
    ax_fpr = fig.add_subplot(gs[1, 1], sharex=ax_iou)

    spec_by_key = {s["key"]: s for s in COHORT_SPECS}
    hist_order = ["dinov2_lora", "prithvi_6b_lora", "prithvi_rgb_lora", "prithvi_6b_probe"]

    # Panel (a): Foreground pixel probability histograms
    ax_hist.axvspan(0.10, 0.50, color="#fdebd0", alpha=0.55, zorder=0, label="Under-confident zone [0.10, 0.50)")
    ax_hist.axvline(0.50, color="#222222", linestyle="--", linewidth=1.2, zorder=4)
    for k in hist_order:
        if k not in cohorts:
            continue
        c = cohorts[k]
        sp = spec_by_key[k]
        edges = np.asarray(c["bin_edges"], dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        frac_pct = np.asarray(c["fg_hist_fraction_mean"], dtype=np.float64) * 100.0
        lbl = f"{sp['label']} (<0.50: {c['fg_frac_lt_050_mean'] * 100:.1f}%)"
        is_rgb = k == "prithvi_rgb_lora"
        ax_hist.fill_between(centers, frac_pct, step="mid", color=sp["color"], alpha=0.10 if is_rgb else 0.22, zorder=2)
        ax_hist.step(
            centers, frac_pct, where="mid", color=sp["color"],
            linewidth=1.65, linestyle="--" if is_rgb else "-", label=lbl, zorder=3.5 if is_rgb else 3
        )

    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.set_xlabel("Predicted PV Probability on Ground-Truth PV Pixels")
    ax_hist.set_ylabel("Share of Ground-Truth PV Pixels per Bin (%)")
    ax_hist.set_title("(a) Foreground Probability Distribution (113 Sites, 3 Seeds)", fontweight="bold", pad=8)
    ax_hist.grid(True, linestyle=":", alpha=0.45)
    ax_hist.legend(loc="upper center", frameon=True, framealpha=0.94)
    ax_hist.text(0.52, ax_hist.get_ylim()[1] * 0.62, "Default\n$\\tau=0.50$", fontsize=8.2, color="#222222", va="top")

    # Panel (b) Top: Pooled Pos-IoU vs threshold
    ax_iou.axvline(0.50, color="#222222", linestyle="--", linewidth=1.1, zorder=1)
    for sp in COHORT_SPECS:
        k = sp["key"]
        if k not in cohorts:
            continue
        c = cohorts[k]
        sw = c["sweep"]
        taus = np.array([r["threshold"] for r in sw], dtype=np.float64)
        ious = np.array([r["pos_iou_mean"] for r in sw], dtype=np.float64)
        sds = np.array([r["pos_iou_sd"] for r in sw], dtype=np.float64)
        ax_iou.plot(taus, ious, color=sp["color"], linewidth=1.8, marker="o", markersize=3.2, label=sp["label"], zorder=3)
        ax_iou.fill_between(taus, np.clip(ious - sds, 0, 1), np.clip(ious + sds, 0, 1), color=sp["color"], alpha=0.14, zorder=2)
        best_i = int(np.argmax(ious))
        ax_iou.scatter([taus[best_i]], [ious[best_i]], color=sp["color"], marker="*", s=85, edgecolor="black", linewidth=0.5, zorder=5)

    ax_iou.set_ylabel("Pooled Pos-IoU")
    ax_iou.set_title("(b) Threshold Sweep: IoU vs. Desert False Alarms", fontweight="bold", pad=8)
    ax_iou.grid(True, linestyle=":", alpha=0.45)
    ax_iou.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)
    plt.setp(ax_iou.get_xticklabels(), visible=False)

    # Panel (b) Bottom: Negative control FPR@5 vs threshold
    ax_fpr.axvline(0.50, color="#222222", linestyle="--", linewidth=1.1, zorder=1)
    any_exact = any(cohorts[k].get("has_exact_neg_sweep") for k in cohorts)
    for sp in COHORT_SPECS:
        k = sp["key"]
        if k not in cohorts:
            continue
        c = cohorts[k]
        sw = c["sweep"]
        taus = np.array([r["threshold"] for r in sw], dtype=np.float64)
        if c.get("has_exact_neg_sweep"):
            fprs = np.array([r["neg_exact_fpr5_mean"] * 100.0 for r in sw], dtype=np.float64)
        else:
            fprs = np.array([(r["neg_top5_fpr_upper_mean"] or 0.0) * 100.0 for r in sw], dtype=np.float64)
        ax_fpr.plot(taus, fprs, color=sp["color"], linewidth=1.6, linestyle="-" if c.get("has_exact_neg_sweep") else "--")

    ax_fpr.set_xlim(0.05, 0.95)
    ax_fpr.set_xlabel("Probability Threshold ($\\tau$)")
    ax_fpr.set_ylabel("Exact FPR@5 (%)" if any_exact else "Top-5 FPR Upper (%)")
    ax_fpr.grid(True, linestyle=":", alpha=0.45)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return str(output_png)


def run_prithvi_calibration_audit(
    repo_root: str | Path = ".",
    output_json: str | Path = "experiments/logs/prithvi_calibration_audit.json",
    output_fig: str | Path = "reports/figures/fig9_prithvi_calibration.png",
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    eval_neg_exact: bool = False,
    device_str: str = "cuda",
    batch_size: int = 16,
) -> dict:
    """Run full Prithvi vs. DINOv2 probability-calibration & threshold-sweep audit."""
    root = Path(repo_root).resolve()
    out_p = root / output_json if not Path(output_json).is_absolute() else Path(output_json)
    fig_p = root / output_fig if not Path(output_fig).is_absolute() else Path(output_fig)
    man_p = root / manifest_path if not Path(manifest_path).is_absolute() else Path(manifest_path)

    cohorts_out: Dict[str, dict] = {}
    for sp in COHORT_SPECS:
        variant = sp["key"]
        npz_paths = discover_cohort_prob_npz(root, variant, seeds=seeds)
        if not npz_paths:
            print(f"[WARN] Missing 3-seed float16-prob .npz archives for {variant}; skipping.", flush=True)
            continue
        seed_analyses = [analyze_single_npz_calibration(p) for p in npz_paths]
        exact_neg = None
        if eval_neg_exact:
            exact_neg = _eval_exact_negative_fpr_sweep(
                repo_root=root,
                variant=variant,
                seeds=seeds,
                thresholds=THRESH_GRID,
                manifest_path=man_p,
                device_str=device_str,
                batch_size=batch_size,
            )
        agg = aggregate_cohort_calibration(seed_analyses, seeds=seeds, exact_neg_sweep=exact_neg)
        agg["label"] = sp["label"]
        agg["npz_sources"] = [str(p.relative_to(root)) if p.is_relative_to(root) else str(p) for p in npz_paths]
        cohorts_out[variant] = agg
        print(
            f"[Calibration {variant:<18s}] FG<0.50={agg['fg_frac_lt_050_mean']*100:5.1f}% "
            f"| MedianFG={agg['fg_median_prob_mean']:.3f} "
            f"| IoU@0.50={agg['iou_at_050_mean']:.4f} "
            f"| tau*={agg['optimal_threshold_tau_star']:.2f} "
            f"-> IoU@tau*={agg['iou_at_tau_star_mean']:.4f} "
            f"({agg['delta_iou_tau_star_minus_050']*100:+.2f} pp) | exact_neg={agg['has_exact_neg_sweep']}",
            flush=True,
        )

    report = {
        "protocol": "prithvi_vs_dinov2_probability_calibration_audit",
        "seeds": [int(s) for s in seeds],
        "thresholds": list(THRESH_GRID),
        "n_hist_bins": int(HIST_BINS),
        "eval_neg_exact": bool(eval_neg_exact),
        "cohorts": cohorts_out,
    }
    fig_written = render_calibration_figure(report, fig_p)
    report["figure_path"] = str(fig_p.relative_to(root)) if (fig_written and fig_p.is_relative_to(root)) else fig_written

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp")
    tmp_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    print(f"Saved Prithvi calibration audit -> {out_p} (figure -> {fig_written})", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prithvi-100M vs. DINOv2-LoRA probability-calibration audit.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output", default="experiments/logs/prithvi_calibration_audit.json")
    parser.add_argument("--output-fig", default="reports/figures/fig9_prithvi_calibration.png")
    parser.add_argument("--manifest", default="data/processed/chips/manifest.json")
    parser.add_argument("--seeds", default="42,7,2024")
    parser.add_argument("--eval-neg-exact", action="store_true", help="Also run exact 210-control negative sweep from final_model.pt")
    parser.add_argument("--render-only", action="store_true", help="Re-render the calibration figure directly from an existing --output JSON without .npz archives")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.render_only:
        root = Path(args.repo_root).resolve()
        in_p = Path(args.output) if Path(args.output).is_absolute() else (root / args.output)
        fig_p = Path(args.output_fig) if Path(args.output_fig).is_absolute() else (root / args.output_fig)
        if not in_p.exists():
            raise FileNotFoundError(f"Missing calibration audit JSON for --render-only: {in_p}")
        report = json.loads(in_p.read_text(encoding="utf-8"))
        out_path = render_calibration_figure(report, fig_p)
        print(f"Rendered Prithvi calibration figure from {in_p} -> {out_path}", flush=True)
        return

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_prithvi_calibration_audit(
        repo_root=args.repo_root,
        output_json=args.output,
        output_fig=args.output_fig,
        manifest_path=args.manifest,
        seeds=seeds,
        eval_neg_exact=args.eval_neg_exact,
        device_str=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

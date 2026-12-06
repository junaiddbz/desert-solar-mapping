"""
src/visualization/plot_curves.py
================================
Publication-quality scientific visualization for the desert solar farm mapping benchmark.
Generates Fixed-Final IEEE-style figures matching main tables:
- Figure 1: Sample-efficiency scaling curves (Fixed-Final Test IoU vs Site Budget).
- Figure 2: Cross-regional Fixed-Final IoU (Morocco Final Val vs Algeria & Egypt Sub-Strata).
- Figure 3: Observed spectral contrast profiles (Source temperate vs Egypt quartz sand).
- Figure 5: Stratified Fixed-Final desert false-alarm audit & primary control denominators.
- Figure 6: Observed cross-biome Welford shift and regional Fixed-Final recovery.
- Figure 7: Sahara Fixed-Final mechanism isolations & out-of-region 6-country external transfer.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Style configuration for academic publications
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 2.2,
    "lines.markersize": 7,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_benchmark_data():
    adapt_path = Path("experiments/logs/adaptation_results.json")
    unet_path = Path("experiments/logs/unet_source_results.json")
    spec_path = Path("experiments/logs/spectral_baselines_results.json")
    unet_ctrl_path = Path("experiments/logs/unet_target_controls_ep50.json")
    unet_sweep_path = unet_ctrl_path if unet_ctrl_path.exists() else Path("experiments/logs/unet_target_sweep_results.json")

    with open(adapt_path, encoding="utf-8") as f:
        adapt_runs = json.load(f)
    with open(unet_path, encoding="utf-8") as f:
        unet_res = json.load(f)
    with open(spec_path, encoding="utf-8") as f:
        spec_res = json.load(f)
    unet_sweep = json.loads(unet_sweep_path.read_text(encoding="utf-8")) if unet_sweep_path.exists() else []

    return adapt_runs, unet_res, spec_res, unet_sweep


def _get_train_site_count() -> int:
    manifest_p = Path("data/processed/chips/manifest.json")
    if manifest_p.exists():
        with open(manifest_p, encoding="utf-8") as f:
            entries = json.load(f)
        sites = {c["site_id"] for c in entries if c.get("split") == "train" and c.get("is_positive", True)}
        if sites:
            return len(sites)
    return 100


def _fin_metric(run: dict, key: str, fallback_key: str | None = None) -> float:
    fe = run.get("final_epoch_metrics") or {}
    if key in fe and fe[key] is not None:
        return float(fe[key])
    if fallback_key and fallback_key in fe and fe[fallback_key] is not None:
        return float(fe[fallback_key])
    return float(run[key])


def plot_scaling_curves(adapt_runs, unet_res, spec_res, unet_sweep=None):
    """Figure 1: Fixed-Final sample-efficiency scaling curves across LoRA, Conv Probe, U-Net, and baselines."""
    fig, ax = plt.subplots(figsize=(9.6, 5.9))

    n_all_sites = _get_train_site_count()
    sites_numeric = [5, 20, n_all_sites]

    fp32_dino_path = Path("experiments/logs/fp32_all_dinov2_lora.json")
    fp32_dino_runs = json.loads(fp32_dino_path.read_text(encoding="utf-8")) if fp32_dino_path.exists() else []

    curves = [
        ("dinov2_lora", "DINOv2 (RGB) + LoRA (3s, Fin; FP32 at 113)", "#1f77b4", "o", "-", True),
        ("dinov2_probe", "DINOv2 (RGB) + ConvProbe (3s, Fin)", "#1f77b4", "o", "--", False),
        ("prithvi_6b_lora", "Prithvi-100M (6B) + LoRA (3s, Fin)", "#d95f02", "s", "-", True),
        ("prithvi_rgb_lora", "Prithvi-100M (RGB) + LoRA (3s, Fin)", "#e7298a", "^", "-.", False),
        ("prithvi_6b_probe", "Prithvi-100M (6B) + ConvProbe (3s, Fin)", "#d95f02", "s", "--", False),
    ]

    dino_means = []
    y_upper_vals = []
    for var_key, label, color, marker, ls, shade_ci in curves:
        means, los, his = [], [], []
        for sc in [5, 20, "all"]:
            if var_key == "dinov2_lora" and sc == "all" and fp32_dino_runs:
                runs = fp32_dino_runs
            else:
                runs = [
                    r for r in adapt_runs
                    if r.get("variant", r.get("model")) == var_key
                    and (r["site_count"] == sc or str(r["site_count"]) == str(sc))
                ]
            if not runs:
                continue
            means.append(np.mean([_fin_metric(r, "test_point_iou") for r in runs]))
            los.append(np.mean([_fin_metric(r, "test_ci_lower") for r in runs]))
            his.append(np.mean([_fin_metric(r, "test_ci_upper") for r in runs]))
        if len(means) != 3:
            continue
        y_upper_vals.extend(his if shade_ci else means)
        ax.plot(sites_numeric, means, marker=marker, linestyle=ls, color=color, label=label, zorder=4)
        if shade_ci:
            ax.fill_between(sites_numeric, los, his, color=color, alpha=0.10, zorder=3)
        if var_key == "dinov2_lora":
            dino_means = means

    # Matched-budget Target U-Net 3-seed Fixed-Final curve
    u_means = []
    if unet_sweep:
        u_los, u_his = [], []
        for sc in [5, 20, "all"]:
            sub = [r for r in unet_sweep if str(r.get("site_count")) == str(sc)]
            if sub:
                u_means.append(np.mean([_fin_metric(r, "test_point_iou") for r in sub]))
                u_los.append(np.mean([_fin_metric(r, "test_ci_lower") for r in sub]))
                u_his.append(np.mean([_fin_metric(r, "test_ci_upper") for r in sub]))
        if len(u_means) == 3:
            y_upper_vals.extend(u_his)
            ax.plot(
                sites_numeric, u_means, marker="D", linestyle="-", color="#9467bd",
                linewidth=2.3, label="Target U-Net (from-ImageNet, 3s, Fin)", zorder=5
            )
            ax.fill_between(sites_numeric, u_los, u_his, color="#9467bd", alpha=0.08, zorder=2)

    # Source-FT U-Net (50 ep, 3s, Fin) across all three budgets {5, 20, 113}
    srcft_path = Path("experiments/logs/unet_source_ft_ep50.json")
    sft_all_path = Path("experiments/logs/follow_up_source_ft_all.json")
    if srcft_path.exists():
        srcft_runs = json.loads(srcft_path.read_text(encoding="utf-8"))
        s_all_runs = json.loads(sft_all_path.read_text(encoding="utf-8")) if sft_all_path.exists() else []
        s_pts, s_means = [], []
        for sc, pt in ((5, 5), (20, 20)):
            sub = [r for r in srcft_runs if str(r.get("site_count")) == str(sc)]
            if sub:
                s_pts.append(pt)
                s_means.append(np.mean([_fin_metric(r, "test_point_iou") for r in sub]))
        if s_all_runs:
            s_pts.append(n_all_sites)
            s_means.append(np.mean([_fin_metric(r, "test_point_iou") for r in s_all_runs]))
        if s_means:
            y_upper_vals.extend(s_means)
            ax.plot(
                s_pts, s_means, marker="X", linestyle="-.", color="#8c564b",
                linewidth=2.1, markersize=8.0, label="Source-FT U-Net (3e-4, s=42, 3s, Fin)", zorder=6
            )

    # Source-paired Gulf-CV 1e-4 Source-FT U-Net (50 ep, 3s, Fin) across {5, 20, 113}
    cv_sft_path = Path("experiments/logs/source_ft_srcpaired_cv_lr.json")
    if cv_sft_path.exists():
        cv_runs = json.loads(cv_sft_path.read_text(encoding="utf-8"))
        cv_pts, cv_means = [], []
        for sc, pt in ((5, 5), (20, 20), ("all", n_all_sites)):
            sub = [r for r in cv_runs if str(r.get("site_count")) == str(sc)]
            if sub:
                cv_pts.append(pt)
                cv_means.append(np.mean([_fin_metric(r, "test_point_iou") for r in sub]))
        if cv_means:
            y_upper_vals.extend(cv_means)
            ax.plot(
                cv_pts, cv_means, marker="P", linestyle="-", color="#006d2c",
                linewidth=2.4, markersize=8.5, label="Source-FT U-Net (CV 1e-4, src-paired, 3s, Fin)", zorder=7
            )

    # Source-pretrained DINOv2-LoRA Src->Tgt (30 ep, 3s, Fin) across {5, 20, 113}
    dn_src_path = Path("experiments/logs/follow_up_dinov2_src_init.json")
    if dn_src_path.exists():
        dn_src_runs = json.loads(dn_src_path.read_text(encoding="utf-8"))
        d_means = []
        for sc in (5, 20, "all"):
            sub = [r for r in dn_src_runs if str(r.get("site_count")) == str(sc)]
            if sub:
                d_means.append(np.mean([_fin_metric(r, "test_point_iou") for r in sub]))
        if len(d_means) == 3:
            y_upper_vals.extend(d_means)
            ax.plot(
                sites_numeric, d_means, marker="*", linestyle=":", color="#17becf",
                linewidth=2.2, markersize=9.0, label="DINOv2-LoRA Src\u2192Tgt (30 ep, 3s, Fin)", zorder=6
            )

    # Zero-step and non-neural reference lines (prefer 3-seed temperate source means when logged)
    rf_iou = spec_res["random_forest"]["test_mean_iou"]
    ax.axhline(rf_iou, color="#637939", linestyle="--", linewidth=1.5,
               label=f"Pixel Random Forest (6B+Indices): {rf_iou:.3f}", zorder=2)

    st_iou = spec_res["spectral_threshold"]["test_mean_iou"]
    ax.axhline(st_iou, color="#7f7f7f", linestyle=":", linewidth=1.5,
               label=f"Spectral Threshold Floor: {st_iou:.3f}", zorder=2)

    ms_tta_p = Path("experiments/logs/source_unet_multiseed_tta.json")
    if ms_tta_p.exists():
        ms_conds = json.loads(ms_tta_p.read_text(encoding="utf-8")).get("conditions", {})
        src3_iou = float(ms_conds["source_welford_base"]["mean_pos_iou"])
        tw3_iou = float(ms_conds["target_welford_base"]["mean_pos_iou"])
        y_upper_vals.extend([src3_iou, tw3_iou])
        ax.axhline(src3_iou, color="#d62728", linestyle="-.", linewidth=1.5,
                   label=f"Source-Only Transfer (Src-Welf, 3s): {src3_iou:.3f}", zorder=2)
        ax.axhline(tw3_iou, color="#bcbd22", linestyle=(0, (5, 2, 1, 2)), linewidth=1.6,
                   label=f"Source U-Net (0-Step Tgt-Welf, 3s): {tw3_iou:.3f}", zorder=2)
    else:
        unet_iou = unet_res["test_mean_iou"]
        y_upper_vals.append(unet_iou)
        ax.axhline(unet_iou, color="#d62728", linestyle="-.", linewidth=1.5,
                   label=f"Source-Only Transfer (Src-Welf): {unet_iou:.3f}", zorder=2)

        norm_p = Path("experiments/logs/source_unet_norm_ablation.json")
        if norm_p.exists():
            norm_d = json.loads(norm_p.read_text(encoding="utf-8")).get("conditions", {})
            if "target_welford" in norm_d:
                tw_iou = float(norm_d["target_welford"]["test_point_iou"])
                y_upper_vals.append(tw_iou)
                ax.axhline(tw_iou, color="#bcbd22", linestyle=(0, (5, 2, 1, 2)), linewidth=1.6,
                           label=f"Source U-Net (0-Step Tgt-Welf): {tw_iou:.3f}", zorder=2)

    top_ylim = max(0.86, (max(y_upper_vals) if y_upper_vals else 0.74) + 0.08)

    if dino_means:
        ep50_path = Path("experiments/logs/ten_seed_dinov2_20_ep50.json")
        ep80_path = Path("experiments/logs/ablation_dinov2_20_ep80_const.json")
        if ep50_path.exists() and ep80_path.exists():
            d50 = json.loads(ep50_path.read_text(encoding="utf-8"))
            d80 = json.loads(ep80_path.read_text(encoding="utf-8"))
            f50 = float(np.mean([r["final_epoch_metrics"]["test_point_iou"] for r in d50]))
            f80 = float(np.mean([r["final_epoch_metrics"]["test_point_iou"] for r in d80]))
            note_txt = f"DINOv2-LoRA @ 20 sites: {dino_means[1]:.3f} (3s, Fin)\n10-seed (50 / 80 ep Fin): {f50:.3f} / {f80:.3f}"
        else:
            note_txt = f"DINOv2-LoRA @ 20 sites: {dino_means[1]:.3f} (Fin)"
        ax.annotate(
            note_txt,
            xy=(20.0, dino_means[1] - 0.006),
            xytext=(26.5, 0.402),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.6, connectionstyle="arc3,rad=-0.16"),
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#1f77b4", alpha=0.95),
            zorder=7,
        )

    ax.set_xscale("log")
    ax.set_xticks(sites_numeric)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Target Domain Supervision Budget (Number of Labeled Positive Sites)")
    ax.set_ylabel("Fixed-Final Pooled Test IoU (Held-Out Desert)")
    ax.set_ylim(-0.02, top_ylim)
    ax.set_xlim(4.5, n_all_sites * 1.12)
    ax.grid(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.2,
        handlelength=3.0,
        framealpha=0.95,
        facecolor="white",
    )

    out_file = OUTPUT_DIR / "fig1_scaling_curves.png"
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_generalization_gap(adapt_runs, unet_sweep=None):
    """Figure 2: Fixed-Final cross-regional IoU across MA Final Val, DZ (30), EG_utility (4), and EG_small (5)."""
    da_path = Path("experiments/logs/drive_audit_report.json")
    sft_all_path = Path("experiments/logs/follow_up_source_ft_all.json")
    dn_src_path = Path("experiments/logs/follow_up_dinov2_src_init.json")
    da = json.loads(da_path.read_text(encoding="utf-8"))
    sg = da["single_and_group_npz_breakdowns"]

    opt2_path = Path("experiments/logs/checkpointed_and_external_audits.json")
    ckpt_reg = None
    if opt2_path.exists():
        opt2_data = json.loads(opt2_path.read_text(encoding="utf-8"))
        ckpt_reg = (opt2_data.get("checkpointed_dinov2_contrasts") or {}).get("ckpt_dinov2_regional_summary", {}).get("per_region")

    sft_all_runs = json.loads(sft_all_path.read_text(encoding="utf-8")) if sft_all_path.exists() else []
    dn_src_runs = [r for r in json.loads(dn_src_path.read_text(encoding="utf-8")) if str(r.get("site_count")) == "all"] if dn_src_path.exists() else []

    fp32_dino_path = Path("experiments/logs/fp32_all_dinov2_lora.json")
    fp32_dino_runs = json.loads(fp32_dino_path.read_text(encoding="utf-8")) if fp32_dino_path.exists() else []
    dino_ma_fin = (
        np.mean([r["final_epoch_metrics"]["val_iou_micro"] for r in fp32_dino_runs])
        if fp32_dino_runs
        else np.mean([r["final_epoch_metrics"]["val_iou_micro"] for r in adapt_runs if r["variant"] == "dinov2_lora" and r["site_count"] == "all"])
    )

    fp32_all_path = Path("experiments/logs/fp32_fixed_final_metrics.json")
    fp32_ckpts = json.loads(fp32_all_path.read_text(encoding="utf-8")).get("checkpoints", {}) if fp32_all_path.exists() else {}
    cv_sft_path = Path("experiments/logs/source_ft_srcpaired_cv_lr.json")
    cv_sft_all_runs = [r for r in json.loads(cv_sft_path.read_text(encoding="utf-8")) if str(r.get("site_count")) == "all"] if cv_sft_path.exists() else []
    def_sft_path = Path("experiments/logs/source_ft_srcpaired_default_lr.json")
    def_sft_all_runs = [r for r in json.loads(def_sft_path.read_text(encoding="utf-8")) if str(r.get("site_count")) == "all"] if def_sft_path.exists() else []
    tgt_ckpt_path = Path("experiments/logs/target_unet_6b_all_checkpointed.json")
    tgt_ckpt_runs = [r for r in json.loads(tgt_ckpt_path.read_text(encoding="utf-8")) if str(r.get("site_count")) == "all"] if tgt_ckpt_path.exists() else []

    has_fp32_tgt = any(k.startswith("unet_target_all_seed") and k.endswith(":final:target_welford") for k in fp32_ckpts)
    has_fp32_def = any(k.startswith("unet_source_ft_srcpaired_all_lr0.0003_seed") and k.endswith(":final:target_welford") for k in fp32_ckpts)

    specs = [
        ("DINOv2\n(RGB LoRA, FP32 3s)", "primary_dinov2_lora_all_3s_final", dino_ma_fin),
        ("DINOv2\n(ConvProbe)", "primary_dinov2_probe_all_3s_final",
         np.mean([r["final_epoch_metrics"]["val_iou_micro"] for r in adapt_runs if r["variant"] == "dinov2_probe" and r["site_count"] == "all"])),
        ("DINOv2\nSrc\u2192Tgt", "dinov2_src_init_all_3s_final",
         np.mean([r["final_epoch_metrics"]["val_iou_micro"] for r in dn_src_runs]) if dn_src_runs else 0.0),
        ("Target U-Net\n(6B, FP32 3s)" if has_fp32_tgt else "Target U-Net\n(6B, archive 3s)",
         "fp32_target_unet_all" if has_fp32_tgt else "primary_unet_target_all_3s_final",
         np.mean([r["final_epoch_metrics"]["val_iou"] for r in tgt_ckpt_runs]) if (has_fp32_tgt and tgt_ckpt_runs)
         else np.mean([r["final_epoch_metrics"]["val_iou"] for r in (unet_sweep or []) if str(r.get("site_count")) == "all"])),
        ("Source-FT\n(3e-4, src-paired)" if has_fp32_def else "Source-FT\n(3e-4, s=42)",
         "fp32_sft_srcpaired_3e4_all" if has_fp32_def else "source_ft_all_3s_final",
         np.mean([r["final_epoch_metrics"]["val_iou"] for r in def_sft_all_runs]) if (has_fp32_def and def_sft_all_runs)
         else (np.mean([r["final_epoch_metrics"]["val_iou"] for r in sft_all_runs]) if sft_all_runs else 0.0)),
        ("Source-FT\n(CV 1e-4, src-paired)", "fp32_cv_1e4_all",
         np.mean([r["final_epoch_metrics"]["val_iou"] for r in cv_sft_all_runs]) if cv_sft_all_runs else 0.0),
        ("Prithvi\n(6B LoRA)", "primary_prithvi_6b_lora_all_3s_final",
         np.mean([r["final_epoch_metrics"]["val_iou_micro"] for r in adapt_runs if r["variant"] == "prithvi_6b_lora" and r["site_count"] == "all"])),
    ]

    fp32_prefix_map = {
        "fp32_target_unet_all": "unet_target_all_seed",
        "fp32_sft_srcpaired_3e4_all": "unet_source_ft_srcpaired_all_lr0.0003_seed",
        "fp32_cv_1e4_all": "unet_source_ft_srcpaired_all_lr0.0001_seed",
    }

    labels, ma_vals, dz_vals, egu_vals, egs_vals = [], [], [], [], []
    for lbl, sg_key, ma_fin in specs:
        if sg_key in fp32_prefix_map:
            pref = fp32_prefix_map[sg_key]
            fp_rows = [v for k, v in fp32_ckpts.items() if k.startswith(pref) and k.endswith(":final:target_welford")]
            if not fp_rows:
                continue
            labels.append(lbl)
            ma_vals.append(float(ma_fin))
            dz_vals.append(float(np.mean([r["regional_breakdown"]["DZ"]["pooled_iou"] for r in fp_rows])))
            egu_vals.append(float(np.mean([r["regional_breakdown"]["EG_utility"]["pooled_iou"] for r in fp_rows])))
            egs_vals.append(float(np.mean([r["regional_breakdown"]["EG_small"]["pooled_iou"] for r in fp_rows])))
            continue
        if sg_key not in sg:
            continue
        rb = sg[sg_key]["mean_regional_breakdown"]
        labels.append(lbl)
        ma_vals.append(float(ma_fin))
        if sg_key == "primary_dinov2_lora_all_3s_final" and ckpt_reg:
            dz_vals.append(float(ckpt_reg["DZ"]["pooled_iou_mean"]))
            egu_vals.append(float(ckpt_reg["EG_utility"]["pooled_iou_mean"]))
            egs_vals.append(float(ckpt_reg["EG_small"]["pooled_iou_mean"]))
        else:
            dz_vals.append(float(rb["DZ"]["mean_pooled_iou"]))
            egu_vals.append(float(rb["EG_utility"]["mean_pooled_iou"]))
            egs_vals.append(float(rb["EG_small"]["mean_pooled_iou"]))

    fig, ax = plt.subplots(figsize=(15.0, 5.1))
    x = np.arange(len(labels)) * 1.30
    w = 0.215
    step = 0.242

    bars = [
        ax.bar(x - 1.5 * step, ma_vals, w, label="Morocco Val (Final Epoch)", color="#4575b4", edgecolor="black", linewidth=0.7),
        ax.bar(x - 0.5 * step, dz_vals, w, label="Algeria Test (30 Utility)", color="#fc8d59", edgecolor="black", linewidth=0.7),
        ax.bar(x + 0.5 * step, egu_vals, w, label="Egypt Utility (4 conf=A/C)", color="#d73027", edgecolor="black", linewidth=0.7),
        ax.bar(x + 1.5 * step, egs_vals, w, label="Egypt Small (5 conf=B)", color="#91bfdb", edgecolor="black", linewidth=0.7),
    ]

    for bgrp in bars:
        for rect in bgrp:
            h = rect.get_height()
            ax.annotate(
                f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                fontsize=6.8, fontweight="bold"
            )

    ax.set_ylabel("Fixed-Final Pooled IoU")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0.0, max(0.92, max(ma_vals + dz_vals + egu_vals + egs_vals) * 1.20))
    ax.grid(axis="y", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, framealpha=0.95, fontsize=9.2)

    out_file = OUTPUT_DIR / "fig2_generalization_gap.png"
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def compute_spectral_contrast_profiles(manifest_path: str = "data/processed/chips/manifest.json") -> dict:
    """Compute mean [B2, B3, B4, B8A, B11, B12] panel vs. background reflectance directly from frozen chips."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Manifest required for Fig. 3 spectral profiles not found: {mpath}")

    with open(mpath, encoding="utf-8") as f:
        manifest = json.load(f)

    def _accumulate(entries):
        pan_sum = np.zeros(6, dtype=np.float64)
        pan_n = 0
        bg_sum = np.zeros(6, dtype=np.float64)
        bg_n = 0
        for c in entries:
            img_p = Path(c["img_path"])
            mask_p = Path(c["mask_path"])
            if not (img_p.exists() and mask_p.exists()):
                raise FileNotFoundError(
                    f"Raw chip raster missing ({img_p}); restore data/processed/chips/*.npy or run prepare_dataset.py to regenerate Fig. 3."
                )
            img = np.load(img_p).astype(np.float64)
            mask = np.load(mask_p).squeeze() > 0.5
            finite = np.all(np.isfinite(img), axis=0)
            pm = mask & finite
            bm = (~mask) & finite
            if pm.any():
                pan_sum += img[:, pm].sum(axis=1)
                pan_n += int(pm.sum())
            if bm.any():
                bg_sum += img[:, bm].sum(axis=1)
                bg_n += int(bm.sum())
        return (
            pan_sum / max(1, pan_n),
            bg_sum / max(1, bg_n),
        )

    src_chips = [c for c in manifest if c.get("split") == "source"]
    eg_pos_chips = [c for c in manifest if c.get("split") == "test" and c.get("region") == "EG" and c.get("is_positive", True)]
    eg_neg_chips = [c for c in manifest if c.get("split") == "test" and c.get("region") == "EG" and not c.get("is_positive", True)]

    src_panel, src_bg = _accumulate(src_chips)
    eg_panel, eg_pos_bg = _accumulate(eg_pos_chips)
    _, eg_neg_bg = _accumulate(eg_neg_chips)
    return {
        "n_source": len(src_chips),
        "n_eg_pos": len(eg_pos_chips),
        "n_eg_neg": len(eg_neg_chips),
        "source_panel": src_panel,
        "source_bg": src_bg,
        "egypt_panel": eg_panel,
        "egypt_pos_bg": eg_pos_bg,
        "egypt_neg_bg": eg_neg_bg,
    }


def plot_spectral_contrast_inversion():
    """Figure 3: Contrast Polarity Profiles across Sentinel-2 Bands computed from frozen rasters."""
    bands = ["B2\n(Blue)", "B3\n(Green)", "B4\n(Red)", "B8A\n(Narrow NIR)", "B11\n(SWIR-1)", "B12\n(SWIR-2)"]
    x = np.arange(len(bands))

    prof = compute_spectral_contrast_profiles()
    source_panel = prof["source_panel"]
    source_bg = prof["source_bg"]
    egypt_panel = prof["egypt_panel"]
    egypt_pos_bg = prof["egypt_pos_bg"]
    egypt_neg_bg = prof["egypt_neg_bg"]

    src_b2_delta = (source_panel[0] - source_bg[0]) / max(1e-9, source_bg[0]) * 100.0
    eg_b2_delta = (egypt_panel[0] - egypt_pos_bg[0]) / max(1e-9, egypt_pos_bg[0]) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)

    ax1.plot(x, source_panel, marker="o", color="#1f77b4", label=f"PV Solar Panel (n={prof['n_source']} chips)", linewidth=2.4)
    ax1.plot(x, source_bg, marker="s", color="#2ca02c", linestyle="--", label="Temperate Background", linewidth=2.2)
    ax1.set_title("(a) Source Domain (Non-MENA Temperate)", fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bands)
    ax1.set_ylabel("Surface Reflectance ([0, 1])")
    y_max = float(max(source_panel.max(), source_bg.max(), egypt_panel.max(), egypt_pos_bg.max(), egypt_neg_bg.max()))
    ax1.set_ylim(0.03, y_max * 1.23)
    ax1.grid(True)
    ax1.legend(loc="upper left")

    ax1.annotate(
        f"Panel BRIGHTER\nthan Soil ({src_b2_delta:+.1f}%)",
        xy=(0, source_panel[0]),
        xytext=(0.25, source_panel[0] + 0.09),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.4),
        fontsize=9,
    )

    ax2.plot(x, egypt_panel, marker="o", color="#1f77b4", label=f"PV Solar Panel (n={prof['n_eg_pos']} EG pos)", linewidth=2.4)
    ax2.plot(x, egypt_pos_bg, marker="^", color="#d95f02", linestyle="--", label="EG Positive-Chip Background", linewidth=2.2)
    ax2.plot(x, egypt_neg_bg, marker="D", color="#a65628", linestyle=":", label=f"EG Negative Controls (n={prof['n_eg_neg']})", linewidth=2.0)
    ax2.set_title("(b) Target Domain (Held-Out Egypt)", fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bands)
    ax2.set_ylim(0.03, y_max * 1.23)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=9)

    ax2.annotate(
        f"Panel DARKER\nthan Sand ({eg_b2_delta:+.1f}%)",
        xy=(0, egypt_panel[0]),
        xytext=(0.25, 0.06),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.4),
        fontsize=9,
    )
    ax2.annotate(
        f"Elevated SWIR-1\n({egypt_pos_bg[4]:.2f} bg / {egypt_neg_bg[4]:.2f} ctrl)",
        xy=(4, egypt_neg_bg[4]),
        xytext=(2.38, egypt_neg_bg[4] + 0.035),
        arrowprops=dict(arrowstyle="->", color="#a65628", lw=1.4),
        fontsize=9,
    )

    plt.suptitle("Observed Cross-Biome Radiometric Shift and Contrast Profiles (Non-Causal)", y=1.02, fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_file = OUTPUT_DIR / "fig3_spectral_contrast_inversion.png"
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_radiometric_shift_summary(unet_res, adapt_runs, unet_sweep=None):
    """Figure 6: Verified cross-biome Welford shift (687 source vs 267 MENA) and Fixed-Final DZ vs EG_utility recovery."""
    ns_src_p = Path("data/splits/norm_stats_source.json")
    ns_tgt_p = Path("data/splits/norm_stats.json")
    da_p = Path("experiments/logs/drive_audit_report.json")
    if not (ns_src_p.exists() and ns_tgt_p.exists() and da_p.exists()):
        raise FileNotFoundError("Missing norm_stats_source.json, norm_stats.json, or drive_audit_report.json for Fig. 6.")

    src_stats = json.loads(ns_src_p.read_text(encoding="utf-8"))
    tgt_stats = json.loads(ns_tgt_p.read_text(encoding="utf-8"))
    da = json.loads(da_p.read_text(encoding="utf-8"))
    tta_b = da["tta_zero_step_breakdowns"]
    sg = da["single_and_group_npz_breakdowns"]

    bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    band_labels = ["B2\n(Blue)", "B3\n(Green)", "B4\n(Red)", "B8A\n(NIR)", "B11\n(SWIR-1)", "B12\n(SWIR-2)"]
    x = np.arange(len(bands))

    src_m = np.array([src_stats[b]["mean"] for b in bands], dtype=np.float64)
    src_s = np.array([src_stats[b]["std"] for b in bands], dtype=np.float64)
    tgt_m = np.array([tgt_stats[b]["mean"] for b in bands], dtype=np.float64)
    tgt_s = np.array([tgt_stats[b]["std"] for b in bands], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Welford channel mean +/- SD
    ax1.plot(x, src_m, marker="s", color="#2ca02c", linewidth=2.3, label="Temperate Source (n=687 train)")
    ax1.fill_between(x, np.maximum(0.0, src_m - src_s), src_m + src_s, color="#2ca02c", alpha=0.16)
    ax1.plot(x, tgt_m, marker="o", color="#d95f02", linewidth=2.3, label="MENA Desert Target (n=267 train)")
    ax1.fill_between(x, np.maximum(0.0, tgt_m - tgt_s), tgt_m + tgt_s, color="#d95f02", alpha=0.16)
    for idx in range(len(bands)):
        z_shift = (tgt_m[idx] - src_m[idx]) / max(1e-9, src_s[idx])
        ax1.annotate(f"+{z_shift:.1f}\u03c3", xy=(x[idx], tgt_m[idx]), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=8.8, color="#a63603", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(band_labels, fontsize=9.8)
    ax1.set_ylabel("Surface Reflectance Mean \u00b1 1 SD")
    ax1.set_ylim(0.0, 0.65)
    ax1.set_title("(a) Domain-Wide Welford Shift (1,629-Chip Lock)", fontweight="bold", pad=10)
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=9.2)

    # Panel (b): Zero-label radiometric recovery vs. supervised Source-FT reference (no duplication with Fig. 4)
    labels_b, dz_vals, egu_vals = [], [], []
    for key, lbl in [
        ("source_welford_base", "Src U-Net\nSrc-Welf"),
        ("target_welford_base", "Src U-Net\nTgt-Welf (0s)"),
        ("source_welford_adabn", "Src U-Net\nSrcW+AdaBN"),
        ("source_welford_tent", "Src U-Net\nSrcW+TENT"),
    ]:
        if key in tta_b:
            labels_b.append(lbl)
            dz_vals.append(float(tta_b[key]["regional_breakdown"]["DZ"]["pooled_iou"]))
            egu_vals.append(float(tta_b[key]["regional_breakdown"]["EG_utility"]["pooled_iou"]))

    if "source_ft_all_3s_final" in sg:
        rb = sg["source_ft_all_3s_final"]["mean_regional_breakdown"]
        labels_b.append("Source-FT 6B\n(3e-4, s=42, 3s)")
        dz_vals.append(float(rb["DZ"]["mean_pooled_iou"]))
        egu_vals.append(float(rb["EG_utility"]["mean_pooled_iou"]))

    xb = np.arange(len(labels_b))
    w = 0.34
    b1 = ax2.bar(xb - w / 2, dz_vals, w, color="#fc8d59", edgecolor="black", linewidth=0.75,
                 label="Algeria (30 utility sites, 96.8% GT area)")
    b2 = ax2.bar(xb + w / 2, egu_vals, w, color="#d73027", edgecolor="black", linewidth=0.75,
                 label="Egypt Utility (4 conf=A/C, descriptive)")
    for rects in (b1, b2):
        for rect in rects:
            h = rect.get_height()
            ax2.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=9.4)
    ax2.set_ylabel("Regional Fixed-Final Pooled IoU")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_title("(b) Zero-Label Regional Recovery (seed=42) vs. Supervised Ref.", fontweight="bold", pad=10)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=8.6, framealpha=0.95)
    ms_tta_p = Path("experiments/logs/source_unet_multiseed_tta.json")
    if ms_tta_p.exists():
        mc = json.loads(ms_tta_p.read_text(encoding="utf-8")).get("conditions", {})
        s_sw = mc["source_welford_base"]["mean_pos_iou"]
        s_tw = mc["target_welford_base"]["mean_pos_iou"]
        s_ab = mc["source_welford_adabn"]["mean_pos_iou"]
        s_tn = mc["source_welford_tent"]["mean_pos_iou"]
        s_tw_ab = mc["target_welford_adabn"]["mean_pos_iou"]
        s_tw_tn = mc["target_welford_tent"]["mean_pos_iou"]
        ax2.text(
            0.985, 0.965,
            f"3-seed pooled Sahara IoU:\nSrcW {s_sw:.3f} | TgtW {s_tw:.3f}\nSrcW+AdaBN {s_ab:.3f} | SrcW+TENT {s_tn:.3f}\nTgtW+AdaBN {s_tw_ab:.3f} | TgtW+TENT {s_tw_tn:.3f}",
            transform=ax2.transAxes, ha="right", va="top", fontsize=7.4,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8f8f8", "edgecolor": "#bbbbbb", "alpha": 0.94},
        )

    plt.tight_layout()

    out_file = OUTPUT_DIR / "fig6_radiometric_shift_v2.png"
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_false_alarm_audit(adapt_runs, spec_res, unet_sweep=None):
    """Figure 5: Fixed-Final Desert False-Alarm Audit across six strata and primary adjudicated denominators."""
    bf_path = Path("experiments/logs/fp32_fixed_final_metrics.json")
    da_path = Path("experiments/logs/drive_audit_report.json")
    bf = json.loads(bf_path.read_text(encoding="utf-8"))["checkpoints"]
    da = json.loads(da_path.read_text(encoding="utf-8"))
    sg = da["single_and_group_npz_breakdowns"]

    def _mean_strata_from_bf(prefix: str, suffix: str = ":final:target_welford") -> dict:
        rows = [v for k, v in bf.items() if k == prefix or (k.startswith(prefix) and k.endswith(suffix))]
        strata = list(rows[0]["neg_fp_by_stratum"].keys())
        return {s: float(np.mean([r["neg_fp_by_stratum"][s]["fp_rate"] * 100.0 for r in rows])) for s in strata}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 5.1), gridspec_kw={"width_ratios": [1.34, 1.10]})

    # Panel (a): 6-stratum Fixed-Final FPR (%) from unified FP32 Fixed-Final checkpoints + Pixel RF
    strata_order = [
        "quartz_sand_dunes",
        "rocky_hamada",
        "salt_flats_sabkha",
        "desert_agriculture",
        "arid_settlements_roads",
        "hard_negative_adjacent",
    ]
    strata_labels = {
        "quartz_sand_dunes": "Sand Dunes\n(n=32)",
        "rocky_hamada": "Rocky Hamada\n(n=32)",
        "salt_flats_sabkha": "Salt Flats\n(n=30)",
        "desert_agriculture": "Desert Agric.\n(n=28)",
        "arid_settlements_roads": "Settlements\n(n=28)",
        "hard_negative_adjacent": "Adjacent Neg\n(n=60)",
    }

    rf_strata = {s: float(spec_res["random_forest"]["neg_fp_by_stratum"][s]["fp_rate"] * 100.0) for s in strata_order}
    rf_lo, rf_hi = min(rf_strata.values()), max(rf_strata.values())
    has_fp32_tgt_6b = any(k.startswith("unet_target_all_seed") and k.endswith(":final:target_welford") for k in bf)
    panel_a_specs = [
        ("DINOv2-LoRA (3s, Fin)", _mean_strata_from_bf("dinov2_lora_all_seed"), "#1f77b4", None),
        ("DINOv2-Probe (Fin)", _mean_strata_from_bf("dinov2_probe_all_seed"), "#6baed6", None),
        ("Source-FT 6B (3e-4, s=42, Fin)", _mean_strata_from_bf("unet_source_ft_all_seed"), "#8c564b", None),
        (
            "Target U-Net 6B (FP32, Fin)" if has_fp32_tgt_6b else "Target U-Net RGB (Fin)",
            _mean_strata_from_bf("unet_target_all_seed" if has_fp32_tgt_6b else "unet_target_rgb_all_seed"),
            "#9467bd" if has_fp32_tgt_6b else "#c5b0d5",
            None if has_fp32_tgt_6b else "//",
        ),
        ("Prithvi-RGB LoRA (Fin)", _mean_strata_from_bf("prithvi_rgb_lora_all_seed"), "#e7298a", None),
        ("Prithvi-6B LoRA (Fin)", _mean_strata_from_bf("prithvi_6b_lora_all_seed"), "#d95f02", None),
    ]

    x1 = np.arange(len(strata_order)) * 1.44
    step1 = 0.195
    w1 = 0.162
    off1 = np.linspace(-0.5 * (len(panel_a_specs) - 1) * step1, 0.5 * (len(panel_a_specs) - 1) * step1, len(panel_a_specs))
    for (lbl, smap, col, hpat), off in zip(panel_a_specs, off1):
        vals = [smap.get(s, 0.0) for s in strata_order]
        bars_a = ax1.bar(x1 + off, vals, w1, label=lbl, color=col, hatch=hpat, edgecolor="black", linewidth=0.55)
        for rect in bars_a:
            h = rect.get_height()
            if h > 0.0:
                ax1.annotate(
                    f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.4
                )

    ax1.set_xticks(x1)
    ax1.set_xticklabels([strata_labels[s] for s in strata_order], fontsize=9.6)
    ax1.set_ylabel("Zero-Panel Control Chip FPR@5 (%)")
    ax1.set_title("(a) Six Land-Cover Strata (Fixed-Final FP32 Neural Models)", pad=10, fontweight="bold")
    ax1.set_ylim(0.0, 22.0)
    ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.grid(axis="y", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.4, ncol=2, framealpha=0.95)
    ax1.text(
        0.015, 0.67,
        f"Non-neural Pixel RF omitted for linear scale:\n{rf_lo:.1f}%–{rf_hi:.1f}% FPR@5 across strata (72.9% overall)",
        transform=ax1.transAxes, fontsize=8.0, style="italic", color="#222222",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb", "alpha": 0.92},
    )

    # Panel (b): Adjudicated Control Denominators for Primary Fixed-Final 3-Seed Archives
    denom_order = ["barren_94", "anthro_56", "adj_60", "clean_209"]
    denom_labels = ["Pure Barren\n(n=94)", "Pure Anthro\n(n=56)", "Adjacent\n(n=60)", "Clean-209\n(n=209)"]

    ckpt_fp32_denoms = None
    ca_path = Path("experiments/logs/checkpointed_and_external_audits.json")
    if ca_path.exists():
        try:
            ca_ss = json.loads(ca_path.read_text(encoding="utf-8"))["checkpointed_dinov2_contrasts"]["ckpt_dinov2_stratum_summary"]
            k210, n210 = ca_ss["all_210"]["pooled_k"], ca_ss["all_210"]["pooled_n"]
            k150, n150 = ca_ss["pure_150"]["pooled_k"], ca_ss["pure_150"]["pooled_n"]
            ckpt_fp32_denoms = [
                ca_ss["barren_94"]["mean_fpr5"] * 100.0,
                ca_ss["anthro_56"]["mean_fpr5"] * 100.0,
                (k210 - k150) / max(1, (n210 - n150)) * 100.0,
                ca_ss["clean_209"]["mean_fpr5"] * 100.0,
            ]
        except KeyError:
            ckpt_fp32_denoms = None

    def _primary_denoms(sg_key: str) -> list[float]:
        if sg_key == "ckpt_fp32_dinov2_lora_all_3s_final" and ckpt_fp32_denoms is not None:
            return ckpt_fp32_denoms
        if sg_key == "fp32_cv_1e4_all":
            rows = [v for k, v in bf.items() if k.startswith("unet_source_ft_srcpaired_all_lr0.0001_seed") and k.endswith(":final:target_welford")]
            return [
                float(np.mean([r["control_denominators"]["barren_94"]["fpr5"] * 100.0 for r in rows])),
                float(np.mean([r["control_denominators"]["anthro_56"]["fpr5"] * 100.0 for r in rows])),
                float(np.mean([r["neg_fp_by_stratum"]["hard_negative_adjacent"]["fp_rate"] * 100.0 for r in rows])),
                float(np.mean([r["control_denominators"]["clean_209"]["fpr5"] * 100.0 for r in rows])),
            ]
        cd = sg[sg_key]["mean_control_denominators"]
        k210, n210 = cd["all_210"]["pooled_k"], cd["all_210"]["pooled_n"]
        k150, n150 = cd["pure_150"]["pooled_k"], cd["pure_150"]["pooled_n"]
        adj60_fpr = (k210 - k150) / max(1, (n210 - n150)) * 100.0
        return [
            cd["barren_94"]["mean_fpr5"] * 100.0,
            cd["anthro_56"]["mean_fpr5"] * 100.0,
            adj60_fpr,
            cd["clean_209"]["mean_fpr5"] * 100.0,
        ]

    panel_b_specs = [
        ("DINOv2-LoRA (Ckpt FP32 3s)", "ckpt_fp32_dinov2_lora_all_3s_final", "#1f77b4"),
        ("DINOv2-Probe (Ckpt FP32)", "primary_dinov2_probe_all_3s_final", "#6baed6"),
        ("Source-FT 6B (CV 1e-4, src-paired)", "fp32_cv_1e4_all", "#2ca02c"),
        ("Source-FT 6B (3e-4, s=42)", "source_ft_all_3s_final", "#8c564b"),
        ("DINOv2 Src\u2192Tgt (All, Fin)", "dinov2_src_init_all_3s_final", "#17becf"),
        ("Target U-Net 6B (All, archive)", "primary_unet_target_all_3s_final", "#9467bd"),
        ("Prithvi-6B LoRA (Ckpt FP32)", "primary_prithvi_6b_lora_all_3s_final", "#d95f02"),
    ]

    x2 = np.arange(len(denom_order)) * 1.38
    step2 = 0.148
    w2 = 0.124
    off2 = np.linspace(-0.5 * (len(panel_b_specs) - 1) * step2, 0.5 * (len(panel_b_specs) - 1) * step2, len(panel_b_specs))
    max_b = 0.0
    for (lbl, skey, col), off in zip(panel_b_specs, off2):
        vals = _primary_denoms(skey)
        max_b = max(max_b, max(vals))
        bars = ax2.bar(x2 + off, vals, w2, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        for rect in bars:
            h = rect.get_height()
            if h > 0.0:
                ax2.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.7)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(denom_labels, fontsize=9.4)
    ax2.set_ylabel("Fixed-Final Primary FPR@5 (%)")
    ax2.set_title("(b) Adjudicated Control Tiers (Primary 3-Seed Fixed-Final)", pad=10, fontweight="bold")
    ax2.set_ylim(0.0, max(10.0, max_b * 1.25))
    ax2.grid(axis="y", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.4, framealpha=0.95)

    plt.tight_layout()

    out_file = OUTPUT_DIR / "fig5_false_alarm_audit.png"
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_revision5_and_option_a():
    """Figure 7: In-region Sahara Fixed-Final mechanism isolations & 6-country external transfer."""
    bf_path = Path("experiments/logs/fp32_fixed_final_metrics.json")
    ext_path = Path("experiments/logs/external_test_eval.json")
    tgt_ctrl_path = Path("experiments/logs/unet_target_controls_ep50.json")
    sft_ep50_path = Path("experiments/logs/unet_source_ft_ep50.json")
    dn_src_path = Path("experiments/logs/follow_up_dinov2_src_init.json")
    adapt_path = Path("experiments/logs/adaptation_results.json")
    d80_path = Path("experiments/logs/ablation_dinov2_20_ep80_const.json")

    if not (bf_path.exists() and ext_path.exists()):
        print("Skipping Figure 7: missing fp32_fixed_final_metrics.json or external_test_eval.json.")
        return

    bf = json.loads(bf_path.read_text(encoding="utf-8"))["checkpoints"]
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    ext_ckpts = ext["checkpoints"]

    def _bf_group(prefix: str):
        vals = [v for k, v in bf.items() if k.startswith(prefix)]
        pos = float(np.mean([v["test_point_iou"] for v in vals]))
        fpr = float(np.mean([v["neg_chip_fp_rate"] * 100.0 for v in vals]))
        return pos, fpr

    def _log_group(path: Path, site_count, variant: str | None = None):
        rows = json.loads(path.read_text(encoding="utf-8"))
        sub = [
            r for r in rows
            if str(r.get("site_count")) == str(site_count)
            and (variant is None or r.get("variant") == variant)
        ]
        fe = [r["final_epoch_metrics"] for r in sub]
        pos = float(np.mean([x["test_point_iou"] for x in fe]))
        fpr = float(np.mean([x["neg_chip_fp_rate"] * 100.0 for x in fe]))
        return pos, fpr

    # Panel (a): Fixed-Final Sahara (EG+DZ) Mechanism Isolations (no dinov2_controls_ep30 leakage)
    cv_sft_path = Path("experiments/logs/source_ft_srcpaired_cv_lr.json")
    mech_rows = [
        ("Band: Target U-Net RGB (All)", *_bf_group("unet_target_rgb_all_"), "#9467bd"),
        ("Band: Target U-Net 6B (All, archive)", *_log_group(tgt_ctrl_path, "all"), "#c5b0d5"),
        ("Band: Source-FT RGB (All)", *_bf_group("unet_source_ft_rgb_all_"), "#8c564b"),
        ("Band: Source-FT 6B 3e-4 (All, s=42)", *_bf_group("unet_source_ft_all_"), "#c49c94"),
        ("BN: AdaBN+FrozenBN (5 st.)", *_bf_group("unet_source_ft_bn_init_frozen_bn_5_"), "#e377c2"),
        ("BN: Source-FT Unfrozen (5 st.)", *_log_group(sft_ep50_path, 5), "#f7b6d2"),
        ("BN: AdaBN+FrozenBN (20 st.)", *_bf_group("unet_source_ft_bn_init_frozen_bn_20_"), "#bcbd22"),
        ("Step: Source-FT lr=5e-5 (20 st., s=42)*", *_bf_group("unet_source_ft_20_lr5e-05_"), "#2ca02c"),
    ]
    if any(k.startswith("unet_source_ft_srcpaired_20_lr0.0001_") for k in bf):
        mech_rows.extend([
            ("Step: Source-FT CV 1e-4 (20 st., src-paired)", *_bf_group("unet_source_ft_srcpaired_20_lr0.0001_"), "#006d2c"),
            ("Step: Source-FT CV 1e-4 (All, src-paired)", *_bf_group("unet_source_ft_srcpaired_all_lr0.0001_"), "#31a354"),
        ])
    elif cv_sft_path.exists():
        mech_rows.extend([
            ("Step: Source-FT CV 1e-4 (20 st., src-paired)", *_log_group(cv_sft_path, 20), "#006d2c"),
            ("Step: Source-FT CV 1e-4 (All, src-paired)", *_log_group(cv_sft_path, "all"), "#31a354"),
        ])
    if any(k.startswith("unet_source_ft_srcpaired_all_lr0.0003_") for k in bf):
        mech_rows.append(
            ("Step: Source-FT 3e-4 (All, src-paired)", *_bf_group("unet_source_ft_srcpaired_all_lr0.0003_"), "#74c476")
        )
    mech_rows.extend([
        ("Step: Source-FT lr=3e-4 (20 st., s=42)", *_log_group(sft_ep50_path, 20), "#98df8a"),
        ("Step: DINOv2 Src\u2192Tgt 5e-5 (20 st.)*", *_bf_group("dinov2_lora_src_init_lr5e-05_20_"), "#1f77b4"),
        ("Step: DINOv2 Src\u2192Tgt 3e-4 (20 st.)", *_log_group(dn_src_path, 20), "#aec7e8"),
        ("Ref: DINOv2-LoRA Primary (20 st., 3s)", *_log_group(adapt_path, 20, "dinov2_lora"), "#7f7f7f"),
        ("Ref: DINOv2-LoRA 80ep (20 st., 10s)*", *_log_group(d80_path, 20, "dinov2_lora"), "#4d4d4d"),
    ])

    # Panel (b) & (c): Exploratory External 6-Country Desert Transfer (Ex-Glasshouse 14-Complex CIs + Per-Country)
    opt2_path = Path("experiments/logs/checkpointed_and_external_audits.json")
    ext14_cohorts = {}
    if opt2_path.exists():
        opt2_data = json.loads(opt2_path.read_text(encoding="utf-8"))
        ext14_cohorts = (opt2_data.get("external_ex_tzsam_57011") or {}).get("cohorts") or {}

    has_ext_srcpaired_def = any(
        k.startswith("unet_source_ft_srcpaired_all_lr0.0003_") for k in ext_ckpts
    )
    ext_specs = [
        ("DINOv2 Source (Zero-Shot, GulfW)", "dinov2_lora_source__final__target_welford", ["dinov2_lora_source_source_welford_all_seed42__final__target_welford"]),
        ("DINOv2 Src\u2192Tgt 5e-5 (20 st., GulfW)*", "dinov2_lora_src_init_lr5e-05_20__final__target_welford", [f"dinov2_lora_src_init_lr5e-05_20_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ("Source-FT RGB U-Net (All, GulfW)", "unet_source_ft_rgb_all__final__target_welford", [f"unet_source_ft_rgb_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ("DINOv2-LoRA Src\u2192Tgt (All, GulfW)", "dinov2_lora_src_init_all__final__target_welford", [f"dinov2_lora_src_init_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ("DINOv2-LoRA Scratch (All, GulfW)", "dinov2_lora_all__final__target_welford", [f"dinov2_lora_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ("Source-FT 6B 5e-5 (20 st., GulfW)*", "unet_source_ft_20_lr5e-05__final__target_welford", [f"unet_source_ft_20_lr5e-05_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ("DINOv2 ConvProbe (All, GulfW)", "dinov2_probe_all__final__target_welford", [f"dinov2_probe_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ("Source-FT 6B CV 1e-4 (src-paired, GulfW)", "unet_source_ft_srcpaired_all_lr0.0001__final__target_welford", [f"unet_source_ft_srcpaired_all_lr0.0001_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        (
            ("Source-FT 6B 3e-4 (src-paired, GulfW)", "unet_source_ft_srcpaired_all_lr0.0003__final__target_welford", [f"unet_source_ft_srcpaired_all_lr0.0003_seed{s}__final__target_welford" for s in (7, 42, 2024)])
            if has_ext_srcpaired_def
            else ("Source-FT 6B 3e-4 (s=42, GulfW)", "unet_source_ft_all__final__target_welford", [f"unet_source_ft_all_seed{s}__final__target_welford" for s in (7, 42, 2024)])
        ),
        ("Target U-Net 6B (All, GulfW)", "unet_target_all__final__target_welford", [f"unet_target_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
        ("Prithvi-6B LoRA (All, GulfW)", "prithvi_6b_lora_all__final__target_welford", [f"prithvi_6b_lora_all_seed{s}__final__target_welford" for s in (7, 42, 2024)]),
    ]
    countries = ["ISR", "TUN", "MRT", "NAM", "PER", "OMN"]
    country_labels = [
        "ISR\n(n=11)",
        "TUN\n(n=2)",
        "MRT\n(n=1)",
        "NAM\n(n=5)",
        "PER\n(n=10)",
        "OMN*\n(n=9)",
    ]

    ext_rows = []
    heat_mat = []
    for label, ckey, keys in ext_specs:
        recs = [ext_ckpts[k] for k in keys if k in ext_ckpts]
        if ckey in ext14_cohorts:
            c14 = ext14_cohorts[ckey]
            pos_m = float(c14["ex_glasshouse_pos_iou_mean"])
            ci_lo, ci_hi = float(c14["ex_glasshouse_pos_iou_ci_95"][0]), float(c14["ex_glasshouse_pos_iou_ci_95"][1])
            ap_m = float(c14["ex_glasshouse_pos_ap_mean"])
            fpr_m = float(c14["fpr5_ex_omn32_mean"] * 100.0)
        else:
            pos_m = float(np.mean([r["test_point_iou"] for r in recs]))
            ci_lo, ci_hi = pos_m, pos_m
            ap_m = float(np.mean([r["test_all_pixel_ap"] for r in recs]))
            fpr_m = float(np.mean([r["neg_chip_fp_rate"] * 100.0 for r in recs]))
        ext_rows.append((label, pos_m, ci_lo, ci_hi, ap_m, fpr_m))
        heat_mat.append([
            float(np.mean([r["test_by_region"][c]["point_iou"] for r in recs]))
            for c in countries
        ])
    heat_arr = np.asarray(heat_mat, dtype=np.float64)

    # Figure 7 (Manuscript Fig. 6): Side-by-side Panels (a) Sahara Mechanisms & (b) External 14-Complex Bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 7.1), gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.62})

    # Panel (a)
    y1 = np.arange(len(mech_rows))
    ax1.barh(y1, [r[1] for r in mech_rows], color=[r[3] for r in mech_rows], edgecolor="black", linewidth=0.75, height=0.68)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in mech_rows], fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.26)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_xlabel("Sahara Test Pos-IoU (Fixed-Final Mean; *Exploratory Post-Hoc)", fontsize=10.5)
    ax1.set_title("(a) Mechanism Isolations on Held-Out Sahara (EG+DZ)", fontweight="bold", fontsize=12.0, pad=10)
    ax1.grid(axis="x", alpha=0.35)
    for idx, (_, pos_v, fpr_v, _) in enumerate(mech_rows):
        ax1.text(pos_v + 0.015, idx, f"{pos_v:.4f} (FPR {fpr_v:.2f}%)", va="center", fontsize=8.4, fontweight="bold")
    sep_last = len(mech_rows) - 2.5
    for sep in (3.5, 6.5, sep_last):
        ax1.axhline(sep, color="#555555", linestyle=":", linewidth=1.0)

    # Panel (b): Exact 14-Complex Ex-Glasshouse Pos-IoU + 95% Joint CIs & Pos-AP
    y2 = np.arange(len(ext_rows))
    h2 = 0.36
    pos_vals = np.array([r[1] for r in ext_rows])
    err_lo = np.maximum(0.0, pos_vals - np.array([r[2] for r in ext_rows]))
    err_hi = np.maximum(0.0, np.array([r[3] for r in ext_rows]) - pos_vals)
    ax2.barh(
        y2 - h2 / 2, pos_vals, height=h2, color="#1f77b4", edgecolor="black", linewidth=0.65,
        xerr=[err_lo, err_hi], capsize=2.8, error_kw={"elinewidth": 0.95, "ecolor": "#111111"},
        label="Ex-GH Pos-IoU (14-Cplx 95% CI)"
    )
    ax2.barh(y2 + h2 / 2, [r[4] for r in ext_rows], height=h2, color="#aec7e8", edgecolor="black", linewidth=0.65, label="Ex-GH Pos-AP (Threshold-Free)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in ext_rows], fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.72)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel("Exploratory External Score (14 Open-Rack Ex-Glasshouse Complexes)", fontsize=10.5)
    ax2.set_title("(b) Locked GulfW External Check (Ex-Glasshouse, 14-Cplx CIs)", fontweight="bold", fontsize=12.0, pad=10)
    ax2.grid(axis="x", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2, fontsize=9.2, framealpha=0.95)
    for idx, (_, pos_v, ci_lo, ci_hi, ap_v, fpr_v) in enumerate(ext_rows):
        mx = max(ci_hi, ap_v)
        fpr_col = "#b2182b" if fpr_v >= 10.0 else "#222222"
        ax2.text(mx + 0.018, idx, f"IoU={pos_v:.3f} | AP={ap_v:.3f} | F32={fpr_v:.1f}%",
                 va="center", fontsize=8.2, color=fpr_col, fontweight="bold")

    out_file = OUTPUT_DIR / "fig7_mechanisms_and_external.png"
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")

    # Figure 8 (Manuscript Fig. 7): Standalone Out-of-Region Per-Country Heatmap (High Legibility)
    fig_h, ax3 = plt.subplots(figsize=(13.2, 6.0))
    im = ax3.imshow(heat_arr, cmap="YlGnBu", vmin=0.0, vmax=0.88, aspect="auto")
    ax3.set_xticks(np.arange(len(countries)))
    ax3.set_xticklabels(country_labels, fontsize=11.0, fontweight="bold")
    ax3.set_yticks(np.arange(len(ext_rows)))
    ax3.set_yticklabels([r[0] for r in ext_rows], fontsize=10.5)
    ax3.set_title("Out-of-Region Per-Country Test IoU Breakdown (*OMN dominated by enclosed solar-thermal glasshouses: 32.5% pixel mass)", fontweight="bold", fontsize=11.6, pad=12)
    for i in range(heat_arr.shape[0]):
        for j in range(heat_arr.shape[1]):
            val = heat_arr[i, j]
            txt_c = "white" if val >= 0.48 else "black"
            ax3.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_c, fontsize=10.5, fontweight="bold")
    cbar = fig_h.colorbar(im, ax=ax3, fraction=0.025, pad=0.02)
    cbar.set_label("Country-Level Pos-IoU", fontsize=11.0)
    cbar.ax.tick_params(labelsize=10.0)
    plt.tight_layout()

    out_heat = OUTPUT_DIR / "fig8_external_country_heatmap.png"
    plt.savefig(out_heat, bbox_inches="tight", pad_inches=0.18)
    plt.close()
    print(f"Saved: {out_heat}")


def _raw_fig3_chips_present() -> bool:
    manifest_p = Path("data/processed/chips/manifest.json")
    if not manifest_p.exists():
        return False
    entries = json.loads(manifest_p.read_text(encoding="utf-8"))
    req = [c for c in entries if c.get("split") == "source" or (c.get("split") == "test" and c.get("region") == "EG")]
    return bool(req) and all(Path(c["img_path"]).exists() and Path(c["mask_path"]).exists() for c in req)


def main():
    parser = argparse.ArgumentParser(description="Generate Fixed-Final benchmark Figures 1, 2, 5, 6, and 7 (plus Figure 3 when raw .npy chips exist).")
    parser.add_argument(
        "--skip-fig3",
        action="store_true",
        help="Skip regenerating Figure 3 (requires full raw .npy chips on disk).",
    )
    args = parser.parse_args()

    print("Loading benchmark results...")
    adapt_runs, unet_res, spec_res, unet_sweep = load_benchmark_data()
    print("Generating Figure 1: Fixed-Final scaling curves...")
    plot_scaling_curves(adapt_runs, unet_res, spec_res, unet_sweep=unet_sweep)
    print("Generating Figure 2: Fixed-Final cross-regional gap...")
    plot_generalization_gap(adapt_runs, unet_sweep=unet_sweep)
    if args.skip_fig3 or not _raw_fig3_chips_present():
        print("Skipping Figure 3 (raw .npy chips absent or --skip-fig3 passed).")
    else:
        print("Generating Figure 3: Spectral contrast profiles...")
        plot_spectral_contrast_inversion()
    print("Generating Figure 5: Fixed-Final desert false-alarm audit...")
    plot_false_alarm_audit(adapt_runs, spec_res, unet_sweep=unet_sweep)
    print("Generating Figure 6: Radiometric shift & Fixed-Final recovery...")
    plot_radiometric_shift_summary(unet_res, adapt_runs, unet_sweep=unet_sweep)
    print("Generating Figure 7: Sahara mechanisms & external 6-country transfer...")
    plot_revision5_and_option_a()
    print("All requested figures successfully generated in reports/figures/!")


if __name__ == "__main__":
    main()

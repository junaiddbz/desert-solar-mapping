"""
src/visualization/inspect_flagged_controls.py
=============================================
Render visual RGB + model prediction overlays for every zero-panel control chip
flagged (>= 5 px) by headline DINOv2-LoRA / U-Net checkpoints, plus a deterministic
spot-check of >5 km pure-negative desert controls to audit for post-2018 PV build-out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_dinov2(ckpt_path: Path, device):
    import torch
    import yaml
    from src.models.dinov2 import build_dinov2_model

    cfg_path = PROJECT_ROOT / "configs/dinov2_lora.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for base_name in cfg.pop("defaults", []):
        base_cfg = yaml.safe_load((cfg_path.parent / f"{base_name}.yaml").read_text(encoding="utf-8")) or {}
        for k, v in base_cfg.items():
            if k == "defaults":
                continue
            if k not in cfg:
                cfg[k] = v
            elif isinstance(v, dict) and isinstance(cfg[k], dict):
                cfg[k] = {**v, **cfg[k]}
    model = build_dinov2_model(cfg).to(device)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def _load_unet(ckpt_path: Path, device):
    import torch
    from src.models.unet import SolarUNet

    model = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=6, classes=1).to(device)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _predict_controls(model, chips: list, norm_stats: dict, bands: list, device) -> dict:
    import torch
    from src.data.chips import ChipDataset

    ds = ChipDataset(chips, norm_stats=norm_stats, band_names=bands, augment=False)
    out = {}
    with torch.no_grad():
        for idx, c in enumerate(chips):
            x, _ = ds[idx]
            prob = torch.sigmoid(model(x.unsqueeze(0).to(device))).squeeze().cpu().numpy()
            pred = (prob > 0.5).astype(np.uint8)
            out[c["chip_id"]] = {"pred": pred, "prob": prob, "pred_pixels": int(pred.sum()), "max_prob": float(prob.max())}
    return out


def _rgb_stretch(raw: np.ndarray) -> np.ndarray:
    """Stretch 6-band Sentinel-2 chip [B4,B3,B2] via 2nd-98th percentiles for display."""
    rgb = raw[[2, 1, 0]].transpose(1, 2, 0)
    p2, p98 = np.percentile(rgb, (2, 98))
    return np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)


def _render_grid(chips: list, preds_by_model: dict, out_path: Path, title: str) -> None:
    if not chips:
        return
    cols = ["Sentinel-2 (RGB)"] + list(preds_by_model.keys())
    fig, axes = plt.subplots(len(chips), len(cols), figsize=(3.2 * len(cols), 3.1 * len(chips)))
    axes = np.atleast_2d(axes)
    for c_i, name in enumerate(cols):
        axes[0, c_i].set_title(name, fontsize=10, fontweight="bold")

    cmaps = ["spring", "plasma", "viridis", "cool"]
    for r_i, chip in enumerate(chips):
        cid = chip["chip_id"]
        raw = np.load(chip["img_path"]).astype(np.float32)
        rgb_disp = _rgb_stretch(raw)

        axes[r_i, 0].imshow(rgb_disp)
        axes[r_i, 0].set_ylabel(f"{cid}\n({chip.get('region','')}: {chip.get('stratum','')})", fontsize=8.5, fontweight="semibold")
        axes[r_i, 0].set_xticks([])
        axes[r_i, 0].set_yticks([])

        for m_i, (mname, pmap) in enumerate(preds_by_model.items(), start=1):
            ax = axes[r_i, m_i]
            ax.imshow(rgb_disp)
            rec = pmap[cid]
            pred = rec["pred"]
            if rec["pred_pixels"] > 0:
                ax.imshow(np.ma.masked_where(pred == 0, pred), cmap=cmaps[(m_i - 1) % len(cmaps)], alpha=0.7)
                ax.set_xlabel(f"{rec['pred_pixels']} px (pmax={rec['max_prob']:.2f})", fontsize=8, color="crimson")
            else:
                ax.text(128, 128, "0 px", color="white", fontsize=9, ha="center", va="center", weight="bold",
                        bbox=dict(boxstyle="round", facecolor="black", alpha=0.55))
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle(title, y=1.01, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved control inspection grid to {out_path}")


def _load_20site_npz_frequencies(site_preds_dir: Path, min_fp_pixels: int = 5) -> dict:
    """Aggregate per-control seed flag counts across archived 10-seed 20-site .npz files."""
    specs = [
        ("D20", "dinov2_lora_20_seed*.npz"),
        ("SFT20", "unet_source_ft_resnet50_20_seed*.npz"),
        ("T20", "unet_target_resnet50_20_seed*.npz"),
    ]
    out = {}
    for short, pat in specs:
        files = sorted(site_preds_dir.glob(pat))
        counts = {}
        max_px = {}
        for fp in files:
            with np.load(fp, allow_pickle=False) as d:
                for cid, px in zip(d["neg_chip_ids"], d["neg_pred_pixels"]):
                    k = str(cid)
                    ipx = int(px)
                    if ipx >= min_fp_pixels:
                        counts[k] = counts.get(k, 0) + 1
                    max_px[k] = max(max_px.get(k, 0), ipx)
        out[short] = {"n_seeds": len(files), "counts": counts, "max_px": max_px}
    return out


def _render_rgb_contact_sheet(
    chips: list,
    freq_stats: dict,
    out_path: Path,
    title: str,
    ncols: int = 8,
) -> None:
    """Render an offline multi-panel RGB contact sheet with multi-seed FP badges."""
    if not chips:
        return
    nrows = int(np.ceil(len(chips) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.75 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    stratum_short = {
        "quartz_sand_dunes": "dunes",
        "rocky_hamada": "hamada",
        "salt_flats_sabkha": "sabkha",
        "desert_agriculture": "agric",
        "arid_settlements_roads": "settle",
        "hard_negative_adjacent": "hardneg",
    }
    for idx, ax in enumerate(axes_flat):
        if idx >= len(chips):
            ax.axis("off")
            continue
        c = chips[idx]
        cid = c["chip_id"]
        raw = np.load(PROJECT_ROOT / c["img_path"]).astype(np.float32)
        ax.imshow(_rgb_stretch(raw))
        d_c = freq_stats.get("D20", {}).get("counts", {}).get(cid, 0)
        s_c = freq_stats.get("SFT20", {}).get("counts", {}).get(cid, 0)
        t_c = freq_stats.get("T20", {}).get("counts", {}).get(cid, 0)
        st = stratum_short.get(c.get("stratum", ""), c.get("stratum", ""))
        short_id = cid.replace("_chip0000", "").replace("neg_", "")
        short_id = short_id.replace("quartz_sand_dunes", "dune").replace("rocky_hamada", "ham").replace("salt_flats_sabkha", "sab").replace("desert_agriculture", "agr").replace("arid_settlements_roads", "set")
        color = "crimson" if (d_c >= 4 or s_c >= 4) else "black"
        ax.set_title(f"{short_id} [{c.get('region','')}:{st}]\nD:{d_c} S:{s_c} T:{t_c}", fontsize=7.5, color=color, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(title, y=1.005, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved offline RGB contact sheet ({len(chips)} chips) to {out_path}")


def run_offline_contact_sheet_audit(
    site_preds_dir: str = "experiments/logs/control_site_preds",
    min_fp_pixels: int = 5,
    top_recurring_k: int = 18,
) -> dict:
    """Render full pure-negative sheets and top recurring 20-site flagged controls without PyTorch."""
    manifest = json.loads((PROJECT_ROOT / "data/processed/chips/manifest.json").read_text(encoding="utf-8"))
    neg_chips = sorted([c for c in manifest if c.get("split") == "test" and not c.get("is_positive", True)], key=lambda c: c["chip_id"])
    freq_stats = _load_20site_npz_frequencies(PROJECT_ROOT / site_preds_dir, min_fp_pixels=min_fp_pixels)

    barren_strata = {"quartz_sand_dunes", "rocky_hamada", "salt_flats_sabkha"}
    anthro_strata = {"desert_agriculture", "arid_settlements_roads"}
    barren_chips = sorted([c for c in neg_chips if c.get("stratum") in barren_strata], key=lambda c: (c["stratum"], c["chip_id"]))
    anthro_chips = sorted([c for c in neg_chips if c.get("stratum") in anthro_strata], key=lambda c: (c["stratum"], c["chip_id"]))

    n_dunes = sum(1 for c in barren_chips if c.get("stratum") == "quartz_sand_dunes")
    n_hamada = sum(1 for c in barren_chips if c.get("stratum") == "rocky_hamada")
    n_sabkha = sum(1 for c in barren_chips if c.get("stratum") == "salt_flats_sabkha")
    n_agric = sum(1 for c in anthro_chips if c.get("stratum") == "desert_agriculture")
    n_settle = sum(1 for c in anthro_chips if c.get("stratum") == "arid_settlements_roads")

    _render_rgb_contact_sheet(
        barren_chips,
        freq_stats,
        PROJECT_ROOT / "reports/figures/pure_neg_all_barren_58.png",
        f"All >5 km Pure Barren Desert Controls (n={len(barren_chips)}: {n_dunes} Dunes, {n_hamada} Hamada, {n_sabkha} Sabkha | D/S/T = 20-site seeds flagged /10)",
        ncols=10,
    )
    _render_rgb_contact_sheet(
        anthro_chips,
        freq_stats,
        PROJECT_ROOT / "reports/figures/pure_neg_all_anthro_32.png",
        f"All >5 km Pure Anthropogenic Controls (n={len(anthro_chips)}: {n_agric} Agric., {n_settle} Settlements/Roads | D/S/T = 20-site seeds flagged /10)",
        ncols=8,
    )

    # Top recurring 20-site flagged controls across DINOv2-LoRA & Source-FT U-Net
    d_cnt = freq_stats.get("D20", {}).get("counts", {})
    s_cnt = freq_stats.get("SFT20", {}).get("counts", {})
    t_cnt = freq_stats.get("T20", {}).get("counts", {})
    ranked_20 = sorted(
        [c for c in neg_chips if (d_cnt.get(c["chip_id"], 0) + s_cnt.get(c["chip_id"], 0)) > 0],
        key=lambda c: (-(d_cnt.get(c["chip_id"], 0) + s_cnt.get(c["chip_id"], 0)), -max(d_cnt.get(c["chip_id"], 0), s_cnt.get(c["chip_id"], 0)), -t_cnt.get(c["chip_id"], 0), c["chip_id"]),
    )[:top_recurring_k]
    _render_rgb_contact_sheet(
        ranked_20,
        freq_stats,
        PROJECT_ROOT / "reports/figures/recurring_20site_flagged_audit.png",
        f"Top {len(ranked_20)} Recurring 20-Site Controls Flagged Across 10 Seeds (DINOv2-LoRA & Source-FT U-Net; >= {min_fp_pixels} px)",
        ncols=6,
    )
    return {
        "n_pure_barren": len(barren_chips),
        "n_pure_anthro": len(anthro_chips),
        "n_recurring_plotted": len(ranked_20),
        "recurring_ids": [c["chip_id"] for c in ranked_20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect flagged zero-panel desert controls")
    parser.add_argument("--offline-audit", action="store_true",
                        help="Render all >5 km pure-negative contact sheets and recurring 20-site flagged controls offline from .npz/.npy")
    parser.add_argument("--site-preds-dir", type=str, default="experiments/logs/control_site_preds")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--min-fp-pixels", type=int, default=5)
    parser.add_argument("--pure-neg-sample", type=int, default=6)
    parser.add_argument("--max-plot-rows", type=int, default=16)
    parser.add_argument("--output-json", type=str, default="experiments/logs/flagged_control_details.json")
    args = parser.parse_args()

    if args.offline_audit:
        res = run_offline_contact_sheet_audit(
            site_preds_dir=args.site_preds_dir,
            min_fp_pixels=args.min_fp_pixels,
        )
        print("Offline contact-sheet audit complete:", json.dumps(res))
        return

    import torch
    from src.data.normalization import load_stats

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    manifest = json.loads((PROJECT_ROOT / "data/processed/chips/manifest.json").read_text(encoding="utf-8"))
    neg_chips = sorted([c for c in manifest if c.get("split") == "test" and not c.get("is_positive", True)], key=lambda c: c["chip_id"])
    norm_stats = load_stats("data/splits/norm_stats.json")

    candidates = [
        ("DINOv2-LoRA (All, s42)", Path("experiments/checkpoints/dinov2_lora_all_seed42/best_model.pt"), "dinov2", ["B4", "B3", "B2"]),
        ("DINOv2-LoRA (20, s42)", Path("experiments/checkpoints/dinov2_lora_20_seed42/best_model.pt"), "dinov2", ["B4", "B3", "B2"]),
        ("Target U-Net (All, s42)", Path("experiments/checkpoints/unet_target_all_seed42/best_model.pt"), "unet", ["B2", "B3", "B4", "B8A", "B11", "B12"]),
        ("Target U-Net (20, s42)", Path("experiments/checkpoints/unet_target_20_seed42/best_model.pt"), "unet", ["B2", "B3", "B4", "B8A", "B11", "B12"]),
        ("Source-FT U-Net (20, s42)", Path("experiments/checkpoints/unet_source_ft_20_seed42/best_model.pt"), "unet", ["B2", "B3", "B4", "B8A", "B11", "B12"]),
    ]

    preds_by_model = {}
    flagged_ids = set()
    for label, ckpt_p, kind, bands in candidates:
        if not ckpt_p.exists():
            continue
        model = _load_dinov2(ckpt_p, device) if kind == "dinov2" else _load_unet(ckpt_p, device)
        pmap = _predict_controls(model, neg_chips, norm_stats, bands, device)
        preds_by_model[label] = pmap
        for cid, rec in pmap.items():
            if rec["pred_pixels"] >= args.min_fp_pixels:
                flagged_ids.add(cid)

    if not preds_by_model:
        raise FileNotFoundError("No compatible checkpoints found under experiments/checkpoints/ for control inspection.")

    chip_lookup = {c["chip_id"]: c for c in neg_chips}
    flagged_chips = [chip_lookup[cid] for cid in sorted(flagged_ids)]

    # Prioritize headline all-site DINOv2-LoRA / Target U-Net detections, then highest pixel counts for legible contact sheet
    def _plot_priority(c):
        cid = c["chip_id"]
        in_d_all = int(preds_by_model.get("DINOv2-LoRA (All, s42)", {}).get(cid, {}).get("pred_pixels", 0) >= args.min_fp_pixels)
        in_u_all = int(preds_by_model.get("Target U-Net (All, s42)", {}).get(cid, {}).get("pred_pixels", 0) >= args.min_fp_pixels)
        max_px = max((preds_by_model[m][cid]["pred_pixels"] for m in preds_by_model), default=0)
        return (-in_d_all, -in_u_all, -max_px, cid)

    plot_chips = sorted(flagged_chips, key=_plot_priority)[: max(1, int(args.max_plot_rows))]

    # Pick deterministic stratified sample of >5km pure negatives (1 per non-adjacent stratum + extra sand dune)
    pure_strata = {}
    for c in neg_chips:
        st = c.get("stratum", "")
        if st and st != "hard_negative_adjacent":
            pure_strata.setdefault(st, []).append(c)
    pure_spot = []
    for st in sorted(pure_strata.keys()):
        pure_spot.append(pure_strata[st][0])
    pure_spot = pure_spot[: args.pure_neg_sample]

    _render_grid(
        plot_chips,
        preds_by_model,
        PROJECT_ROOT / "reports/figures/flagged_controls_audit.png",
        f"Top Flagged Desert Controls (showing {len(plot_chips)}/{len(flagged_chips)} >= {args.min_fp_pixels} px)",
    )
    _render_grid(
        pure_spot,
        preds_by_model,
        PROJECT_ROOT / "reports/figures/pure_neg_spotcheck.png",
        f"Pure Negative Spot-Check (>5 km From 2018 PV Labels, n={len(pure_spot)})",
    )

    summary = {
        "n_total_controls": len(neg_chips),
        "min_fp_pixels": int(args.min_fp_pixels),
        "models": list(preds_by_model.keys()),
        "flagged_chips": [
            {
                "chip_id": c["chip_id"],
                "site_id": c["site_id"],
                "region": c.get("region"),
                "stratum": c.get("stratum"),
                "predictions": {
                    m: {"pred_pixels": preds_by_model[m][c["chip_id"]]["pred_pixels"], "max_prob": preds_by_model[m][c["chip_id"]]["max_prob"]}
                    for m in preds_by_model
                },
            }
            for c in flagged_chips
        ],
        "pure_neg_spotcheck": [c["chip_id"] for c in pure_spot],
    }
    out_p = PROJECT_ROOT / args.output_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved flagged control audit JSON ({len(flagged_chips)} flagged chips) to {out_p}")


if __name__ == "__main__":
    main()

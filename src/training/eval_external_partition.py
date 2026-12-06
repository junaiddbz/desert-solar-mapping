"""
src/training/eval_external_partition.py
=======================================
Workstream 2 Option A: single non-adaptive evaluation of all trained checkpoints
against the locked geographically disjoint external desert partition.

Enforces SHA-256 verification of ``data/external_test/external_lock.json`` prior
to loading any model weight, evaluates every checkpoint strictly with frozen
source/target training normalization and fixed probability threshold 0.50 (zero
retraining, zero threshold tuning on external data), and writes structured site
archives plus summary JSON under ``experiments/logs/external_test_eval.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.normalization import CANONICAL_S2_BANDS, resolve_norm_stats
from src.training.eval_saved_checkpoints import (
    discover_checkpoint_entries,
    extract_in_channels_from_state_dict,
    infer_bands_from_config_or_channels,
)
from src.training.evaluate import (
    CHIP_AREA_KM2,
    PX_AREA_HA,
    compute_metrics,
    evaluate_test_suite,
    save_site_predictions_npz,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_external_lock(
    manifest_path: Path,
    lock_path: Path,
    repo_root: Path,
) -> Tuple[List[dict], dict]:
    """Verify SHA-256 integrity of external_test manifest, GeoJSON, and every chip .npy."""
    if not lock_path.is_file():
        raise FileNotFoundError(
            f"External partition lock not found: {lock_path}. "
            "Run src/data/prepare_external_test.py --lock-only (or export) before evaluation."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"External partition manifest not found: {manifest_path}")

    lock_payload = json.loads(lock_path.read_text(encoding="utf-8"))
    actual_manifest_hash = _sha256_file(manifest_path)
    expected_manifest_hash = lock_payload.get("manifest_sha256")
    if actual_manifest_hash != expected_manifest_hash:
        raise RuntimeError(
            f"External manifest SHA-256 mismatch: expected {expected_manifest_hash}, got {actual_manifest_hash}"
        )

    geojson_rel = lock_payload.get("sites_geojson_path")
    if geojson_rel and lock_payload.get("sites_geojson_sha256"):
        gp = repo_root / geojson_rel if not Path(geojson_rel).is_absolute() else Path(geojson_rel)
        if not gp.is_file():
            raise FileNotFoundError(f"Locked sites GeoJSON missing: {gp}")
        g_hash = _sha256_file(gp)
        if g_hash != lock_payload["sites_geojson_sha256"]:
            raise RuntimeError(
                f"External GeoJSON SHA-256 mismatch: expected {lock_payload['sites_geojson_sha256']}, got {g_hash}"
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(manifest) != int(lock_payload.get("total_chips", len(manifest))):
        raise RuntimeError(
            f"External chip count mismatch: lock={lock_payload.get('total_chips')} vs manifest={len(manifest)}"
        )

    chip_hashes = lock_payload.get("chip_hashes", {})
    for entry in manifest:
        cid = entry["chip_id"]
        rec_h = chip_hashes.get(cid)
        if not rec_h:
            raise RuntimeError(f"External lock missing entry for chip '{cid}'")
        for key, h_key in (("img_path", "img_sha256"), ("mask_path", "mask_sha256")):
            fp = repo_root / entry[key]
            if not fp.is_file():
                raise FileNotFoundError(f"Missing locked chip file for '{cid}': {fp}")
            actual = _sha256_file(fp)
            if actual != rec_h.get(h_key):
                raise RuntimeError(f"SHA-256 mismatch on {fp}: expected {rec_h.get(h_key)}, got {actual}")

    return manifest, lock_payload


def _load_fallback_config(repo_root: Path, arch: str, dir_name: str, in_channels: int) -> dict:
    """Load merged YAML config matching the checkpoint architecture variant."""
    from src.training.train import load_and_merge_config

    if arch == "dinov2":
        if "full_ft" in dir_name:
            cfg_name = "dinov2_full_ft.yaml"
        elif "probe" in dir_name:
            cfg_name = "dinov2_probe.yaml"
        else:
            cfg_name = "dinov2_lora.yaml"
    elif arch == "prithvi":
        if in_channels == 3 or "_rgb" in dir_name:
            cfg_name = "prithvi_rgb_lora.yaml"
        elif in_channels == 4 or "noswir" in dir_name:
            cfg_name = "prithvi_noswir_lora.yaml"
        elif "probe" in dir_name:
            cfg_name = "prithvi_probe.yaml"
        else:
            cfg_name = "prithvi_lora.yaml"
    else:
        cfg_name = "unet_target_rgb.yaml" if in_channels == 3 else "unet_target.yaml"

    cfg_path = repo_root / "configs" / cfg_name
    if cfg_path.is_file():
        return load_and_merge_config(str(cfg_path))
    return {}


def _infer_arch(cfg: Optional[dict], dir_name: str, state_dict: dict) -> str:
    """Infer model architecture ('dinov2', 'prithvi', or 'unet') reliably from config, name, or weights."""
    if isinstance(cfg, dict) and cfg.get("model", {}).get("name"):
        m_name = str(cfg["model"]["name"]).lower()
        if "dinov2" in m_name:
            return "dinov2"
        if "prithvi" in m_name:
            return "prithvi"
        if "unet" in m_name:
            return "unet"
    dlow = dir_name.lower()
    if "dinov2" in dlow:
        return "dinov2"
    if "prithvi" in dlow:
        return "prithvi"
    for k in state_dict.keys():
        if "patch_proj" in k or "pos_embed" in k:
            return "prithvi"
        if "backbone.embeddings" in k or "backbone.encoder.layer" in k:
            return "dinov2"
    return "unet"


def _build_model_from_entry(entry: dict, payload: object, repo_root: Path, device):
    """Instantiate model from checkpoint payload without altering weights or BN buffers."""
    sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    cfg = payload.get("config") if isinstance(payload, dict) else None
    arch = _infer_arch(cfg, entry["dir_name"], sd)
    in_ch = extract_in_channels_from_state_dict(sd)
    if in_ch is None and isinstance(cfg, dict):
        m_cfg = cfg.get("model", {})
        in_mode = str(m_cfg.get("input_bands", "")).lower()
        if in_mode == "rgb" or arch == "dinov2":
            in_ch = 3
        elif in_mode == "no_swir":
            in_ch = 4
        else:
            in_ch = int(m_cfg.get("in_channels", 6))
    if in_ch is None:
        in_ch = 3 if arch == "dinov2" or "_rgb" in entry["dir_name"].lower() else (4 if "noswir" in entry["dir_name"].lower() else 6)

    bands = infer_bands_from_config_or_channels(cfg, in_ch, entry["dir_name"])

    if not isinstance(cfg, dict) or not cfg.get("model"):
        cfg = _load_fallback_config(repo_root, arch, entry["dir_name"], in_ch)

    if arch == "unet":
        from src.models.unet import SolarUNet

        enc = cfg.get("model", {}).get("encoder", "resnet50")
        model = SolarUNet(encoder_name=enc, encoder_weights=None, in_channels=in_ch, classes=1)
    elif arch == "dinov2":
        from src.models.dinov2 import build_dinov2_model

        model = build_dinov2_model(cfg)
    elif arch == "prithvi":
        from src.models.prithvi import build_prithvi_model

        model = build_prithvi_model(cfg)
    else:
        raise ValueError(f"Unsupported architecture '{arch}' in {entry['ckpt_path']}")

    model.load_state_dict(sd, strict=True)
    model = model.to(device)
    model.eval()
    return model, bands, arch, cfg


def summarize_external_by_country_and_strata(chip_records: List[dict]) -> dict:
    """Compute per-country positive IoU, negative FPR@5/50/500, and FP area on external test chips."""
    by_country: Dict[str, List[dict]] = {}
    for rec in chip_records:
        reg = str(rec.get("region", "unknown"))
        by_country.setdefault(reg, []).append(rec)

    countries_out: Dict[str, dict] = {}
    for reg, recs in sorted(by_country.items()):
        pos = [r for r in recs if r.get("is_positive", True)]
        neg = [r for r in recs if not r.get("is_positive", True)]
        pos_iou = None
        if pos:
            yt = np.concatenate([r["y_true"].astype(bool).ravel() for r in pos])
            yp = np.concatenate([r["y_pred"].astype(bool).ravel() for r in pos])
            pos_iou = float(compute_metrics(yt, yp)["iou"])
        all_yt = np.concatenate([r["y_true"].astype(bool).ravel() for r in recs])
        all_yp = np.concatenate([r["y_pred"].astype(bool).ravel() for r in recs])
        all_iou = float(compute_metrics(all_yt, all_yp)["iou"])

        fp_px = [int(r["y_pred"].astype(bool).sum()) for r in neg]
        n_neg = len(neg)
        area_km2 = n_neg * CHIP_AREA_KM2
        total_fp_ha = float(sum(fp_px) * PX_AREA_HA)
        countries_out[reg] = {
            "n_total": len(recs),
            "n_pos": len(pos),
            "n_neg": n_neg,
            "pos_iou": pos_iou,
            "all_iou": all_iou,
            "neg_fpr5": float(sum(1 for x in fp_px if x >= 5) / n_neg) if n_neg > 0 else None,
            "neg_fpr50": float(sum(1 for x in fp_px if x >= 50) / n_neg) if n_neg > 0 else None,
            "neg_fpr500": float(sum(1 for x in fp_px if x >= 500) / n_neg) if n_neg > 0 else None,
            "neg_fp_area_ha": total_fp_ha if n_neg > 0 else None,
            "neg_fp_area_ha_per_100km2": float(total_fp_ha / (area_km2 / 100.0)) if area_km2 > 0 else None,
        }

    neg_all = [r for r in chip_records if not r.get("is_positive", True)]
    strata_out: Dict[str, dict] = {}
    for st in sorted({str(r.get("stratum", "negative")) for r in neg_all}):
        sub = [r for r in neg_all if str(r.get("stratum", "negative")) == st]
        fp_px = [int(r["y_pred"].astype(bool).sum()) for r in sub]
        n_s = len(sub)
        area_km2 = n_s * CHIP_AREA_KM2
        tot_ha = float(sum(fp_px) * PX_AREA_HA)
        strata_out[st] = {
            "n": n_s,
            "fpr5": float(sum(1 for x in fp_px if x >= 5) / n_s) if n_s > 0 else 0.0,
            "fpr50": float(sum(1 for x in fp_px if x >= 50) / n_s) if n_s > 0 else 0.0,
            "fpr500": float(sum(1 for x in fp_px if x >= 500) / n_s) if n_s > 0 else 0.0,
            "fp_area_ha": tot_ha,
            "fp_area_ha_per_100km2": float(tot_ha / (area_km2 / 100.0)) if area_km2 > 0 else 0.0,
        }
    return {"by_country": countries_out, "by_negative_stratum": strata_out}


def render_external_rgb_sheet(
    manifest: List[dict],
    repo_root: Path,
    output_png: Path,
) -> Optional[str]:
    """Render blinded non-prediction 2022 RGB contact sheet across external test chips."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    ordered = sorted(
        manifest,
        key=lambda c: (0 if c.get("is_positive", True) else 1, str(c.get("region", "")), str(c.get("chip_id", ""))),
    )
    items = []
    for c in ordered:
        ip = repo_root / c["img_path"]
        mp = repo_root / c["mask_path"]
        if not ip.is_file():
            continue
        arr = np.load(ip).astype(np.float32)  # (6, H, W) [B2, B3, B4, ...]
        raw_rgb = np.stack([arr[2], arr[1], arr[0]], axis=-1)
        p_lo = np.percentile(raw_rgb, 2.0, axis=(0, 1), keepdims=True)
        p_hi = np.percentile(raw_rgb, 98.0, axis=(0, 1), keepdims=True)
        denom = np.where((p_hi - p_lo) > 1e-6, p_hi - p_lo, 1.0)
        rgb = np.clip((raw_rgb - p_lo) / denom, 0.0, 1.0)
        msk = np.load(mp).squeeze() > 0.5 if mp.is_file() else None
        items.append((c, rgb, msk))

    if not items:
        return None

    ncols = 8
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.3), dpi=180)
    axes_flat = np.asarray(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")

    for i, (c, rgb, msk) in enumerate(items):
        ax = axes_flat[i]
        ax.imshow(rgb)
        if msk is not None and msk.any():
            ax.contour(msk.astype(float), levels=[0.5], colors=["#00ff88"], linewidths=0.8)
        tag = "POS" if c.get("is_positive", True) else c.get("stratum", "NEG")[:7]
        ax.set_title(f"{c['chip_id']}\n{c.get('region', '?')} | {tag}", fontsize=5.8)

    fig.suptitle(
        f"Workstream 2 Option A: External Disjoint Desert Partition ({len(items)} chips, 2022 S2 p2-p98 RGB)",
        fontsize=11,
        fontweight="bold",
        y=0.998,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)
    return str(output_png)


def _select_checkpoint_entries(entries: List[dict], ckpt_policy: str) -> List[dict]:
    """Select Fixed-Final + zero-shot source checkpoints (or all discovered .pt files)."""
    if ckpt_policy == "all":
        return entries

    by_dir: Dict[str, List[dict]] = {}
    for e in entries:
        by_dir.setdefault(e["dir_name"], []).append(e)

    selected: List[dict] = []
    for dname, grp in sorted(by_dir.items()):
        is_zero_shot_source = (
            dname in ("unet_source", "unet_source_rgb")
            or ("_source_" in dname and "src_init" not in dname and "ft" not in dname)
        )
        kinds = {g["ckpt_kind"]: g for g in grp}
        if is_zero_shot_source:
            for k in ("best", "final"):
                if k in kinds:
                    selected.append(kinds[k])
        elif "final" in kinds:
            selected.append(kinds["final"])
        elif "best" in kinds:
            selected.append(kinds["best"])
    return selected


def run_external_partition_evaluation(
    repo_root: str | Path = ".",
    manifest_path: str | Path = "data/external_test/manifest.json",
    lock_path: str | Path = "data/external_test/external_lock.json",
    checkpoints_root: str | Path = "experiments/checkpoints",
    preds_dir: str | Path = "experiments/logs/external_test_preds",
    output_json: str | Path = "experiments/logs/external_test_eval.json",
    output_sheet: str | Path = "reports/figures/external_test_rgb_sheet.png",
    device_str: str = "cuda",
    batch_size: int = 16,
    n_boot: int = 1000,
    ckpt_policy: str = "final_or_source_best",
    save_probs: bool = True,
    verify_lock: bool = True,
) -> dict:
    """Run single locked non-adaptive evaluation over every final trained checkpoint."""
    import torch

    root = Path(repo_root).resolve()
    man_p = root / manifest_path if not Path(manifest_path).is_absolute() else Path(manifest_path)
    lck_p = root / lock_path if not Path(lock_path).is_absolute() else Path(lock_path)
    pdir = root / preds_dir if not Path(preds_dir).is_absolute() else Path(preds_dir)
    out_p = root / output_json if not Path(output_json).is_absolute() else Path(output_json)
    sheet_p = root / output_sheet if not Path(output_sheet).is_absolute() else Path(output_sheet)

    if verify_lock:
        ext_manifest, lock_payload = verify_external_lock(man_p, lck_p, root)
    else:
        ext_manifest = json.loads(man_p.read_text(encoding="utf-8"))
        lock_payload = json.loads(lck_p.read_text(encoding="utf-8")) if lck_p.is_file() else {}

    if not ext_manifest:
        raise ValueError(f"External test manifest is empty: {man_p}")

    band_to_idx = {b: i for i, b in enumerate(CANONICAL_S2_BANDS)}
    stats_cache: Dict[str, dict] = {}
    for nm in ("target_welford", "source_welford", "pretrain_hls"):
        try:
            st, _ = resolve_norm_stats(nm, base_dir=root)
            stats_cache[nm] = st
        except Exception:
            pass
    if "target_welford" not in stats_cache:
        raise FileNotFoundError("Frozen target_welford normalization stats required at data/splits/norm_stats.json")

    raw_imgs = [np.load(root / c["img_path"]).astype(np.float32) for c in ext_manifest]
    masks = [np.load(root / c["mask_path"]).squeeze() > 0.5 for c in ext_manifest]

    entries = discover_checkpoint_entries(root / checkpoints_root)
    chosen = _select_checkpoint_entries(entries, ckpt_policy=ckpt_policy)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    sheet_out = render_external_rgb_sheet(ext_manifest, root, sheet_p)
    results: Dict[str, dict] = {}
    pdir.mkdir(parents=True, exist_ok=True)

    for entry in chosen:
        pt_p = Path(entry["ckpt_path"])
        try:
            payload = torch.load(pt_p, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(pt_p, map_location="cpu")

        model, bands, arch, _ = _build_model_from_entry(entry, payload, root, device)
        is_zero_shot_source = (
            entry["dir_name"] in ("unet_source", "unet_source_rgb")
            or ("_source_" in entry["dir_name"] and "src_init" not in entry["dir_name"] and "ft" not in entry["dir_name"])
        )
        default_nm = (
            (payload.get("norm_mode") if isinstance(payload, dict) else None)
            or ("source_welford" if is_zero_shot_source else "target_welford")
        )
        norm_modes = ["source_welford", "target_welford"] if is_zero_shot_source else [default_nm]

        local_src_stats = None
        local_src_p = pt_p.parent / "norm_stats_source.json"
        if local_src_p.is_file():
            try:
                cand_st = json.loads(local_src_p.read_text(encoding="utf-8"))
                if all(b in cand_st for b in bands):
                    local_src_stats = cand_st
            except Exception:
                local_src_stats = None

        idxs = [band_to_idx[b] for b in bands]
        for nm in norm_modes:
            st = local_src_stats if (nm == "source_welford" and local_src_stats is not None) else (stats_cache.get(nm) or stats_cache["target_welford"])
            means = np.array([st[b]["mean"] for b in bands], dtype=np.float32)[:, None, None]
            stds = np.array([max(1e-6, st[b]["std"]) for b in bands], dtype=np.float32)[:, None, None]

            x_all = np.stack([(arr[idxs] - means) / stds for arr in raw_imgs], axis=0)
            probs_list = []
            with torch.no_grad():
                for start in range(0, len(x_all), max(1, int(batch_size))):
                    xb = torch.from_numpy(x_all[start : start + batch_size]).to(device)
                    logits = model(xb).float()
                    if logits.ndim == 4 and logits.shape[1] == 1:
                        logits = logits[:, 0]
                    pr = torch.sigmoid(logits).cpu().numpy()
                    probs_list.append(pr)
            probs_arr = np.concatenate(probs_list, axis=0)

            chip_records: List[dict] = []
            for idx_c, c in enumerate(ext_manifest):
                prob_2d = probs_arr[idx_c]
                chip_records.append({
                    "chip_id": c["chip_id"],
                    "site_id": c["site_id"],
                    "region": c.get("region", "unknown"),
                    "stratum": c.get("stratum", "positive_site" if c.get("is_positive", True) else "negative"),
                    "is_positive": bool(c.get("is_positive", True)),
                    "y_true": masks[idx_c],
                    "y_pred": (prob_2d > 0.5),
                    "y_prob": prob_2d,
                })

            ev = evaluate_test_suite(chip_records, n_boot=n_boot, ci=95.0, seed=42)
            ext_break = summarize_external_by_country_and_strata(chip_records)
            key = f"{entry['dir_name']}__{entry['ckpt_kind']}__{nm}"
            npz_path = pdir / f"{key}.npz"
            save_site_predictions_npz(chip_records, str(npz_path), save_probs=save_probs)

            results[key] = {
                "checkpoint_path": str(pt_p.relative_to(root)) if pt_p.is_relative_to(root) else str(pt_p),
                "npz_path": str(npz_path.relative_to(root)),
                "dir_name": entry["dir_name"],
                "ckpt_kind": entry["ckpt_kind"],
                "arch": arch,
                "bands": list(bands),
                "norm_mode": nm,
                **ev,
                **ext_break,
            }
            all_ap_s = f"{ev['test_all_pixel_ap']:.4f}" if ev.get("test_all_pixel_ap") is not None else "n/a"
            fp_ha_s = f"{ev['neg_fp_area_ha']:.2f}" if ev.get("neg_fp_area_ha") is not None else "n/a"
            print(
                f"[ExtTest {key:<52s}] PosIoU={ev['test_point_iou']:.4f} | "
                f"AllIoU={ev['test_all_pooled_iou']:.4f} | AllAP={all_ap_s} | "
                f"FPR5={(ev['neg_chip_fp_rate'] or 0.0)*100:.2f}% | FPha={fp_ha_s}"
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute 3-seed mean summaries across standard groups
    seed_groups: Dict[str, List[str]] = {}
    for k, v in results.items():
        dname = v["dir_name"]
        base_group = None
        if dname == "unet_source":
            base_group = f"unet_source__{v['ckpt_kind']}__{v['norm_mode']}"
        else:
            for s_tok in ("_seed42", "_seed7", "_seed2024"):
                if s_tok in dname:
                    base_group = f"{dname.replace(s_tok, '')}__{v['ckpt_kind']}__{v['norm_mode']}"
                    break
        if base_group:
            seed_groups.setdefault(base_group, []).append(k)

    group_means: Dict[str, dict] = {}
    for grp_name, keys in sorted(seed_groups.items()):
        if len(keys) < 2:
            continue
        pos_ious = [results[k]["test_point_iou"] for k in keys]
        all_ious = [results[k]["test_all_pooled_iou"] for k in keys]
        aps = [results[k]["test_all_pixel_ap"] for k in keys if results[k].get("test_all_pixel_ap") is not None]
        fprs = [results[k]["neg_chip_fp_rate"] for k in keys if results[k].get("neg_chip_fp_rate") is not None]
        fphas = [results[k]["neg_fp_area_ha"] for k in keys if results[k].get("neg_fp_area_ha") is not None]
        group_means[grp_name] = {
            "n_seeds": len(keys),
            "members": sorted(keys),
            "mean_pos_iou": float(np.mean(pos_ious)),
            "std_pos_iou": float(np.std(pos_ious, ddof=1)) if len(pos_ious) > 1 else 0.0,
            "mean_all_iou": float(np.mean(all_ious)),
            "mean_all_ap": float(np.mean(aps)) if aps else None,
            "mean_neg_fpr5": float(np.mean(fprs)) if fprs else None,
            "mean_neg_fp_area_ha": float(np.mean(fphas)) if fphas else None,
        }

    # Build paired site/chip comparisons between canonical all-site final models
    paired_contrasts: Dict[str, dict] = {}
    contrast_pairs = [
        ("dinov2_all_vs_unet_target_all", "dinov2_lora_all__final__target_welford", "unet_target_all__final__target_welford"),
        ("dinov2_all_vs_sft_all", "dinov2_lora_all__final__target_welford", "unet_source_ft_all__final__target_welford"),
        ("dinov2_src_init_all_vs_sft_all", "dinov2_lora_src_init_all__final__target_welford", "unet_source_ft_all__final__target_welford"),
        ("sft_rgb_all_vs_sft_6b_all", "unet_source_ft_rgb_all__final__target_welford", "unet_source_ft_all__final__target_welford"),
        ("target_rgb_all_vs_target_6b_all", "unet_target_rgb_all__final__target_welford", "unet_target_all__final__target_welford"),
    ]
    for cname, ga, gb in contrast_pairs:
        if ga in group_means and gb in group_means:
            ma_l = [results[m] for m in group_means[ga]["members"]]
            mb_l = [results[m] for m in group_means[gb]["members"]]
            paired_contrasts[cname] = {
                "group_a": ga,
                "group_b": gb,
                "delta_mean_pos_iou": float(group_means[ga]["mean_pos_iou"] - group_means[gb]["mean_pos_iou"]),
                "delta_mean_all_iou": float(group_means[ga]["mean_all_iou"] - group_means[gb]["mean_all_iou"]),
                "delta_mean_neg_fpr5": (
                    float(group_means[ga]["mean_neg_fpr5"] - group_means[gb]["mean_neg_fpr5"])
                    if (group_means[ga]["mean_neg_fpr5"] is not None and group_means[gb]["mean_neg_fpr5"] is not None)
                    else None
                ),
                "n_a": len(ma_l),
                "n_b": len(mb_l),
            }

    out_payload = {
        "protocol": "workstream2_option_a_locked_external_desert",
        "verify_lock": bool(verify_lock),
        "external_lock_manifest_sha256": lock_payload.get("manifest_sha256"),
        "external_partition_summary": {
            "total_chips": len(ext_manifest),
            "positive_chips": sum(1 for c in ext_manifest if c.get("is_positive", True)),
            "negative_chips": sum(1 for c in ext_manifest if not c.get("is_positive", True)),
            "countries": sorted({str(c.get("region", "unknown")) for c in ext_manifest}),
        },
        "contact_sheet": sheet_out,
        "checkpoints": results,
        "multi_seed_group_means": group_means,
        "paired_contrasts": paired_contrasts,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp")
    tmp_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    print(f"Saved Option A external evaluation report -> {out_p} ({len(results)} checkpoint evaluations)")
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Workstream 2 Option A locked external desert partition evaluator")
    parser.add_argument("--repo-root", type=str, default=".", help="Repository root directory")
    parser.add_argument("--manifest", type=str, default="data/external_test/manifest.json", help="External manifest path")
    parser.add_argument("--lock", type=str, default="data/external_test/external_lock.json", help="External SHA-256 lock path")
    parser.add_argument("--checkpoints-root", type=str, default="experiments/checkpoints", help="Checkpoint directory")
    parser.add_argument("--preds-dir", type=str, default="experiments/logs/external_test_preds", help="Output .npz dir")
    parser.add_argument("--output", type=str, default="experiments/logs/external_test_eval.json", help="Output JSON report path")
    parser.add_argument("--output-sheet", type=str, default="reports/figures/external_test_rgb_sheet.png", help="RGB contact sheet PNG")
    parser.add_argument("--device", type=str, default="cuda", help="Computation device")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for site BCa CI")
    parser.add_argument(
        "--ckpt-policy",
        type=str,
        default="final_or_source_best",
        choices=["final_or_source_best", "all"],
        help="Evaluate final_model.pt (+ best_model.pt on zero-shot source) or all checkpoints",
    )
    parser.add_argument("--save-probs", action="store_true", help="Save float16 probabilities into external .npz archives")
    parser.add_argument("--skip-lock-check", action="store_true", help="Skip SHA-256 lock check (for dry-run tests only)")
    args = parser.parse_args()

    run_external_partition_evaluation(
        repo_root=args.repo_root,
        manifest_path=args.manifest,
        lock_path=args.lock,
        checkpoints_root=args.checkpoints_root,
        preds_dir=args.preds_dir,
        output_json=args.output,
        output_sheet=args.output_sheet,
        device_str=args.device,
        batch_size=args.batch_size,
        n_boot=args.n_boot,
        ckpt_policy=args.ckpt_policy,
        save_probs=args.save_probs,
        verify_lock=not args.skip_lock_check,
    )


if __name__ == "__main__":
    main()

"""Zero-retraining evaluation & metric backfill for saved checkpoints.

Loads existing ``best_model.pt`` / ``final_model.pt`` checkpoints under
``experiments/checkpoints/`` and computes complete protocol metrics (including
``test_all_pooled_iou``, ``test_all_pixel_ap``, multi-floor FPR at 5/50/500 px,
false-positive predicted area in hectares / ha per 100 km^2, regional
``DZ / EG_utility / EG_small`` splits, and ``clean_209 / clean_208 / barren_94``
control denominators) without modifying any existing primary prediction archive.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.data.normalization import CANONICAL_S2_BANDS, resolve_norm_stats
from src.training.evaluate import CHIP_AREA_KM2, PX_AREA_HA, evaluate_test_suite, save_site_predictions_npz

EG_UTILITY_SITES = {"test_10916", "test_10931", "test_10951", "test_62848"}
EG_SMALL_SITES = {"test_55515", "test_55519", "test_55520", "test_55539", "test_55576"}


def discover_checkpoint_entries(checkpoints_root: str | Path = "experiments/checkpoints") -> List[dict]:
    """Discover ``best_model.pt`` and ``final_model.pt`` files under checkpoint subdirectories."""
    root = Path(checkpoints_root)
    if not root.is_dir():
        return []
    entries: List[dict] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        for kind, fname in (("best", "best_model.pt"), ("final", "final_model.pt")):
            pt_path = sub / fname
            if pt_path.is_file():
                entries.append({
                    "dir_name": sub.name,
                    "ckpt_kind": kind,
                    "ckpt_path": str(pt_path),
                })
    return entries


def infer_bands_from_config_or_channels(config: Optional[dict], in_channels: int, dir_name: str = "") -> Tuple[str, ...]:
    """Resolve ordered Sentinel-2 band names from checkpoint metadata or conv1 channel count."""
    if config:
        m_cfg = config.get("model", {})
        m_name = str(m_cfg.get("name", "")).lower()
        in_mode = str(m_cfg.get("input_bands", "rgb" if "dinov2" in m_name else "")).lower()
        if "dinov2" in m_name or in_mode == "rgb":
            return ("B4", "B3", "B2")
        if in_mode == "no_swir":
            return ("B2", "B3", "B4", "B8A")
        cfg_ch = m_cfg.get("in_channels")
        if cfg_ch == 3:
            return ("B4", "B3", "B2")
    if in_channels == 3 or "_rgb" in dir_name.lower():
        return ("B4", "B3", "B2")
    if in_channels == 4 or "noswir" in dir_name.lower():
        return ("B2", "B3", "B4", "B8A")
    return tuple(CANONICAL_S2_BANDS)


def extract_in_channels_from_state_dict(state_dict: dict) -> Optional[int]:
    """Infer input channel count directly from U-Net encoder conv1 weights if present."""
    for key in ("model.encoder.conv1.weight", "encoder.conv1.weight"):
        tensor = state_dict.get(key)
        if tensor is not None and hasattr(tensor, "shape") and len(tensor.shape) >= 2:
            return int(tensor.shape[1])
    return None


def summarize_records_clean_and_regional(
    chip_records: List[dict],
    adjudication_lock: str | Path = "data/splits/control_adjudication_v2.json",
    manifest_path: str | Path = "data/processed/chips/manifest.json",
) -> Dict[str, object]:
    """Compute regional DZ/EG_utility/EG_small and clean control summaries directly from chip records."""
    pos_recs = [r for r in chip_records if bool(r.get("is_positive", True))]
    neg_recs = [r for r in chip_records if not bool(r.get("is_positive", True))]

    def _subset_pos(target_sites: Optional[set] = None, exclude_sites: Optional[set] = None) -> dict:
        sel = [
            r for r in pos_recs
            if (target_sites is None or r["site_id"] in target_sites)
            and (exclude_sites is None or r["site_id"] not in exclude_sites)
        ]
        if not sel:
            return {"n_sites": 0, "pooled_iou": None, "site_mean_iou": None}
        by_s: Dict[str, List[dict]] = {}
        for r in sel:
            by_s.setdefault(str(r["site_id"]), []).append(r)
        tot_i = tot_u = 0
        s_vals: List[float] = []
        for s_recs in by_s.values():
            si = sum(int(np.logical_and(r["y_true"] > 0.5, r["y_pred"] > 0.5).sum()) for r in s_recs)
            su = sum(int(np.logical_or(r["y_true"] > 0.5, r["y_pred"] > 0.5).sum()) for r in s_recs)
            tot_i += si
            tot_u += su
            s_vals.append(float(si / su) if su > 0 else 0.0)
        return {
            "n_sites": len(by_s),
            "pooled_iou": float(tot_i / tot_u) if tot_u > 0 else 0.0,
            "site_mean_iou": float(np.mean(s_vals)),
        }

    regional = {
        "DZ": _subset_pos(exclude_sites=EG_UTILITY_SITES | EG_SMALL_SITES),
        "EG_utility": _subset_pos(target_sites=EG_UTILITY_SITES),
        "EG_small": _subset_pos(target_sites=EG_SMALL_SITES),
    }

    lock_p = Path(adjudication_lock)
    man_p = Path(manifest_path)
    ctrl_denoms: Dict[str, object] = {}
    if lock_p.is_file() and man_p.is_file() and neg_recs:
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
        manifest = json.loads(man_p.read_text(encoding="utf-8"))
        excl_209 = set(lock["denominators"]["primary_clean_209"]["excluded"])
        excl_208 = set(lock["denominators"]["strict_clean_208"]["excluded"])
        barren_strata = set(lock["denominators"]["confirmed_barren_94"]["strata"])
        barren_ids = {
            c["chip_id"] for c in manifest
            if c.get("split") == "test" and not c.get("is_positive") and c.get("stratum") in barren_strata
        }
        anthro_strata = set(lock["denominators"]["confirmed_pure_anthro_56"]["strata"])
        anthro_ids = {
            c["chip_id"] for c in manifest
            if c.get("split") == "test" and not c.get("is_positive") and c.get("stratum") in anthro_strata
        }
        for name, sub in (
            ("all_210", neg_recs),
            ("clean_209", [r for r in neg_recs if r["chip_id"] not in excl_209]),
            ("clean_208", [r for r in neg_recs if r["chip_id"] not in excl_208]),
            ("pure_150", [r for r in neg_recs if r["chip_id"] in (barren_ids | anthro_ids)]),
            ("barren_94", [r for r in neg_recs if r["chip_id"] in barren_ids]),
            ("anthro_56", [r for r in neg_recs if r["chip_id"] in anthro_ids]),
        ):
            n_sub = len(sub)
            px_arr = np.array([int((r["y_pred"] > 0.5).sum()) for r in sub], dtype=np.int64)
            tot_px = int(px_arr.sum())
            k5 = int(np.sum(px_arr >= 5))
            k50 = int(np.sum(px_arr >= 50))
            k500 = int(np.sum(px_arr >= 500))
            area_ha = float(tot_px * PX_AREA_HA)
            ctrl_denoms[name] = {
                "n": int(n_sub),
                "fp_count": k5,
                "fpr5": float(k5 / n_sub) if n_sub else None,
                "fpr50": float(k50 / n_sub) if n_sub else None,
                "fpr500": float(k500 / n_sub) if n_sub else None,
                "fp_total_pixels": tot_px,
                "fp_area_ha": area_ha,
                "fp_area_ha_per_100km2": float(area_ha / (n_sub * CHIP_AREA_KM2) * 100.0) if n_sub else None,
            }

    return {"regional_breakdown": regional, "control_denominators": ctrl_denoms}


def run_backfill_on_drive(
    repo_root: str | Path = ".",
    checkpoints_dir: str | Path = "experiments/checkpoints",
    manifest_path: str | Path = "data/processed/chips/manifest.json",
    adjudication_lock: str | Path = "data/splits/control_adjudication_v2.json",
    output_path: str | Path = "experiments/logs/fp32_fixed_final_metrics.json",
    save_preds_dir: Optional[str | Path] = None,
    save_probs: bool = False,
    device_str: str = "cuda",
    batch_size: int = 16,
    n_boot: int = 200,
    seed: int = 42,
    include_best: bool = False,
) -> Dict[str, object]:
    """Run zero-retraining inference over discovered saved checkpoints to backfill full metrics."""
    import torch
    from src.models.unet import SolarUNet
    from src.training.adapt import get_model

    root = Path(repo_root)
    ckpt_root = root / checkpoints_dir if not Path(checkpoints_dir).is_absolute() else Path(checkpoints_dir)
    man_p = root / manifest_path if not Path(manifest_path).is_absolute() else Path(manifest_path)
    lock_p = root / adjudication_lock if not Path(adjudication_lock).is_absolute() else Path(adjudication_lock)
    out_p = root / output_path if not Path(output_path).is_absolute() else Path(output_path)

    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    test_entries = sorted(
        [c for c in manifest if c.get("split") == "test"],
        key=lambda c: c["chip_id"],
    )
    if not test_entries:
        raise RuntimeError(f"Zero test chips found in {man_p}")

    # Load raw (6, 256, 256) float32 test arrays once into RAM (~200 MB for 256 chips)
    raw_imgs: List[np.ndarray] = []
    raw_masks: List[np.ndarray] = []
    for c in test_entries:
        img_p = root / str(c["img_path"]).replace("\\", "/")
        msk_p = root / str(c["mask_path"]).replace("\\", "/")
        if not img_p.is_file():
            raise FileNotFoundError(f"Missing test chip array: {img_p}")
        raw_imgs.append(np.load(img_p).astype(np.float32))
        raw_masks.append((np.load(msk_p).squeeze() > 0.5).astype(bool))

    band_to_idx = {b: i for i, b in enumerate(CANONICAL_S2_BANDS)}
    stats_cache: Dict[str, dict] = {}
    for nm in ("target_welford", "source_welford", "pretrain_hls"):
        try:
            st, _ = resolve_norm_stats(nm, base_dir=root)
            stats_cache[nm] = st
        except Exception:
            pass

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    discovered = discover_checkpoint_entries(ckpt_root)
    if not include_best:
        discovered = [
            e for e in discovered
            if e["ckpt_kind"] == "final"
            or (e["dir_name"].startswith("unet_source") and "ft" not in e["dir_name"])
            or "dinov2_lora_source" in e["dir_name"]
        ]

    results: Dict[str, dict] = {}
    for entry in discovered:
        pt_p = Path(entry["ckpt_path"])
        try:
            payload = torch.load(pt_p, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(pt_p, map_location="cpu")
        sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        cfg = payload.get("config") if isinstance(payload, dict) else None
        in_ch = extract_in_channels_from_state_dict(sd) or (int(cfg["model"].get("in_channels", 6)) if cfg and "model" in cfg else 6)
        bands = infer_bands_from_config_or_channels(cfg, in_ch, entry["dir_name"])

        if cfg is not None and "model" in cfg:
            model = get_model(cfg, device)
        else:
            model = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=len(bands), classes=1).to(device)
        model.load_state_dict(sd, strict=True)
        model.eval()

        # Evaluate zero-shot source models under both source_welford and target_welford
        is_zero_shot_source = (
            entry["dir_name"] in ("unet_source", "unet_source_rgb")
            or ("_source_" in entry["dir_name"] and "src_init" not in entry["dir_name"] and "ft" not in entry["dir_name"])
        )
        default_nm = (payload.get("norm_mode") if isinstance(payload, dict) else None) or ("source_welford" if is_zero_shot_source else "target_welford")
        norm_modes = ["source_welford", "target_welford"] if is_zero_shot_source else [default_nm]

        idxs = [band_to_idx[b] for b in bands]
        local_src_stats = None
        local_src_path = pt_p.parent / "norm_stats_source.json"
        if local_src_path.is_file():
            try:
                cand_st = json.loads(local_src_path.read_text(encoding="utf-8"))
                if all(b in cand_st for b in bands):
                    local_src_stats = cand_st
            except Exception:
                local_src_stats = None

        for nm in norm_modes:
            if nm == "source_welford" and local_src_stats is not None:
                st = local_src_stats
            else:
                st = stats_cache.get(nm) or stats_cache["target_welford"]
            means = np.array([st[b]["mean"] for b in bands], dtype=np.float32)[:, None, None]
            stds = np.array([max(1e-6, st[b]["std"]) for b in bands], dtype=np.float32)[:, None, None]

            chip_records: List[dict] = []
            with torch.no_grad():
                for start in range(0, len(test_entries), batch_size):
                    end = min(start + batch_size, len(test_entries))
                    batch_x = np.stack([(raw_imgs[i][idxs] - means) / stds for i in range(start, end)], axis=0)
                    xt = torch.from_numpy(batch_x).to(device)
                    probs = torch.sigmoid(model(xt).float()).cpu().numpy()
                    preds = (probs > 0.5).astype(bool)
                    for offset, idx in enumerate(range(start, end)):
                        c = test_entries[idx]
                        chip_records.append({
                            "chip_id": c["chip_id"],
                            "site_id": c["site_id"],
                            "region": c.get("region", "unknown"),
                            "stratum": c.get("stratum", "positive_site" if c.get("is_positive", True) else "negative"),
                            "is_positive": bool(c.get("is_positive", True)),
                            "y_true": raw_masks[idx],
                            "y_pred": preds[offset].squeeze(),
                            "y_prob": probs[offset].squeeze(),
                        })

            ev = evaluate_test_suite(chip_records, n_boot=n_boot, ci=95.0, seed=seed)
            extra = summarize_records_clean_and_regional(chip_records, lock_p, man_p)
            key = f"{entry['dir_name']}:{entry['ckpt_kind']}:{nm}"
            results[key] = {
                "dir_name": entry["dir_name"],
                "ckpt_kind": entry["ckpt_kind"],
                "ckpt_path": str(pt_p),
                "epoch": int(payload.get("epoch", 0)) if isinstance(payload, dict) else None,
                "norm_mode": nm,
                "bands": list(bands),
                **ev,
                **extra,
            }
            all_ap_s = f"{ev['test_all_pixel_ap']:.4f}" if ev.get("test_all_pixel_ap") is not None else "n/a"
            fp_ha_s = f"{ev['neg_fp_area_ha']:.2f}" if ev.get("neg_fp_area_ha") is not None else "n/a"
            print(
                f"[Backfill {key:<52s}] PosIoU={ev['test_point_iou']:.4f} | "
                f"AllIoU={ev['test_all_pooled_iou']:.4f} | AllAP={all_ap_s} | "
                f"FPR5={(ev['neg_chip_fp_rate'] or 0.0)*100:.2f}% | FPha={fp_ha_s}"
            )
            if save_preds_dir is not None and (nm == default_nm or is_zero_shot_source):
                pdir = root / save_preds_dir if not Path(save_preds_dir).is_absolute() else Path(save_preds_dir)
                sub_p = pdir / ("final_epoch" if entry["ckpt_kind"] == "final" else "best_val")
                fname = f"{entry['dir_name']}.npz" if nm == default_nm else f"{entry['dir_name']}_{nm}.npz"
                save_site_predictions_npz(
                    chip_records,
                    str(sub_p / fname),
                    save_probs=save_probs,
                )

    out_payload = {
        "n_evaluated": len(results),
        "checkpoints": results,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp")
    tmp_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    print(f"Saved checkpoint backfill metrics -> {out_p} ({len(results)} evaluations)")
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill full fixed-final metrics from saved .pt checkpoints.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--checkpoints-dir", default="experiments/checkpoints")
    parser.add_argument("--manifest", default="data/processed/chips/manifest.json")
    parser.add_argument("--adjudication-lock", default="data/splits/control_adjudication_v2.json")
    parser.add_argument("--output", default="experiments/logs/fp32_fixed_final_metrics.json")
    parser.add_argument("--save-preds-dir", default=None, help="Optional separate preds dir (never overwrites control_site_preds)")
    parser.add_argument("--save-probs", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--include-best", action="store_true", help="Evaluate best_model.pt in addition to final_model.pt")
    args = parser.parse_args()

    run_backfill_on_drive(
        repo_root=args.repo_root,
        checkpoints_dir=args.checkpoints_dir,
        manifest_path=args.manifest,
        adjudication_lock=args.adjudication_lock,
        output_path=args.output,
        save_preds_dir=args.save_preds_dir,
        save_probs=args.save_probs,
        device_str=args.device,
        batch_size=args.batch_size,
        n_boot=args.n_boot,
        include_best=args.include_best,
    )


if __name__ == "__main__":
    main()

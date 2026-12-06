"""Merged Tier 3+4 Multi-Seed Temperate Source & Source-Paired Warm-Start Runner.

Executes the lean ~35-45 min A100 reviewer-response suite cleanly and resumably:
  - `source`:
    Train 2 additional temperate `Source U-Net 6B` checkpoints (`seed=7`, `seed=2024`)
    under `experiments/checkpoints/unet_source_seed{s}/` (preserving existing `seed=42`
    at `experiments/checkpoints/unet_source/` and `data/splits/norm_stats_source.json`),
    and log all 3 seeds to `experiments/logs/unet_source_multiseed_results.json`.
  - `tta`:
    Run zero-step normalization + AdaBN + TENT across all 3 temperate source seeds
    `{42, 7, 2024}` on Sahara `EG/DZ` test, saving `.npz` probability archives under
    `experiments/logs/tta_preds_multiseed/seed{s}/` and computing joint
    `33 spatial clusters x 3 source seeds` hierarchical bootstrap CIs, 162-cluster
    FPR CIs, and Holm-adjusted paired contrasts in
    `experiments/logs/source_unet_multiseed_tta.json`.
  - `source-ft`:
    Read the preliminary zero-leakage Gulf CV-selected LR from `experiments/logs/gulf_loco_lr_cv.json`
    (or `--selected-lr`), and train 1-to-1 source-paired `Source-FT 6B` runs
    (`src_s42 -> ft_s42`, `src_s7 -> ft_s7`, `src_s2024 -> ft_s2024`):
      - `{5, 20, all}` sites at CV-selected low LR -> `experiments/logs/source_ft_srcpaired_cv_lr.json`
      - `all` (113) sites at default `3e-4` LR -> `experiments/logs/source_ft_srcpaired_default_lr.json`
  - `target-unet`:
    Train `Target U-Net 6B (All, 50 ep, seeds {42, 7, 2024})` saving `final_model.pt`
    and `.npz` probs (`experiments/checkpoints/unet_target_all_seed{s}/final_model.pt`,
    `experiments/logs/target_unet_6b_all_checkpointed.json`) to populate external Table XII
    and Fixed-Final Fig. 5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.colab_drive_audits import (
    _collect_neg_flags_across_seeds,
    build_hierarchical_site_and_cluster_arrays_from_npz_pairs,
    cluster_seed_fpr_bootstrap,
    compute_test_spatial_cluster_map,
    hierarchical_site_seed_bootstrap,
)
from src.training.cpu_statistical_audits import holm_adjust_pure
from src.training.gulf_loco_lr_cv import format_lr_key
from src.utils.logging_utils import sha256_file

SOURCE_SEEDS_ALL: Tuple[int, ...] = (42, 7, 2024)
EXTRA_SOURCE_SEEDS: Tuple[int, ...] = (7, 2024)


def resolve_source_checkpoint_for_seed(seed: int, repo_root: Path = Path(".")) -> Path:
    """Return canonical best_model.pt path for temperate Source U-Net 6B at a given seed."""
    s = int(seed)
    if s == 42:
        return repo_root / "experiments/checkpoints/unet_source/best_model.pt"
    return repo_root / f"experiments/checkpoints/unet_source_seed{s}/best_model.pt"


def resolve_selected_lr_from_gulf_cv(
    cv_json_path: str | Path = "experiments/logs/gulf_loco_lr_cv.json",
    override_lr: Optional[float] = None,
) -> Tuple[float, str, str]:
    """Return (lr_float, lr_key, source_note) from explicit override or Gulf CV report."""
    if override_lr is not None:
        val = float(override_lr)
        return val, format_lr_key(val), "cli_override"
    p = Path(cv_json_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Gulf CV log not found at {p}. Run src/training/gulf_loco_lr_cv.py first or pass --selected-lr."
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    sel = data.get("selection") or {}
    if sel.get("selected_lr") is None:
        raise RuntimeError(f"Gulf CV log {p} has no completed selection (incomplete folds?).")
    val = float(sel["selected_lr"])
    return val, format_lr_key(val), f"gulf_cv:{p.name}"


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, path)


def run_stage_extra_source_seeds(
    seeds: Sequence[int] = EXTRA_SOURCE_SEEDS,
    epochs: int = 80,
    device_str: str = "cuda",
    resume: bool = True,
    output_path: str = "experiments/logs/unet_source_multiseed_results.json",
    preds_dir: str = "experiments/logs/rev_tier34_preds/source_multiseed",
) -> dict:
    """Train extra temperate Source U-Net 6B seeds without overwriting seed=42 or global source stats."""
    from src.training.train import load_and_merge_config, train_and_evaluate_single_unet

    cfg = load_and_merge_config("configs/unet_source.yaml", epochs_override=epochs)
    out_p = Path(output_path)
    manifest_p = Path("data/processed/chips/manifest.json")
    manifest_hash = hashlib.sha256(manifest_p.read_bytes()).hexdigest() if manifest_p.is_file() else None

    records_by_seed: Dict[int, dict] = {}
    if resume and out_p.is_file():
        try:
            prev = json.loads(out_p.read_text(encoding="utf-8"))
            for r in prev.get("runs", []):
                records_by_seed[int(r["seed"])] = r
        except Exception:
            pass

    # Import existing seed=42 baseline log if present
    legacy_s42_log = Path("experiments/logs/unet_source_results.json")
    if 42 not in records_by_seed and legacy_s42_log.is_file():
        s42_data = json.loads(legacy_s42_log.read_text(encoding="utf-8"))
        s42_data["seed"] = 42
        records_by_seed[42] = s42_data

    for s in seeds:
        s_int = int(s)
        ckpt_subdir = "unet_source" if s_int == 42 else f"unet_source_seed{s_int}"
        best_pt = Path(f"experiments/checkpoints/{ckpt_subdir}/best_model.pt")
        fin_pt = Path(f"experiments/checkpoints/{ckpt_subdir}/final_model.pt")
        norm_json = Path(f"experiments/checkpoints/{ckpt_subdir}/norm_stats_source.json")
        if resume and s_int in records_by_seed and best_pt.is_file() and fin_pt.is_file() and norm_json.is_file():
            if manifest_hash is None or records_by_seed[s_int].get("dataset_manifest_hash") == manifest_hash:
                print(f"[Resume Skip] Temperate Source U-Net 6B seed={s_int} already trained at {best_pt}", flush=True)
                continue

        print(f"\n=== Training Temperate Source U-Net 6B | seed={s_int} | epochs={epochs} ===", flush=True)
        res = train_and_evaluate_single_unet(
            cfg=cfg,
            seed=s_int,
            device_str=device_str,
            site_count="all",
            is_sweep=False,
            init_checkpoint=None,
            preds_dir=preds_dir,
            lr_scheduler="cosine",
            save_probs=True,
            persist_source_stats=False,  # CRITICAL: never overwrite data/splits/norm_stats_source.json
            ckpt_subdir_override=ckpt_subdir,
            model_slug_override=f"unet_source_resnet50_seed{s_int}",
        )
        records_by_seed[s_int] = res
        runs_sorted = [records_by_seed[k] for k in sorted(records_by_seed.keys())]
        _atomic_write_json(out_p, _summarize_source_multiseed(runs_sorted))
        print(
            f"[Source U-Net seed={s_int}] src_val_iou={res.get('best_val_iou', 0.0):.4f} "
            f"| test_srcW_iou={res.get('test_point_iou', 0.0):.4f} | ckpt={res.get('checkpoint_path')}",
            flush=True,
        )

    runs_sorted = [records_by_seed[k] for k in sorted(records_by_seed.keys())]
    payload = _summarize_source_multiseed(runs_sorted)
    _atomic_write_json(out_p, payload)
    print(f"Saved multi-seed temperate Source U-Net summary -> {out_p}", flush=True)
    return payload


def _summarize_source_multiseed(runs: List[dict]) -> dict:
    src_vals = [float(r["best_val_iou"]) for r in runs if r.get("best_val_iou") is not None]
    test_ious = [float(r["test_point_iou"]) for r in runs if r.get("test_point_iou") is not None]
    return {
        "protocol": "multiseed_temperate_source_unet_6b",
        "n_seeds": len(runs),
        "seeds": [int(r["seed"]) for r in runs],
        "mean_source_val_iou": float(np.mean(src_vals)) if src_vals else None,
        "std_source_val_iou": float(np.std(src_vals, ddof=1)) if len(src_vals) > 1 else 0.0,
        "mean_test_source_welford_iou": float(np.mean(test_ious)) if test_ious else None,
        "std_test_source_welford_iou": float(np.std(test_ious, ddof=1)) if len(test_ious) > 1 else 0.0,
        "runs": runs,
    }


def aggregate_multiseed_tta_from_npz(
    seeds: Sequence[int],
    tta_preds_root: Path,
    manifest_path: Path,
    per_seed_reports: Dict[str, dict],
    n_boot: int = 2000,
    boot_seed: int = 42,
) -> dict:
    """Aggregate 3-seed zero-step / AdaBN / TENT predictions with 33-cluster x N-seed CIs & Holm tests."""
    cond_names = [
        "source_welford_base",
        "source_welford_adabn",
        "source_welford_tent",
        "target_welford_base",
        "target_welford_adabn",
        "target_welford_tent",
        "per_chip_zscore_base",
        "per_chip_zscore_adabn",
        "per_chip_zscore_tent",
    ]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Build spatial cluster mapping for Sahara positive (33 clusters) and negative (162 clusters) controls
    cluster_info = compute_test_spatial_cluster_map(
        geo_path=PROJECT_ROOT / "data/splits/test_curated_2022.geojson",
        manifest_path=manifest_path,
    )
    pos_cluster_map = cluster_info["cluster_by_site"]
    neg_cluster_map = cluster_info["neg_cluster_by_chip"]

    conditions_summary: Dict[str, dict] = {}
    npz_by_cond: Dict[str, List[Path]] = {}
    for cond in cond_names:
        paths = [tta_preds_root / f"seed{int(s)}" / f"{cond}.npz" for s in seeds]
        if not all(p.is_file() for p in paths):
            continue
        npz_by_cond[cond] = paths

        # Single-cohort 33-cluster x N-seed hierarchical IoU bootstrap
        arrs = build_hierarchical_site_and_cluster_arrays_from_npz_pairs(
            paths, paths, pos_cluster_map
        )
        boot = hierarchical_site_seed_bootstrap(
            arrs["ia"],
            arrs["ua"],
            n_boot=n_boot,
            seed=boot_seed,
            site_inter_a=arrs["sia"],
            site_union_a=arrs["sua"],
            site_cluster_idx=arrs["site_cluster_idx"],
        )

        # 162-cluster x N-seed FPR@5 bootstrap across the 210 desert controls
        neg_ids, neg_flags = _collect_neg_flags_across_seeds(paths)
        neg_cids = [neg_cluster_map.get(cid, cid) for cid in neg_ids]
        fpr_boot = (
            cluster_seed_fpr_bootstrap(neg_flags, neg_cids, n_boot=n_boot, seed=boot_seed)
            if neg_ids
            else {}
        )

        # Pull per-seed scalar summaries from run_tta_ablation reports
        per_seed_vals = [
            per_seed_reports[str(int(s))]["conditions"][cond]
            for s in seeds
            if str(int(s)) in per_seed_reports and cond in per_seed_reports[str(int(s))].get("conditions", {})
        ]
        pos_ious = [float(v["test_point_iou"]) for v in per_seed_vals]
        all_ious = [float(v["test_all_pooled_iou"]) for v in per_seed_vals if v.get("test_all_pooled_iou") is not None]
        pos_aps = [float(v["test_pixel_ap"]) for v in per_seed_vals if v.get("test_pixel_ap") is not None]
        all_aps = [float(v["test_all_pixel_ap"]) for v in per_seed_vals if v.get("test_all_pixel_ap") is not None]
        fprs = [float(v["neg_chip_fp_rate"]) for v in per_seed_vals if v.get("neg_chip_fp_rate") is not None]
        fphas = [float(v["neg_fp_area_ha"]) for v in per_seed_vals if v.get("neg_fp_area_ha") is not None]

        conditions_summary[cond] = {
            "n_seeds": len(paths),
            "seeds": [int(s) for s in seeds],
            "mean_pos_iou": float(np.mean(pos_ious)) if pos_ious else boot["point_pooled_iou"],
            "std_pos_iou": float(np.std(pos_ious, ddof=1)) if len(pos_ious) > 1 else 0.0,
            "per_seed_pos_iou": {
                str(int(s)): float(per_seed_reports[str(int(s))]["conditions"][cond]["test_point_iou"])
                for s in seeds
                if str(int(s)) in per_seed_reports and cond in per_seed_reports[str(int(s))].get("conditions", {})
            },
            "mean_all_iou": float(np.mean(all_ious)) if all_ious else None,
            "mean_pos_ap": float(np.mean(pos_aps)) if pos_aps else None,
            "mean_all_ap": float(np.mean(all_aps)) if all_aps else None,
            "mean_neg_fpr5": float(np.mean(fprs)) if fprs else fpr_boot.get("mean_fpr"),
            "std_neg_fpr5": float(np.std(fprs, ddof=1)) if len(fprs) > 1 else 0.0,
            "mean_neg_fp_area_ha": float(np.mean(fphas)) if fphas else None,
            "hierarchical_pos_iou_33cl_x_seeds": boot,
            "hierarchical_neg_fpr5_162cl_x_seeds": fpr_boot,
        }

    # Key Claim 1 paired contrasts (33 clusters x 3 paired source seeds, Holm-adjusted)
    contrast_specs = [
        ("target_welford_base_vs_source_welford_base", "target_welford_base", "source_welford_base"),
        ("source_welford_adabn_vs_source_welford_base", "source_welford_adabn", "source_welford_base"),
        ("source_welford_tent_vs_source_welford_base", "source_welford_tent", "source_welford_base"),
        ("target_welford_adabn_vs_target_welford_base", "target_welford_adabn", "target_welford_base"),
        ("target_welford_tent_vs_target_welford_base", "target_welford_tent", "target_welford_base"),
        ("per_chip_zscore_base_vs_source_welford_base", "per_chip_zscore_base", "source_welford_base"),
    ]
    paired_contrasts: Dict[str, dict] = {}
    for cname, ca, cb in contrast_specs:
        if ca in npz_by_cond and cb in npz_by_cond:
            arrs = build_hierarchical_site_and_cluster_arrays_from_npz_pairs(
                npz_by_cond[ca], npz_by_cond[cb], pos_cluster_map
            )
            boot = hierarchical_site_seed_bootstrap(
                arrs["ia"],
                arrs["ua"],
                arrs["ib"],
                arrs["ub"],
                n_boot=n_boot,
                seed=boot_seed,
                site_inter_a=arrs["sia"],
                site_union_a=arrs["sua"],
                site_inter_b=arrs["sib"],
                site_union_b=arrs["sub"],
                site_cluster_idx=arrs["site_cluster_idx"],
            )
            paired_contrasts[cname] = {"a": ca, "b": cb, **boot}

    if paired_contrasts:
        keys = sorted(paired_contrasts.keys())
        p_raw = [float(paired_contrasts[k]["pooled_p_two_sided"]) for k in keys]
        p_holm = holm_adjust_pure(p_raw)
        for k, ph in zip(keys, p_holm):
            paired_contrasts[k]["pooled_p_holm"] = float(ph)

    return {
        "protocol": "multiseed_source_unet_zero_step_and_tta_sahara",
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "n_boot": int(n_boot),
        "conditions": conditions_summary,
        "paired_contrasts_holm": paired_contrasts,
        "per_seed_reports": per_seed_reports,
    }


def run_stage_multiseed_tta(
    seeds: Sequence[int] = SOURCE_SEEDS_ALL,
    device_str: str = "cuda",
    batch_size: int = 16,
    tent_epochs: int = 3,
    tent_lr: float = 1e-4,
    n_boot: int = 2000,
    resume: bool = True,
    manifest_path: str = "data/processed/chips/manifest.json",
    tta_preds_root: str = "experiments/logs/tta_preds_multiseed",
    output_path: str = "experiments/logs/source_unet_multiseed_tta.json",
) -> dict:
    """Run zero-step normalization, AdaBN, and TENT across all 3 temperate source seeds on Sahara test."""
    from src.training.ablate_source_unet import run_tta_ablation

    preds_root = Path(tta_preds_root)
    man_p = Path(manifest_path)
    out_p = Path(output_path)

    per_seed_reports: Dict[str, dict] = {}
    if resume and out_p.is_file():
        try:
            prev = json.loads(out_p.read_text(encoding="utf-8"))
            per_seed_reports = dict(prev.get("per_seed_reports", {}))
        except Exception:
            per_seed_reports = {}

    for s in seeds:
        s_int = int(s)
        ckpt_p = resolve_source_checkpoint_for_seed(s_int)
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Missing Source U-Net checkpoint for seed={s_int}: {ckpt_p}")
        ckpt_sha = sha256_file(str(ckpt_p))
        seed_preds_dir = preds_root / f"seed{s_int}"
        seed_json_p = seed_preds_dir / f"source_unet_tta_seed{s_int}.json"
        expected_npz = seed_preds_dir / "target_welford_tent.npz"

        if (
            resume
            and str(s_int) in per_seed_reports
            and per_seed_reports[str(s_int)].get("checkpoint_sha256") == ckpt_sha
            and expected_npz.is_file()
        ):
            print(f"[Resume Skip] Multi-seed TTA for source seed={s_int} already complete.", flush=True)
            continue

        print(f"\n=== Running Zero-Step / AdaBN / TENT for Source U-Net seed={s_int} ({ckpt_p}) ===", flush=True)
        rep = run_tta_ablation(
            checkpoint_path=ckpt_p,
            manifest_path=man_p,
            output_path=seed_json_p,
            device_str=device_str,
            batch_size=batch_size,
            seed=s_int,
            n_boot=min(1000, n_boot),
            tent_epochs=tent_epochs,
            tent_lr=tent_lr,
            save_preds_dir=str(seed_preds_dir),
        )
        per_seed_reports[str(s_int)] = rep

    agg = aggregate_multiseed_tta_from_npz(
        seeds=seeds,
        tta_preds_root=preds_root,
        manifest_path=man_p,
        per_seed_reports=per_seed_reports,
        n_boot=n_boot,
        boot_seed=42,
    )
    _atomic_write_json(out_p, agg)
    print("\n=== 3-Seed Temperate Source U-Net Zero-Step / TTA Summary (Sahara Test) ===", flush=True)
    for cond, info in agg["conditions"].items():
        ci = info["hierarchical_pos_iou_33cl_x_seeds"]["pooled_pct_ci_95"]
        print(
            f"  {cond:<24s} | Pos-IoU={info['mean_pos_iou']:.4f} +/- {info['std_pos_iou']:.4f} "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | FPR@5={(info['mean_neg_fpr5'] or 0.0)*100:5.2f}%",
            flush=True,
        )
    print(f"Saved multi-seed TTA report -> {out_p}", flush=True)
    return agg


def _run_source_paired_sweep(
    site_counts: Sequence[object],
    seeds: Sequence[int],
    lr: float,
    epochs: int,
    device_str: str,
    output_path: Path,
    preds_dir: str,
    resume: bool = True,
) -> List[dict]:
    """Train 1-to-1 source-paired Source-FT 6B runs (src_s -> ft_s) across site_counts and seeds."""
    from src.training.train import load_and_merge_config, train_and_evaluate_single_unet

    cfg = load_and_merge_config("configs/unet_source_ft.yaml", epochs_override=epochs)
    manifest_p = Path("data/processed/chips/manifest.json")
    manifest_hash = hashlib.sha256(manifest_p.read_bytes()).hexdigest() if manifest_p.is_file() else None

    merged: List[dict] = json.loads(output_path.read_text(encoding="utf-8")) if (resume and output_path.is_file()) else []
    lr_tag = str(float(lr))

    for sc in site_counts:
        sc_tag = str(sc).lower()
        for s in seeds:
            s_int = int(s)
            init_ckpt = resolve_source_checkpoint_for_seed(s_int)
            if not init_ckpt.is_file():
                raise FileNotFoundError(f"Missing matched temperate Source U-Net for seed={s_int}: {init_ckpt}")
            init_sha = sha256_file(str(init_ckpt))
            ckpt_subdir = f"unet_source_ft_srcpaired_{sc_tag}_lr{lr_tag}_seed{s_int}"
            fin_pt = Path(f"experiments/checkpoints/{ckpt_subdir}/final_model.pt")

            key = (str(sc), str(s_int), lr_tag)
            already = next(
                (
                    r for r in merged
                    if (str(r.get("site_count")), str(r.get("seed")), str(float(r.get("lr", -1)))) == key
                    and r.get("init_checkpoint_sha256") == init_sha
                    and (manifest_hash is None or r.get("dataset_manifest_hash") == manifest_hash)
                ),
                None,
            )
            if resume and already is not None and fin_pt.is_file():
                print(
                    f"[Resume Skip] Source-Paired Source-FT | sc={sc} | lr={format_lr_key(lr)} | seed={s_int} "
                    f"(init={init_ckpt.parent.name})",
                    flush=True,
                )
                continue

            print(
                f"\n=== Source-Paired Source-FT 6B | sc={sc} | lr={format_lr_key(lr)} | "
                f"seed={s_int} | init={init_ckpt} ===",
                flush=True,
            )
            res = train_and_evaluate_single_unet(
                cfg=cfg,
                seed=s_int,
                device_str=device_str,
                site_count=sc,
                is_sweep=True,
                init_checkpoint=str(init_ckpt),
                preds_dir=preds_dir,
                lr_scheduler="cosine",
                lr_override=float(lr),
                save_probs=True,
                persist_source_stats=False,
                ckpt_subdir_override=ckpt_subdir,
                model_slug_override=f"unet_source_ft_srcpaired_lr{format_lr_key(lr)}_resnet50",
            )
            res["source_paired_seed"] = s_int
            res["cv_selected_lr_tag"] = format_lr_key(lr)
            merged = [
                r for r in merged
                if (str(r.get("site_count")), str(r.get("seed")), str(float(r.get("lr", -1)))) != key
            ] + [res]
            _atomic_write_json(output_path, merged)
            fin_iou = (res.get("final_epoch_metrics") or {}).get("test_point_iou", 0.0)
            print(
                f"[Saved {output_path.name} ({len(merged)} runs)] sc={sc} lr={format_lr_key(lr)} "
                f"seed={s_int} | Fin Pos-IoU={fin_iou:.4f}",
                flush=True,
            )
    return merged


def run_stage_source_paired_ft(
    seeds: Sequence[int] = SOURCE_SEEDS_ALL,
    cv_json_path: str = "experiments/logs/gulf_loco_lr_cv.json",
    override_lr: Optional[float] = None,
    epochs: int = 50,
    device_str: str = "cuda",
    resume: bool = True,
) -> Dict[str, object]:
    """Run source-paired {5, 20, all} CV-selected LR and 113-site default-LR (3e-4) Source-FT 6B."""
    sel_lr, sel_key, sel_src = resolve_selected_lr_from_gulf_cv(cv_json_path, override_lr=override_lr)
    print(f"Resolved CV-selected LR: {sel_key} ({sel_lr}) from {sel_src}", flush=True)

    cv_runs = _run_source_paired_sweep(
        site_counts=(5, 20, "all"),
        seeds=seeds,
        lr=sel_lr,
        epochs=epochs,
        device_str=device_str,
        output_path=Path("experiments/logs/source_ft_srcpaired_cv_lr.json"),
        preds_dir="experiments/logs/rev_tier34_preds/source_ft_srcpaired_cv_lr",
        resume=resume,
    )

    # Also run 113-site default LR (3e-4) paired 1-to-1 across the 3 source seeds
    # (Skip redundant re-training if Gulf CV happened to select 3e-4 itself!)
    if abs(sel_lr - 3e-4) < 1e-12:
        default_runs = [r for r in cv_runs if str(r.get("site_count")) == "all"]
        _atomic_write_json(Path("experiments/logs/source_ft_srcpaired_default_lr.json"), default_runs)
    else:
        default_runs = _run_source_paired_sweep(
            site_counts=("all",),
            seeds=seeds,
            lr=3e-4,
            epochs=epochs,
            device_str=device_str,
            output_path=Path("experiments/logs/source_ft_srcpaired_default_lr.json"),
            preds_dir="experiments/logs/rev_tier34_preds/source_ft_srcpaired_default_lr",
            resume=resume,
        )
    return {"selected_lr": sel_lr, "selected_lr_key": sel_key, "cv_runs": len(cv_runs), "default_runs": len(default_runs)}


def run_stage_target_unet_checkpointed(
    seeds: Sequence[int] = SOURCE_SEEDS_ALL,
    epochs: int = 50,
    device_str: str = "cuda",
    resume: bool = True,
) -> List[dict]:
    """Train Target U-Net 6B (All, 3 seeds) saving final_model.pt and float16 probs."""
    from src.training.train import load_and_merge_config, train_and_evaluate_single_unet

    cfg = load_and_merge_config("configs/unet_target.yaml", epochs_override=epochs)
    out_p = Path("experiments/logs/target_unet_6b_all_checkpointed.json")
    preds_dir = "experiments/logs/rev_tier34_preds/target_unet_6b_all"
    manifest_p = Path("data/processed/chips/manifest.json")
    manifest_hash = hashlib.sha256(manifest_p.read_bytes()).hexdigest() if manifest_p.is_file() else None

    merged: List[dict] = json.loads(out_p.read_text(encoding="utf-8")) if (resume and out_p.is_file()) else []
    for s in seeds:
        s_int = int(s)
        ckpt_subdir = f"unet_target_all_seed{s_int}"
        fin_pt = Path(f"experiments/checkpoints/{ckpt_subdir}/final_model.pt")
        already = next(
            (
                r for r in merged
                if str(r.get("site_count")) == "all"
                and int(r.get("seed", -1)) == s_int
                and (manifest_hash is None or r.get("dataset_manifest_hash") == manifest_hash)
            ),
            None,
        )
        if resume and already is not None and fin_pt.is_file():
            print(f"[Resume Skip] Target U-Net 6B (All) seed={s_int} already saved at {fin_pt}", flush=True)
            continue

        print(f"\n=== Training Target U-Net 6B (All, 50 ep) | seed={s_int} ===", flush=True)
        res = train_and_evaluate_single_unet(
            cfg=cfg,
            seed=s_int,
            device_str=device_str,
            site_count="all",
            is_sweep=True,
            init_checkpoint=None,
            preds_dir=preds_dir,
            lr_scheduler="cosine",
            save_probs=True,
            persist_source_stats=False,
            ckpt_subdir_override=ckpt_subdir,
        )
        merged = [r for r in merged if int(r.get("seed", -1)) != s_int] + [res]
        _atomic_write_json(out_p, merged)
        fin_iou = (res.get("final_epoch_metrics") or {}).get("test_point_iou", 0.0)
        print(f"[Saved {out_p.name} ({len(merged)} runs)] seed={s_int} | Fin Pos-IoU={fin_iou:.4f}", flush=True)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merged Tier 3+4 Multi-Seed Source & Source-Paired Suite Runner.")
    parser.add_argument(
        "--step",
        default="all",
        choices=["all", "source", "tta", "source-ft", "target-unet"],
        help="Which suite step to execute (default: all)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs-source", type=int, default=80)
    parser.add_argument("--epochs-ft", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--cv-json", default="experiments/logs/gulf_loco_lr_cv.json")
    parser.add_argument("--selected-lr", type=float, default=None, help="Optional override for CV-selected LR")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    if args.step in ("all", "source"):
        run_stage_extra_source_seeds(
            seeds=EXTRA_SOURCE_SEEDS,
            epochs=args.epochs_source,
            device_str=args.device,
            resume=args.resume,
        )
    if args.step in ("all", "tta"):
        run_stage_multiseed_tta(
            seeds=SOURCE_SEEDS_ALL,
            device_str=args.device,
            batch_size=args.batch_size,
            n_boot=args.n_boot,
            resume=args.resume,
        )
    if args.step in ("all", "source-ft"):
        run_stage_source_paired_ft(
            seeds=SOURCE_SEEDS_ALL,
            cv_json_path=args.cv_json,
            override_lr=args.selected_lr,
            epochs=args.epochs_ft,
            device_str=args.device,
            resume=args.resume,
        )
    if args.step in ("all", "target-unet"):
        run_stage_target_unet_checkpointed(
            seeds=SOURCE_SEEDS_ALL,
            epochs=args.epochs_ft,
            device_str=args.device,
            resume=args.resume,
        )
    print(f"\n[run_multiseed_source_suite step={args.step} finished in {(time.time() - t0) / 60:.2f} min]", flush=True)


if __name__ == "__main__":
    main()

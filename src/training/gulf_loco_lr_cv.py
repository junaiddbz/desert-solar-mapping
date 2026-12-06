"""Grouped 3-fold country-disjoint Gulf CV for preliminary zero-leakage Source-FT learning-rate selection.

Performs zero-leakage internal cross-validation strictly within the MENA ``train`` split
(267 chips / 113 positive sites across JO, AE, SA, KW, QA, BH, OM, TN — zero contact with
held-out Sahara ``test`` [EG, DZ] or Morocco ``val`` [MA]).

Fold partition (strictly country- and site-disjoint):
  - ``fold1_holdout_AE``: hold out AE (49 chips: 31 pos / 18 neg, 14 pos sites)
  - ``fold2_holdout_GCC_TN``: hold out SA, KW, QA, BH, OM, TN (39 chips: 21 pos / 18 neg, 19 pos sites)
  - ``fold3_holdout_JO``: hold out JO (179 chips: 121 pos / 58 neg, 80 pos sites)

Pre-committed selection criterion:
  Highest unweighted 3-fold mean Fixed-Final (epoch 50) held-out positive pooled IoU,
  breaking ties (<1e-6) by lowest mean held-out adjacent-negative FPR@5, then highest
  pooled 3-fold positive IoU.

Outputs resumable atomic JSON to ``experiments/logs/gulf_loco_lr_cv.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging_utils import sha256_file

GULF_CV_FOLDS: Tuple[Dict[str, object], ...] = (
    {"name": "fold1_holdout_AE", "val_regions": ("AE",)},
    {"name": "fold2_holdout_GCC_TN", "val_regions": ("SA", "KW", "QA", "BH", "OM", "TN")},
    {"name": "fold3_holdout_JO", "val_regions": ("JO",)},
)

DEFAULT_LR_GRID: Tuple[float, ...] = (3e-4, 1e-4, 5e-5, 2e-5)


def format_lr_key(lr: float) -> str:
    """Canonical compact string key for a learning rate (e.g. '3e-4', '5e-5')."""
    val = float(lr)
    mantissa, exp = f"{val:.6e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    exp_i = int(exp)
    return f"{mantissa}e{exp_i}"


def build_gulf_cv_folds(
    manifest: Sequence[dict],
    folds: Sequence[Dict[str, object]] = GULF_CV_FOLDS,
) -> List[Dict[str, object]]:
    """Partition MENA ``split == 'train'`` entries into strictly country-disjoint CV folds.

    Raises ValueError if any train chip has an unassigned country or if any fold has
    country or site overlap between its train and held-out validation partitions.
    """
    train_chips = [c for c in manifest if c.get("split") == "train"]
    if not train_chips:
        raise ValueError("Manifest contains zero chips with split == 'train'.")

    assigned_regions = set()
    for f in folds:
        assigned_regions.update(str(r) for r in f["val_regions"])

    observed_regions = {str(c.get("region", "")) for c in train_chips}
    unassigned = observed_regions - assigned_regions
    if unassigned:
        raise ValueError(f"Unassigned regions in MENA train split: {sorted(unassigned)}")

    forbidden_regions = observed_regions & {"EG", "DZ", "MA"}
    if forbidden_regions:
        raise ValueError(f"Forbidden test/val regions found in train split: {sorted(forbidden_regions)}")

    built: List[Dict[str, object]] = []
    seen_val_ids = set()
    for f in folds:
        val_reg_set = {str(r) for r in f["val_regions"]}
        val_entries = sorted(
            [c for c in train_chips if str(c.get("region", "")) in val_reg_set],
            key=lambda c: c["chip_id"],
        )
        tr_entries = sorted(
            [c for c in train_chips if str(c.get("region", "")) not in val_reg_set],
            key=lambda c: c["chip_id"],
        )
        if not val_entries or not tr_entries:
            raise ValueError(f"Fold {f['name']} has empty train ({len(tr_entries)}) or val ({len(val_entries)}) partition.")

        tr_regs = {str(c.get("region", "")) for c in tr_entries}
        val_regs = {str(c.get("region", "")) for c in val_entries}
        if tr_regs & val_regs:
            raise ValueError(f"Country leakage in {f['name']}: {tr_regs & val_regs}")

        tr_sites = {str(c["site_id"]) for c in tr_entries}
        val_sites = {str(c["site_id"]) for c in val_entries}
        if tr_sites & val_sites:
            raise ValueError(f"Site leakage in {f['name']}: {tr_sites & val_sites}")

        for c in val_entries:
            cid = str(c["chip_id"])
            if cid in seen_val_ids:
                raise ValueError(f"Duplicate chip assignment across folds: {cid}")
            seen_val_ids.add(cid)

        val_pos = [c for c in val_entries if bool(c.get("is_positive", True))]
        val_neg = [c for c in val_entries if not bool(c.get("is_positive", True))]
        tr_pos = [c for c in tr_entries if bool(c.get("is_positive", True))]
        built.append({
            "name": str(f["name"]),
            "val_regions": sorted(val_regs),
            "train_regions": sorted(tr_regs),
            "train_entries": tr_entries,
            "val_entries": val_entries,
            "n_train_chips": len(tr_entries),
            "n_train_pos_chips": len(tr_pos),
            "n_val_chips": len(val_entries),
            "n_val_pos_chips": len(val_pos),
            "n_val_neg_chips": len(val_neg),
            "n_val_pos_sites": len({str(c["site_id"]) for c in val_pos}),
        })

    if len(seen_val_ids) != len(train_chips):
        raise ValueError(f"Fold partition covered {len(seen_val_ids)}/{len(train_chips)} train chips.")

    return built


def aggregate_lr_cv_results(
    runs: Sequence[dict],
    lr_grid: Sequence[float],
    expected_folds: Sequence[str],
) -> Tuple[Dict[str, dict], Optional[dict]]:
    """Aggregate per-fold runs by LR and apply the pre-committed selection rule."""
    by_lr: Dict[str, List[dict]] = {}
    for r in runs:
        by_lr.setdefault(str(r["lr_key"]), []).append(r)

    lr_summaries: Dict[str, dict] = {}
    for lr_val in lr_grid:
        lk = format_lr_key(lr_val)
        grp = sorted(by_lr.get(lk, []), key=lambda x: str(x["fold_name"]))
        if not grp:
            continue
        pos_ious = [float(r["final_val_pos_pooled_iou"]) for r in grp]
        all_ious = [float(r["final_val_all_pooled_iou"]) for r in grp]
        site_means = [float(r["final_val_site_mean_iou"]) for r in grp]
        pos_aps = [float(r["final_val_pos_pixel_ap"]) for r in grp if r.get("final_val_pos_pixel_ap") is not None]
        neg_fprs = [float(r["final_val_neg_fpr5"]) for r in grp if r.get("final_val_neg_fpr5") is not None]
        tot_inter = int(sum(int(r.get("final_val_pos_inter_px", 0)) for r in grp))
        tot_union = int(sum(int(r.get("final_val_pos_union_px", 0)) for r in grp))
        pooled_3fold_iou = float(tot_inter / tot_union) if tot_union > 0 else 0.0

        lr_summaries[lk] = {
            "lr": float(lr_val),
            "lr_key": lk,
            "n_folds_completed": len(grp),
            "complete": set(r["fold_name"] for r in grp) == set(expected_folds),
            "mean_fold_pos_iou": float(np.mean(pos_ious)),
            "std_fold_pos_iou": float(np.std(pos_ious, ddof=1)) if len(pos_ious) > 1 else 0.0,
            "pooled_3fold_pos_iou": pooled_3fold_iou,
            "mean_fold_all_iou": float(np.mean(all_ious)),
            "mean_fold_site_mean_iou": float(np.mean(site_means)),
            "mean_fold_pos_pixel_ap": float(np.mean(pos_aps)) if pos_aps else None,
            "mean_fold_neg_fpr5": float(np.mean(neg_fprs)) if neg_fprs else None,
            "per_fold_pos_iou": {str(r["fold_name"]): float(r["final_val_pos_pooled_iou"]) for r in grp},
            "per_fold_neg_fpr5": {
                str(r["fold_name"]): (float(r["final_val_neg_fpr5"]) if r.get("final_val_neg_fpr5") is not None else None)
                for r in grp
            },
        }

    complete_candidates = [v for v in lr_summaries.values() if v["complete"]]
    if not complete_candidates:
        return lr_summaries, None

    # Pre-committed selection: highest mean_fold_pos_iou, tie-break (<1e-6) by lowest mean_fold_neg_fpr5,
    # then highest pooled_3fold_pos_iou.
    def _rank_key(item: dict) -> Tuple[float, float, float]:
        mean_iou_bucket = round(float(item["mean_fold_pos_iou"]), 6)
        neg_fpr = float(item["mean_fold_neg_fpr5"]) if item.get("mean_fold_neg_fpr5") is not None else 1.0
        return (mean_iou_bucket, -neg_fpr, float(item["pooled_3fold_pos_iou"]))

    best = max(complete_candidates, key=_rank_key)
    selection = {
        "criterion": "max_mean_fold_fixed_final_pos_iou (tie-break: min_mean_fold_neg_fpr5, max_pooled_3fold_pos_iou)",
        "selected_lr": float(best["lr"]),
        "selected_lr_key": str(best["lr_key"]),
        "selected_mean_fold_pos_iou": float(best["mean_fold_pos_iou"]),
        "selected_pooled_3fold_pos_iou": float(best["pooled_3fold_pos_iou"]),
        "selected_mean_fold_neg_fpr5": best["mean_fold_neg_fpr5"],
        "ranking_by_mean_fold_pos_iou": [
            str(x["lr_key"]) for x in sorted(complete_candidates, key=_rank_key, reverse=True)
        ],
    }
    return lr_summaries, selection


def _evaluate_fold_fp32(
    model,
    val_loader,
    val_entries: List[dict],
    device,
    batch_size: int,
    seed: int,
    n_boot: int,
) -> Tuple[dict, int, int]:
    """Evaluate a model in strict FP32 on a held-out Gulf CV fold."""
    import torch
    from src.training.evaluate import evaluate_test_suite

    recs: List[dict] = []
    pos_inter = 0
    pos_union = 0
    model.eval()
    with torch.no_grad():
        for i, (imgs, masks) in enumerate(val_loader):
            imgs = imgs.to(device)
            logits = model(imgs).float()
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(bool)
            targets = masks.numpy().astype(bool)
            for b in range(imgs.size(0)):
                idx = i * batch_size + b
                if idx >= len(val_entries):
                    continue
                entry = val_entries[idx]
                yt = targets[b].squeeze()
                yp = preds[b].squeeze()
                is_pos = bool(entry.get("is_positive", True))
                if is_pos:
                    pos_inter += int(np.logical_and(yt, yp).sum())
                    pos_union += int(np.logical_or(yt, yp).sum())
                recs.append({
                    "chip_id": entry["chip_id"],
                    "site_id": entry["site_id"],
                    "region": entry.get("region", "unknown"),
                    "stratum": entry.get("stratum", "positive_site" if is_pos else "negative"),
                    "is_positive": is_pos,
                    "y_true": yt,
                    "y_pred": yp,
                    "y_prob": probs[b].squeeze(),
                })
    suite = evaluate_test_suite(recs, n_boot=n_boot, ci=95.0, seed=seed)
    return suite, pos_inter, pos_union


def run_gulf_loco_lr_cv(
    config_path: str = "configs/unet_source_ft.yaml",
    init_checkpoint: str = "experiments/checkpoints/unet_source/best_model.pt",
    manifest_path: str = "data/processed/chips/manifest.json",
    output_path: str = "experiments/logs/gulf_loco_lr_cv.json",
    lr_grid: Sequence[float] = DEFAULT_LR_GRID,
    seed: int = 42,
    epochs: int = 50,
    batch_size: int = 16,
    weight_decay: float = 1e-4,
    device_str: str = "cuda",
    n_boot: int = 200,
    resume: bool = True,
) -> dict:
    """Execute grouped 3-fold country-disjoint Gulf CV over the LR grid."""
    import torch
    from torch.utils.data import DataLoader
    from src.data.chips import ChipDataset
    from src.data.normalization import CANONICAL_S2_BANDS, resolve_norm_stats
    from src.models.unet import SolarUNet
    from src.training.train import load_and_merge_config, run_training
    from src.utils.seed_utils import make_dataloader_generator, seed_worker, set_seed

    man_p = Path(manifest_path)
    init_p = Path(init_checkpoint)
    out_p = Path(output_path)
    if not man_p.is_file():
        raise FileNotFoundError(f"Manifest not found: {man_p}")
    if not init_p.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {init_p}")

    cfg = load_and_merge_config(config_path, epochs_override=epochs)
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(man_p.read_bytes()).hexdigest()
    init_sha256 = sha256_file(str(init_p))
    folds = build_gulf_cv_folds(manifest)
    norm_stats, norm_hash = resolve_norm_stats("target_welford")
    bands = list(CANONICAL_S2_BANDS)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    use_amp = bool(cfg.get("training", {}).get("mixed_precision", True)) and (device.type == "cuda")

    try:
        init_payload = torch.load(init_p, map_location="cpu", weights_only=False)
    except TypeError:
        init_payload = torch.load(init_p, map_location="cpu")
    init_sd = init_payload["model_state_dict"] if isinstance(init_payload, dict) and "model_state_dict" in init_payload else init_payload

    runs: List[dict] = []
    if resume and out_p.is_file():
        try:
            prev = json.loads(out_p.read_text(encoding="utf-8"))
            if prev.get("dataset_manifest_hash") == manifest_hash and prev.get("init_checkpoint_sha256") == init_sha256:
                runs = list(prev.get("runs", []))
        except Exception:
            runs = []

    done_keys = {(str(r["lr_key"]), str(r["fold_name"]), int(r["seed"])) for r in runs}
    expected_folds = [str(f["name"]) for f in folds]

    def _save_state() -> dict:
        lr_summaries, selection = aggregate_lr_cv_results(runs, lr_grid, expected_folds)
        payload = {
            "protocol": "grouped_3fold_country_disjoint_gulf_cv",
            "zero_test_leakage": True,
            "excluded_splits": ["val (MA)", "test (EG, DZ)"],
            "config_path": str(config_path),
            "init_checkpoint": str(init_p).replace("\\", "/"),
            "init_checkpoint_sha256": init_sha256,
            "dataset_manifest_hash": manifest_hash,
            "norm_mode": "target_welford",
            "norm_stats_hash": norm_hash,
            "seed": int(seed),
            "epochs": int(epochs),
            "lr_scheduler": "cosine",
            "weight_decay": float(weight_decay),
            "batch_size": int(batch_size),
            "lr_grid": [float(x) for x in lr_grid],
            "folds": [
                {
                    "name": f["name"],
                    "val_regions": f["val_regions"],
                    "train_regions": f["train_regions"],
                    "n_train_chips": f["n_train_chips"],
                    "n_val_chips": f["n_val_chips"],
                    "n_val_pos_chips": f["n_val_pos_chips"],
                    "n_val_neg_chips": f["n_val_neg_chips"],
                    "n_val_pos_sites": f["n_val_pos_sites"],
                }
                for f in folds
            ],
            "runs": runs,
            "lr_summaries": lr_summaries,
            "selection": selection,
        }
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f".{out_p.name}.tmp")
        tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_p, out_p)
        return payload

    print(
        f"=== Grouped 3-Fold Country-Disjoint Gulf CV | LRs={[format_lr_key(x) for x in lr_grid]} "
        f"| seed={seed} | epochs={epochs} | device={device} ===",
        flush=True,
    )
    for lr_val in lr_grid:
        lk = format_lr_key(lr_val)
        for fold in folds:
            fname = str(fold["name"])
            rkey = (lk, fname, int(seed))
            if resume and rkey in done_keys:
                print(f"[Resume Skip] Gulf CV lr={lk} | {fname} | seed={seed}", flush=True)
                continue

            t0 = time.time()
            set_seed(seed)
            train_ds = ChipDataset(fold["train_entries"], norm_stats=norm_stats, band_names=bands, augment=True)
            val_ds = ChipDataset(fold["val_entries"], norm_stats=norm_stats, band_names=bands, augment=False)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                drop_last=(len(train_ds) > batch_size and len(train_ds) % batch_size == 1),
                worker_init_fn=seed_worker,
                generator=make_dataloader_generator(seed),
            )
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

            model = SolarUNet(
                encoder_name=cfg.get("model", {}).get("encoder", "resnet50"),
                encoder_weights=None,
                in_channels=6,
                classes=1,
            )
            model.load_state_dict(init_sd, strict=True)

            # Use a temporary checkpoint directory so CV scratch weights never pollute experiments/checkpoints/
            with tempfile.TemporaryDirectory(prefix=f"gulf_cv_{lk}_{fname}_") as tmp_ckpt_dir:
                history = run_training(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    epochs=epochs,
                    lr=float(lr_val),
                    weight_decay=float(weight_decay),
                    device_str=str(device),
                    checkpoint_dir=tmp_ckpt_dir,
                    use_amp=use_amp,
                    lr_scheduler="cosine",
                    freeze_bn=False,
                )
                last_sd = history.get("last_state_dict")
                if last_sd is not None:
                    model.load_state_dict({k: v.to(device) for k, v in last_sd.items()})
                val_suite, pos_inter, pos_union = _evaluate_fold_fp32(
                    model=model,
                    val_loader=val_loader,
                    val_entries=fold["val_entries"],
                    device=device,
                    batch_size=batch_size,
                    seed=seed,
                    n_boot=n_boot,
                )

            elapsed_s = time.time() - t0
            run_rec = {
                "lr": float(lr_val),
                "lr_key": lk,
                "fold_name": fname,
                "val_regions": fold["val_regions"],
                "seed": int(seed),
                "epochs": int(epochs),
                "n_train_chips": fold["n_train_chips"],
                "n_val_chips": fold["n_val_chips"],
                "n_val_pos_sites": fold["n_val_pos_sites"],
                "best_val_iou_micro": float(history.get("best_val_iou", 0.0)),
                "best_epoch": int(history.get("best_epoch", epochs)),
                "val_iou_history": [float(x) for x in history.get("val_iou", [])],
                "final_val_pos_pooled_iou": float(val_suite["test_point_iou"]),
                "final_val_pos_ci_lower": float(val_suite["test_ci_lower"]),
                "final_val_pos_ci_upper": float(val_suite["test_ci_upper"]),
                "final_val_site_mean_iou": float(val_suite["test_site_mean_iou"]),
                "final_val_all_pooled_iou": float(val_suite["test_all_pooled_iou"]),
                "final_val_pos_pixel_ap": val_suite.get("test_pixel_ap"),
                "final_val_all_pixel_ap": val_suite.get("test_all_pixel_ap"),
                "final_val_neg_fpr5": val_suite.get("neg_chip_fp_rate"),
                "final_val_neg_fp_area_ha": val_suite.get("neg_fp_area_ha"),
                "final_val_neg_fp_area_ha_per_100km2": val_suite.get("neg_fp_area_ha_per_100km2"),
                "final_val_pos_inter_px": int(pos_inter),
                "final_val_pos_union_px": int(pos_union),
                "elapsed_sec": float(elapsed_s),
            }
            runs = [
                r for r in runs
                if (str(r["lr_key"]), str(r["fold_name"]), int(r["seed"])) != rkey
            ] + [run_rec]
            done_keys.add(rkey)
            _save_state()
            fpr_pct = (run_rec["final_val_neg_fpr5"] or 0.0) * 100.0
            print(
                f"[Gulf CV lr={lk:<5s} | {fname:<20s}] "
                f"Fin Pos-IoU={run_rec['final_val_pos_pooled_iou']:.4f} | "
                f"All-IoU={run_rec['final_val_all_pooled_iou']:.4f} | "
                f"Neg FPR@5={fpr_pct:5.2f}% | BestEp={run_rec['best_epoch']:02d} ({elapsed_s:.1f}s)",
                flush=True,
            )

    final_payload = _save_state()
    print("\n=== Grouped 3-Fold Gulf CV Summary ===", flush=True)
    for lk, summ in final_payload["lr_summaries"].items():
        fpr_s = f"{summ['mean_fold_neg_fpr5'] * 100:.2f}%" if summ.get("mean_fold_neg_fpr5") is not None else "n/a"
        print(
            f"  lr={lk:<5s} | Mean Fold Pos-IoU={summ['mean_fold_pos_iou']:.4f} +/- {summ['std_fold_pos_iou']:.4f} "
            f"| Pooled 3-Fold Pos-IoU={summ['pooled_3fold_pos_iou']:.4f} | Mean Neg FPR@5={fpr_s}",
            flush=True,
        )
    if final_payload.get("selection"):
        sel = final_payload["selection"]
        print(
            f">>> SELECTED LR (a-priori Gulf CV): {sel['selected_lr_key']} "
            f"(Mean Fold Pos-IoU={sel['selected_mean_fold_pos_iou']:.4f}, "
            f"Pooled={sel['selected_pooled_3fold_pos_iou']:.4f})",
            flush=True,
        )
    print(f"Saved Gulf CV report -> {out_p}", flush=True)
    return final_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Grouped 3-fold country-disjoint Gulf CV for Source-FT LR selection.")
    parser.add_argument("--config", default="configs/unet_source_ft.yaml")
    parser.add_argument("--init-checkpoint", default="experiments/checkpoints/unet_source/best_model.pt")
    parser.add_argument("--manifest", default="data/processed/chips/manifest.json")
    parser.add_argument("--output", default="experiments/logs/gulf_loco_lr_cv.json")
    parser.add_argument("--lrs", default="3e-4,1e-4,5e-5,2e-5", help="Comma-separated LR grid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run-folds", action="store_true", help="Verify country-disjoint fold counts and exit")
    args = parser.parse_args()

    if args.dry_run_folds:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        folds = build_gulf_cv_folds(manifest)
        for f in folds:
            print(
                f"{f['name']:<22s} | val_regions={f['val_regions']} | "
                f"train={f['n_train_chips']} | val={f['n_val_chips']} "
                f"({f['n_val_pos_chips']} pos / {f['n_val_neg_chips']} neg, {f['n_val_pos_sites']} pos sites)"
            )
        return

    lr_grid = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
    run_gulf_loco_lr_cv(
        config_path=args.config,
        init_checkpoint=args.init_checkpoint,
        manifest_path=args.manifest,
        output_path=args.output,
        lr_grid=lr_grid,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        device_str=args.device,
        n_boot=args.n_boot,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

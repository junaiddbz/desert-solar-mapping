"""Main training loop for desert solar farm segmentation.

Supports:
- Model instantiations (U-Net baseline, DINOv2, Prithvi)
- Combined Dice + BCE loss
- AdamW optimizer with optional LR scheduling
- Mixed precision (AMP) when CUDA is available
- Validation tracking with IoU, F1, Precision, Recall
- Checkpointing best model by validation IoU
- Experiment logging via W&B / CSV
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import hashlib
import json
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models.unet import SolarUNet
from src.training.losses import DiceBCELoss
from src.training.evaluate import calibrate_best_threshold, compute_metrics, evaluate_at_threshold
from src.utils.seed_utils import (
    set_seed,
    seed_worker,
    make_dataloader_generator,
    build_nested_subsets,
    filter_manifest_by_sites,
    select_balanced_negative_chips,
)
from src.utils.logging_utils import ExperimentLogger, sha256_file


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = False,
    freeze_bn: bool = False,
) -> dict:
    """Train the model for one epoch."""
    model.train()
    if freeze_bn:
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    amp_mod = getattr(torch, "amp", None)
    if amp_mod is not None and hasattr(amp_mod, "GradScaler"):
        scaler = amp_mod.GradScaler("cuda", enabled=use_amp)
        autocast_ctx = lambda: amp_mod.autocast("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=use_amp)

    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        with autocast_ctx():
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)

        preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(bool)
        targets = masks.cpu().numpy().astype(bool)
        all_preds.append(preds.flatten())
        all_targets.append(targets.flatten())

    import numpy as np
    avg_loss = total_loss / len(dataloader.dataset)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = avg_loss
    return metrics


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> dict:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    amp_enabled = bool(use_amp) and (device.type == "cuda")
    amp_mod = getattr(torch, "amp", None)
    autocast_ctx = (
        (lambda: amp_mod.autocast("cuda", enabled=amp_enabled))
        if (amp_mod is not None and hasattr(amp_mod, "autocast"))
        else (lambda: torch.cuda.amp.autocast(enabled=amp_enabled))
    )

    with torch.no_grad(), autocast_ctx():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = criterion(logits.float(), masks)
            total_loss += loss.item() * images.size(0)

            preds = (torch.sigmoid(logits.float()) > 0.5).cpu().numpy().astype(bool)
            targets = masks.cpu().numpy().astype(bool)
            all_preds.append(preds.flatten())
            all_targets.append(targets.flatten())

    import numpy as np
    avg_loss = total_loss / len(dataloader.dataset)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = avg_loss
    return metrics


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    device_str: str = "cuda",
    checkpoint_dir: str = "experiments/checkpoints",
    logger: ExperimentLogger = None,
    use_amp: bool = None,
    lr_scheduler: str = "cosine",
    freeze_bn: bool = False,
) -> dict:
    """Execute complete training loop and return history."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    model = model.to(device)
    if use_amp is None:
        use_amp = (device.type == "cuda")
    else:
        use_amp = bool(use_amp) and (device.type == "cuda")

    criterion = DiceBCELoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        if lr_scheduler == "cosine"
        else None
    )

    best_val_iou = -1.0
    best_epoch = 0
    last_state_dict = None
    history = {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": []}

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, use_amp, freeze_bn=freeze_bn
        )
        val_metrics = validate(model, val_loader, criterion, device, use_amp=use_amp)
        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_iou"].append(train_metrics["iou"])
        history["val_iou"].append(val_metrics["iou"])

        cur_lr = scheduler.get_last_lr()[0] if scheduler is not None else float(lr)
        log_data = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_iou": train_metrics["iou"],
            "val_loss": val_metrics["loss"],
            "val_iou": val_metrics["iou"],
            "val_f1": val_metrics["f1"],
            "lr": cur_lr,
        }

        if logger:
            logger.log(log_data, step=epoch)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss: {train_metrics['loss']:.4f} IoU: {train_metrics['iou']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} IoU: {val_metrics['iou']:.4f}",
                flush=True,
            )

        # Checkpoint best model by validation IoU
        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            best_epoch = epoch
            ckpt_path = os.path.join(checkpoint_dir, "best_model.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_iou": best_val_iou,
                },
                ckpt_path,
            )

        if epoch == epochs:
            last_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_iou": val_metrics["iou"],
                },
                os.path.join(checkpoint_dir, "final_model.pt"),
            )

    history["best_val_iou"] = best_val_iou
    history["best_epoch"] = best_epoch
    history["last_state_dict"] = last_state_dict
    return history


def sanity_check_overfit_10_images():
    """Pipeline sanity check: verify model can overfit on 10 synthetic images."""
    print("Running Sanity Check: Overfit on 10 synthetic images...")
    set_seed(42)

    # 10 synthetic chips: 6 bands, 256x256
    x = torch.randn(10, 6, 256, 256)
    # Synthetic mask with high-frequency spatial square
    y = torch.zeros(10, 1, 256, 256)
    y[:, :, 64:192, 64:192] = 1.0

    dataset = TensorDataset(x, y)
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=make_dataloader_generator(42),
    )

    model = SolarUNet(encoder_name="resnet50", encoder_weights=None, in_channels=6, classes=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for epoch in range(1, 26):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)

        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                out = model(x.to(device))
                preds = (torch.sigmoid(out) > 0.5).cpu().numpy().astype(bool).flatten()
                targets = y.numpy().astype(bool).flatten()
                m = compute_metrics(targets, preds)
                print(f"  Sanity Epoch {epoch:02d} | Loss: {total_loss/10:.4f} | IoU: {m['iou']:.4f}")

    assert m["iou"] > 0.90, f"Overfit sanity check failed: IoU={m['iou']:.4f} <= 0.90"
    print(f"Sanity Check PASSED: Model successfully overfitted 10 images (IoU = {m['iou']:.4f} > 0.90)")


def load_and_merge_config(config_path: str, epochs_override: int = None) -> dict:
    """Load YAML experiment config and merge Hydra-style base defaults."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    defaults = cfg.pop("defaults", [])
    if defaults:
        config_dir = Path(config_path).resolve().parent
        for base_name in defaults:
            base_path = config_dir / f"{base_name}.yaml"
            if base_path.exists():
                with open(base_path, "r") as fb:
                    base_cfg = yaml.safe_load(fb) or {}
                for key, val in base_cfg.items():
                    if key == "defaults":
                        continue
                    if key not in cfg:
                        cfg[key] = val
                    elif isinstance(val, dict) and isinstance(cfg[key], dict):
                        cfg[key] = {**val, **cfg[key]}

    if epochs_override is not None:
        cfg.setdefault("training", {})["epochs"] = epochs_override
        print(f"Overriding training epochs to: {epochs_override}")
    return cfg


def prepare_unet_datasets(
    cfg: dict,
    seed: int,
    persist_source_stats: bool = True,
    site_count="all",
    bright_aug: bool = False,
    balanced_negatives: int = 0,
    manifest_path: str = "data/processed/chips/manifest.json",
):
    """Load manifest, split source/target sites (optionally subsetted by site_count), and resolve normalization stats."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run download_chips_batch.py first.")

    from src.data.chips import ChipDataset, compute_normalization_stats_from_chips
    from src.data.normalization import load_stats, save_stats, resolve_norm_stats

    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    domain = cfg.get("training", {}).get("domain", "train")
    all_s2_bands = cfg.get("data", {}).get("bands_s2", ["B2", "B3", "B4", "B8A", "B11", "B12"])
    bands = list(all_s2_bands)
    in_channels = cfg.get("model", {}).get("in_channels", 6)
    if in_channels == 3:
        bands = ["B4", "B3", "B2"]

    if domain == "source":
        all_source_chips = [c for c in manifest if c.get("split") == "source"]
        if len(all_source_chips) == 0:
            raise ValueError("Source domain selected, but zero chips found with split == 'source' in manifest!")

        source_sites = sorted(list({c["site_id"] for c in all_source_chips}))
        rng = np.random.default_rng(seed)
        shuffled_sites = rng.permutation(source_sites)
        n_val_sites = max(1, int(len(source_sites) * 0.20))
        val_sites_set = set(shuffled_sites[:n_val_sites])
        train_sites_set = set(shuffled_sites[n_val_sites:])

        train_manifest = [c for c in all_source_chips if c["site_id"] in train_sites_set]
        val_manifest = [c for c in all_source_chips if c["site_id"] in val_sites_set]
        print(f"Source-only protocol: {len(train_manifest)} train chips across {len(train_sites_set)} sites; "
              f"{len(val_manifest)} held-out source val chips across {len(val_sites_set)} sites.")

        src_train_paths = [c["img_path"] for c in train_manifest]
        # Stored .npy chips always carry all 6 canonical S2 bands even when in_channels == 3.
        full_norm_stats = compute_normalization_stats_from_chips(src_train_paths, all_s2_bands)
        norm_stats = {b: full_norm_stats[b] for b in bands}
        if persist_source_stats and len(bands) == 6:
            source_norm_path = Path("data/splits/norm_stats_source.json")
            save_stats(norm_stats, str(source_norm_path))
            proc_norm_path = Path("data/processed/norm_stats_source.json")
            if proc_norm_path.parent.exists():
                save_stats(norm_stats, str(proc_norm_path))
            print(f"Saved strict source-train normalization stats to {source_norm_path}")
    else:
        train_manifest_all = [c for c in manifest if c.get("split") == "train"]
        val_manifest = [c for c in manifest if c.get("split") == "val"]
        all_train_site_ids = sorted(list({
            c["site_id"].split("_")[-1] if "_" in c["site_id"] else c["site_id"]
            for c in train_manifest_all
            if c.get("is_positive", True)
        }))
        if site_count != "all" and isinstance(site_count, int):
            subsets = build_nested_subsets(all_train_site_ids, [site_count], seed=seed)
            selected = set(subsets.get(site_count, list(subsets.values())[-1]))
            train_manifest = select_balanced_negative_chips(
                train_manifest_all, selected, n_neg_target=int(balanced_negatives), seed=seed
            )
            train_sites_set = {c["site_id"] for c in train_manifest}
        else:
            train_manifest = train_manifest_all
            train_sites_set = {c["site_id"] for c in train_manifest}
        val_sites_set = {c["site_id"] for c in val_manifest}
        norm_stats, _ = resolve_norm_stats("target_welford")

    test_manifest = [c for c in manifest if c.get("split") == "test"]
    train_ds = ChipDataset(train_manifest, norm_stats=norm_stats, band_names=bands, augment=True, bright_aug=bright_aug)
    val_ds = ChipDataset(val_manifest, norm_stats=norm_stats, band_names=bands, augment=False)
    test_ds = ChipDataset(test_manifest, norm_stats=norm_stats, band_names=bands, augment=False)

    return {
        "domain": domain,
        "domain_label": "source" if domain == "source" else "target",
        "site_count": site_count,
        "bands": bands,
        "in_channels": in_channels,
        "manifest_hash": manifest_hash,
        "norm_stats": norm_stats,
        "train_manifest": train_manifest,
        "train_manifest_all": train_manifest if domain == "source" else train_manifest_all,
        "val_manifest": val_manifest,
        "test_manifest": test_manifest,
        "train_sites_set": train_sites_set,
        "val_sites_set": val_sites_set,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
    }


def run_unet_smoke_check(cfg: dict, device_str: str = "cuda"):
    """Run real-data production-batch forward/backward/AMP smoke check for SolarUNet."""
    seed = int(cfg.get("training", {}).get("seed", cfg.get("seed", 42)))
    set_seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    batch_size = int(cfg.get("training", {}).get("batch_size", 16))

    prep = prepare_unet_datasets(cfg, seed=seed, persist_source_stats=False)
    domain = prep["domain"]
    domain_label = prep["domain_label"]
    in_channels = prep["in_channels"]

    print(f"\n{'='*70}\n[U-NET SMOKE CHECK] domain={domain} ({domain_label}) on {device} (batch_size={batch_size})...\n{'='*70}")
    print(f"Verified dataset split: {len(prep['train_manifest'])} train, {len(prep['val_manifest'])} val, {len(prep['test_manifest'])} test chips")
    assert set(prep["bands"]).issubset(set(prep["norm_stats"].keys())), "Normalization stats missing required bands!"

    ckpt_dir = Path(f"experiments/checkpoints/{cfg.get('model', {}).get('name', 'unet')}_{domain_label}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    probe_file = ckpt_dir / ".write_probe"
    probe_file.write_text("ok")
    probe_file.unlink()
    print(f"Checkpoint path verified writable: {ckpt_dir}")

    train_loader = DataLoader(
        prep["train_ds"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(prep["train_ds"]) > batch_size and len(prep["train_ds"]) % batch_size == 1),
        worker_init_fn=seed_worker,
        generator=make_dataloader_generator(seed),
    )
    imgs, masks = next(iter(train_loader))
    assert imgs.ndim == 4 and imgs.shape[1] == in_channels and imgs.shape[2:] == (256, 256), f"Unexpected input tensor shape: {imgs.shape}"
    assert torch.isfinite(imgs).all(), "Non-finite pixel values in normalized U-Net batch!"
    assert torch.isin(masks, torch.tensor([0.0, 1.0])).all(), "Non-binary mask labels in U-Net batch!"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = SolarUNet(
        encoder_name=cfg.get("model", {}).get("encoder", "resnet50"),
        encoder_weights=cfg.get("model", {}).get("encoder_weights", "imagenet"),
        in_channels=in_channels,
        classes=cfg.get("model", {}).get("classes", 1),
    ).to(device)

    use_amp = (device.type == "cuda") and bool(cfg.get("training", {}).get("mixed_precision", True))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        autocast_ctx = lambda: torch.amp.autocast("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=use_amp)

    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("training", {}).get("lr", 3e-4)))

    imgs, masks = imgs.to(device), masks.to(device)
    model.train()
    optimizer.zero_grad()
    with autocast_ctx():
        out = model(imgs)
        loss = criterion(out, masks)

    assert out.shape == (imgs.shape[0], 1, 256, 256), f"U-Net output shape mismatch: {out.shape}"
    assert torch.isfinite(loss).item(), f"U-Net smoke loss is non-finite: {loss.item()}"

    if use_amp:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {n}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {n}"

    if device.type == "cuda":
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"Peak GPU VRAM allocated during U-Net ({domain_label}) batch size {imgs.shape[0]}: {peak_vram:.1f} MB")

    print(f"[SMOKE CHECK PASS] SolarUNet ({domain_label}) verified on real batch {tuple(imgs.shape)}, loss={loss.item():.4f}, AMP={use_amp}, all gradients finite.")
    print("=" * 70)


def train_and_evaluate_single_unet(
    cfg: dict,
    seed: int,
    device_str: str,
    site_count="all",
    is_sweep: bool = False,
    init_checkpoint: str = None,
    preds_dir: str = "experiments/logs/site_preds",
    bn_reest_init: bool = False,
    freeze_bn: bool = False,
    freeze_bn_affine: bool = False,
    lr_scheduler: str = "cosine",
    lr_override: float = None,
    bright_aug: bool = False,
    balanced_negatives: int = 0,
    save_probs: bool = False,
    persist_source_stats: bool = True,
    ckpt_subdir_override: str = None,
    model_slug_override: str = None,
) -> dict:
    """Train one U-Net run at (site_count, seed) and return its evaluation payload."""
    set_seed(seed)
    print(f"Set random seed: {seed} | site_count: {site_count}")

    prep = prepare_unet_datasets(
        cfg,
        seed=seed,
        persist_source_stats=persist_source_stats,
        site_count=site_count,
        bright_aug=bright_aug,
        balanced_negatives=balanced_negatives,
    )
    domain = prep["domain"]
    domain_label = prep["domain_label"]
    manifest_hash = prep["manifest_hash"]
    train_manifest = prep["train_manifest"]
    val_manifest = prep["val_manifest"]
    test_manifest = prep["test_manifest"]
    train_sites_set = prep["train_sites_set"]
    val_sites_set = prep["val_sites_set"]
    in_channels = prep["in_channels"]

    print(f"Train chips ({domain}, site_count={site_count}): {len(train_manifest)} | Val chips: {len(val_manifest)} | Test chips: {len(test_manifest)}")

    batch_size = int(cfg.get("training", {}).get("batch_size", 16))
    train_loader = DataLoader(
        prep["train_ds"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(prep["train_ds"]) > batch_size and len(prep["train_ds"]) % batch_size == 1),
        worker_init_fn=seed_worker,
        generator=make_dataloader_generator(seed),
    )
    val_loader = DataLoader(prep["val_ds"], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(prep["test_ds"], batch_size=batch_size, shuffle=False)

    model = SolarUNet(
        encoder_name=cfg.get("model", {}).get("encoder", "resnet50"),
        encoder_weights=cfg.get("model", {}).get("encoder_weights", "imagenet"),
        in_channels=in_channels,
        classes=cfg.get("model", {}).get("classes", 1),
    )

    init_ckpt_path = init_checkpoint or cfg.get("model", {}).get("init_checkpoint")
    if bn_reest_init and not init_ckpt_path:
        raise ValueError("--bn-reest-init requires --init-checkpoint or cfg.model.init_checkpoint")
    init_ckpt_sha256 = None
    if init_ckpt_path:
        if not os.path.exists(init_ckpt_path):
            raise FileNotFoundError(f"Initialization checkpoint not found: {init_ckpt_path}")
        try:
            init_payload = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            init_payload = torch.load(init_ckpt_path, map_location="cpu")
        state_d = init_payload["model_state_dict"] if isinstance(init_payload, dict) and "model_state_dict" in init_payload else init_payload
        model.load_state_dict(state_d, strict=True)
        init_ckpt_sha256 = sha256_file(init_ckpt_path)
        print(f"Initialized SolarUNet weights from {init_ckpt_path} (sha256={init_ckpt_sha256[:12]}...)")
        if bn_reest_init:
            if len(prep["bands"]) != 6:
                raise ValueError(f"--bn-reest-init expects 6-band input, got {len(prep['bands'])}")
            from src.training.ablate_source_unet import _reestimate_bn_stats, _stats_to_arrays

            unlabeled_imgs = [
                np.load(c["img_path"].replace("\\", "/")).astype(np.float32)
                for c in sorted(prep["train_manifest_all"], key=lambda item: item["chip_id"])
            ]
            means, stds = _stats_to_arrays(prep["norm_stats"], prep["bands"])
            bn_dev = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
            model = _reestimate_bn_stats(model, bn_dev, unlabeled_imgs, means, stds, False, batch_size)
            for mod in model.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.momentum = 0.1
            print(f"Re-estimated BatchNorm2d running stats on {len(unlabeled_imgs)} unlabeled target train chips before fine-tuning.")

    if freeze_bn:
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.eval()
                if freeze_bn_affine:
                    if mod.weight is not None:
                        mod.weight.requires_grad = False
                    if mod.bias is not None:
                        mod.bias.requires_grad = False

    epochs = int(cfg.get("training", {}).get("epochs", 50))
    lr = float(lr_override if lr_override is not None else cfg.get("training", {}).get("lr", 3e-4))
    wd = float(cfg.get("training", {}).get("weight_decay", 1e-4))
    use_amp = bool(cfg.get("training", {}).get("mixed_precision", True))
    sc_tag = str(site_count).lower()
    variant_cfg = cfg.get("model", {}).get("variant")
    model_prefix = variant_cfg if variant_cfg else f"{cfg.get('model', {}).get('name', 'unet')}_{domain_label}"
    model_slug = f"{variant_cfg}_resnet50" if variant_cfg else f"unet_{domain_label}_resnet50"
    if bn_reest_init:
        model_prefix = f"{model_prefix}_bn_init"
        model_slug = f"{model_slug}_bn_init"
    if freeze_bn:
        model_prefix = f"{model_prefix}_frozen_bn"
        model_slug = f"{model_slug}_frozen_bn"
    if bright_aug:
        model_prefix = f"{model_prefix}_bright_aug"
        model_slug = f"{model_slug}_bright_aug"
    ckpt_tags = [model_prefix]
    if is_sweep:
        ckpt_tags.append(sc_tag)
    if domain != "source" and lr_scheduler == "none":
        ckpt_tags.append("const_lr")
    if lr_override is not None:
        ckpt_tags.append(f"lr{lr_override}")
    if balanced_negatives > 0:
        ckpt_tags.append(f"bal{int(balanced_negatives)}")
    if is_sweep or len(ckpt_tags) > 1:
        ckpt_tags.append(f"seed{seed}")
    if model_slug_override:
        model_slug = str(model_slug_override)
    ckpt_subdir = str(ckpt_subdir_override) if ckpt_subdir_override else "_".join(ckpt_tags)
    ckpt_dir = f"experiments/checkpoints/{ckpt_subdir}"

    history = run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=wd,
        device_str=device_str,
        checkpoint_dir=ckpt_dir,
        use_amp=use_amp,
        lr_scheduler=lr_scheduler,
        freeze_bn=freeze_bn,
    )
    if domain == "source" and prep.get("norm_stats") and (not is_sweep or ckpt_subdir_override):
        from src.data.normalization import save_stats
        save_stats(prep["norm_stats"], f"{ckpt_dir}/norm_stats_source.json")

    print("\nEvaluating best checkpoint on Test Set...")
    best_ckpt = f"{ckpt_dir}/best_model.pt"
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    if os.path.exists(best_ckpt):
        try:
            ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    ckpt_sha256 = sha256_file(best_ckpt) if os.path.exists(best_ckpt) else "unknown"

    model = model.to(device)
    test_metrics = validate(model, test_loader, DiceBCELoss(), device, use_amp=use_amp)
    print(f"Test Loss: {test_metrics['loss']:.4f} | Test IoU: {test_metrics['iou']:.4f} | Test F1: {test_metrics['f1']:.4f}", flush=True)

    from src.training.evaluate import evaluate_test_suite, extract_final_epoch_metrics, save_site_predictions_npz
    n_boot = int(cfg.get("evaluation", {}).get("bootstrap_n", cfg.get("bootstrap_n", 1000)))
    ci_level = float(cfg.get("evaluation", {}).get("bootstrap_ci", cfg.get("bootstrap_ci", 95.0)))
    amp_enabled = bool(use_amp) and (device.type == "cuda")
    amp_mod = getattr(torch, "amp", None)
    autocast_ctx = (
        (lambda: amp_mod.autocast("cuda", enabled=amp_enabled))
        if (amp_mod is not None and hasattr(amp_mod, "autocast"))
        else (lambda: torch.cuda.amp.autocast(enabled=amp_enabled))
    )

    def _collect_chip_records(loader=None, manifest_entries=None):
        loader = loader or test_loader
        manifest_entries = manifest_entries or test_manifest
        recs = []
        model.eval()
        with torch.no_grad(), autocast_ctx():
            for i, (imgs, masks) in enumerate(loader):
                imgs = imgs.to(device)
                logits = model(imgs)
                probs = torch.sigmoid(logits.float()).cpu().numpy()
                preds = (probs > 0.5).astype(bool)
                targets = masks.numpy().astype(bool)
                for b in range(imgs.size(0)):
                    idx = i * batch_size + b
                    if idx < len(manifest_entries):
                        entry = manifest_entries[idx]
                        recs.append({
                            "chip_id": entry.get("chip_id", f"chip_{idx}"),
                            "site_id": entry["site_id"],
                            "region": entry.get("region", "unknown"),
                            "stratum": entry.get("stratum", "positive_site" if entry.get("is_positive", True) else "negative"),
                            "is_positive": bool(entry.get("is_positive", True)),
                            "y_true": targets[b].squeeze(),
                            "y_pred": preds[b].squeeze(),
                            "y_prob": probs[b].squeeze(),
                        })
        return recs

    chip_records = _collect_chip_records()
    test_eval = evaluate_test_suite(chip_records, n_boot=n_boot, ci=ci_level, seed=seed)
    val_recs_best = _collect_chip_records(val_loader, val_manifest)
    best_cal_th, best_cal_val_iou = calibrate_best_threshold(val_recs_best)
    best_cal_test = evaluate_at_threshold(chip_records, threshold=best_cal_th)
    test_eval["best_val_threshold"] = best_cal_th
    test_eval["best_val_calibrated_iou"] = best_cal_val_iou
    test_eval["test_iou_at_val_threshold"] = best_cal_test["test_point_iou"]
    test_eval["neg_fpr5_at_val_threshold"] = best_cal_test["neg_chip_fp_rate"]

    final_epoch_metrics = None
    last_sd = history.get("last_state_dict")
    if last_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in last_sd.items()})
        last_recs = _collect_chip_records()
        last_eval = evaluate_test_suite(last_recs, n_boot=n_boot, ci=ci_level, seed=seed)
        val_recs_fin = _collect_chip_records(val_loader, val_manifest)
        fin_cal_th, _ = calibrate_best_threshold(val_recs_fin)
        fin_cal_test = evaluate_at_threshold(last_recs, threshold=fin_cal_th)
        val_hist = history.get("val_iou", [])
        final_epoch_metrics = extract_final_epoch_metrics(
            last_eval,
            epoch=int(epochs),
            val_iou=float(val_hist[-1]) if val_hist else 0.0,
            val_iou_key="val_iou",
            fin_cal_th=fin_cal_th,
            fin_cal_test=fin_cal_test,
        )
        if is_sweep:
            fin_npz_path = Path(preds_dir) / "final_epoch" / f"{model_slug}_{sc_tag}_seed{seed}.npz"
            fin_npz_path.parent.mkdir(parents=True, exist_ok=True)
            save_site_predictions_npz(last_recs, str(fin_npz_path), save_probs=save_probs)
        else:
            fin_npz_path = Path(preds_dir) / "final_epoch" / f"{model_slug}_seed{seed}.npz"
            fin_npz_path.parent.mkdir(parents=True, exist_ok=True)
            save_site_predictions_npz(last_recs, str(fin_npz_path), save_probs=save_probs)

    point_iou = test_eval["test_point_iou"]
    lo = test_eval["test_ci_lower"]
    hi = test_eval["test_ci_upper"]
    npz_name = (
        str(Path(preds_dir) / f"{model_slug}_{sc_tag}_seed{seed}.npz")
        if is_sweep
        else str(Path(preds_dir) / f"{model_slug}_seed{seed}.npz")
    )
    Path(npz_name).parent.mkdir(parents=True, exist_ok=True)
    save_site_predictions_npz(chip_records, npz_name, save_probs=save_probs)

    best_v = history.get("best_val_iou")
    if best_v is None:
        val_ious = history.get("val_iou", [])
        best_v = max(val_ious) if val_ious else test_metrics["iou"]

    cfg_hash_payload = {**cfg, "site_count": site_count} if is_sweep else cfg
    if init_ckpt_path:
        cfg_hash_payload = {**cfg_hash_payload, "init_checkpoint": str(init_ckpt_path)}
    if bn_reest_init:
        cfg_hash_payload = {**cfg_hash_payload, "bn_reest_init": True}
    if freeze_bn:
        cfg_hash_payload = {**cfg_hash_payload, "freeze_bn": True, "freeze_bn_affine": bool(freeze_bn_affine)}
    if lr_scheduler != "cosine":
        cfg_hash_payload = {**cfg_hash_payload, "lr_scheduler": lr_scheduler}
    if lr_override is not None:
        cfg_hash_payload = {**cfg_hash_payload, "lr": float(lr_override)}
    if bright_aug:
        cfg_hash_payload = {**cfg_hash_payload, "bright_aug": True}
    if balanced_negatives > 0:
        cfg_hash_payload = {**cfg_hash_payload, "balanced_negatives": int(balanced_negatives)}
    config_hash = hashlib.sha256(json.dumps(cfg_hash_payload, sort_keys=True, default=str).encode()).hexdigest()

    return {
        "model": model_slug,
        "variant": model_slug,
        "domain": domain,
        "site_count": site_count,
        "seed": seed,
        "lr": float(lr),
        "lr_scheduler": lr_scheduler,
        "freeze_bn": bool(freeze_bn),
        "freeze_bn_affine": bool(freeze_bn_affine),
        "bright_aug": bool(bright_aug),
        "balanced_negatives": int(balanced_negatives),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "steps_per_epoch": int(len(train_loader)),
        "optimizer_steps_total": int(epochs * len(train_loader)),
        "dataset_manifest_hash": manifest_hash,
        "config_hash": config_hash,
        "init_checkpoint_path": str(init_ckpt_path) if init_ckpt_path else None,
        "init_checkpoint_sha256": init_ckpt_sha256,
        "bn_reest_init": bool(bn_reest_init),
        "checkpoint_path": best_ckpt,
        "checkpoint_sha256": ckpt_sha256,
        "train_chips_count": len(train_manifest),
        "val_chips_count": len(val_manifest),
        "test_chips_count": len(test_manifest),
        "selected_train_site_ids": sorted(list(train_sites_set)),
        "selected_val_site_ids": sorted(list(val_sites_set)),
        "best_val_iou": float(best_v),
        "best_epoch": int(history.get("best_epoch", epochs)),
        "val_iou_history": [float(x) for x in history.get("val_iou", [])],
        "source_val_iou": float(best_v) if domain == "source" else None,
        "target_val_iou": float(best_v) if domain == "train" else None,
        **test_eval,
        "final_epoch_metrics": final_epoch_metrics,
        "ci_method": "site_bootstrap_bca",
        "n_boot": n_boot,
        "ci_level": ci_level,
        "formatted_result": f"{point_iou:.4f} [95% BCa CI: {lo:.4f}, {hi:.4f}]",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PV Segmentation Model")
    parser.add_argument("--sanity-check", action="store_true", help="Run 10-image overfit sanity check")
    parser.add_argument("--smoke-check", action="store_true", help="Run real-batch production smoke check and exit")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--device", type=str, default=None, help="Computation device (cuda or cpu)")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Optional pretrained U-Net checkpoint for transfer fine-tuning")
    parser.add_argument("--bn-reest-init", action="store_true", help="Re-estimate BatchNorm running stats on unlabeled target train pool after loading --init-checkpoint")
    parser.add_argument("--freeze-bn", action="store_true", help="Lock BatchNorm2d running stats in eval mode during training")
    parser.add_argument("--freeze-bn-affine", action="store_true", help="Also freeze BatchNorm2d affine gamma/beta weights when --freeze-bn is set")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning-rate override")
    parser.add_argument("--lr-scheduler", type=str, default="cosine", choices=["cosine", "none"], help="LR schedule: cosine (default) or none (constant)")
    parser.add_argument("--bright-aug", action="store_true", help="Enable radiometric brightness/contrast jitter augmentation")
    parser.add_argument("--balanced-negatives", type=int, default=0, help="Augment low-shot subset up to K negative desert training chips")
    parser.add_argument("--save-probs", action="store_true", help="Save float16 prediction probabilities inside .npz archives")
    parser.add_argument("--site-counts", type=str, default=None, help="Optional comma-separated target site budgets (e.g. '5,20,all')")
    parser.add_argument("--seeds", type=str, default=None, help="Optional comma-separated seeds (e.g. '42,7,2024')")
    parser.add_argument("--output-file", type=str, default=None, help="Optional JSON output path")
    parser.add_argument("--preds-dir", type=str, default="experiments/logs/site_preds", help="Directory for .npz predictions & control arrays")
    parser.add_argument("--resume", action="store_true", help="Skip (site_count, seed) runs already present in sweep output with matching hashes")
    args = parser.parse_args()

    if args.sanity_check or args.config is None:
        sanity_check_overfit_10_images()
    else:
        cfg = load_and_merge_config(args.config, epochs_override=args.epochs)
        print(f"Loaded config: {args.config}")
        device_str = args.device if args.device is not None else cfg.get("device", "cuda")

        if args.smoke_check:
            run_unet_smoke_check(cfg, device_str=device_str)
            sys.exit(0)

        is_sweep = (args.site_counts is not None or args.seeds is not None)
        if not is_sweep:
            seed = int(cfg.get("training", {}).get("seed", cfg.get("seed", 42)))
            unet_out = train_and_evaluate_single_unet(
                cfg,
                seed=seed,
                device_str=device_str,
                site_count="all",
                is_sweep=False,
                init_checkpoint=args.init_checkpoint,
                preds_dir=args.preds_dir,
                bn_reest_init=args.bn_reest_init,
                freeze_bn=args.freeze_bn,
                freeze_bn_affine=args.freeze_bn_affine,
                lr_scheduler=args.lr_scheduler,
                lr_override=args.lr,
                bright_aug=args.bright_aug,
                balanced_negatives=args.balanced_negatives,
                save_probs=args.save_probs,
            )
            os.makedirs("experiments/logs", exist_ok=True)
            log_filename = Path(args.output_file) if args.output_file else Path(
                "experiments/logs/unet_source_results.json" if unet_out["domain"] == "source" else "experiments/logs/unet_target_results.json"
            )
            tmp_log = log_filename.with_name(f".{log_filename.name}.tmp")
            with open(tmp_log, "w") as f:
                json.dump(unet_out, f, indent=2)
            os.replace(tmp_log, log_filename)
            print(f"U-Net ({unet_out['domain']}) Test IoU: {unet_out['formatted_result']}")
            print(f"Saved {log_filename} (checkpoint sha256={unet_out['checkpoint_sha256'][:12]}...)")
        else:
            sc_raw = args.site_counts or "5,20,all"
            site_counts = [int(s.strip()) if s.strip().isdigit() else s.strip() for s in sc_raw.split(",")]
            seed_raw = args.seeds or str(cfg.get("training", {}).get("seed", cfg.get("seed", 42)))
            seeds = [int(s.strip()) for s in seed_raw.split(",")]

            out_file = Path(args.output_file or "experiments/logs/unet_target_sweep_results.json")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            merged = json.loads(out_file.read_text()) if (args.resume and out_file.exists()) else []
            manifest_path = Path("data/processed/chips/manifest.json")
            manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None
            done_keys = {
                (str(r.get("site_count")), str(r.get("seed"))): (r.get("dataset_manifest_hash"), r.get("config_hash"))
                for r in merged
            }

            eff_init = args.init_checkpoint or cfg.get("model", {}).get("init_checkpoint")
            for sc in site_counts:
                cfg_h = {**cfg, "site_count": sc}
                if eff_init:
                    cfg_h["init_checkpoint"] = str(eff_init)
                if args.bn_reest_init:
                    cfg_h["bn_reest_init"] = True
                if args.freeze_bn:
                    cfg_h["freeze_bn"] = True
                    cfg_h["freeze_bn_affine"] = bool(args.freeze_bn_affine)
                if args.lr_scheduler != "cosine":
                    cfg_h["lr_scheduler"] = args.lr_scheduler
                if args.lr is not None:
                    cfg_h["lr"] = float(args.lr)
                if args.bright_aug:
                    cfg_h["bright_aug"] = True
                if args.balanced_negatives > 0:
                    cfg_h["balanced_negatives"] = int(args.balanced_negatives)
                expected_cfg_hash = hashlib.sha256(
                    json.dumps(cfg_h, sort_keys=True, default=str).encode()
                ).hexdigest()
                for s in seeds:
                    key = (str(sc), str(s))
                    if args.resume and key in done_keys:
                        logged_mhash, logged_chash = done_keys[key]
                        if (manifest_hash is None or logged_mhash == manifest_hash) and logged_chash == expected_cfg_hash:
                            print(f"[Resume Skip] Target U-Net | site_count={sc} | seed={s} already present in {out_file.name} with matching hashes.")
                            continue
                    res = train_and_evaluate_single_unet(
                        cfg,
                        seed=s,
                        device_str=device_str,
                        site_count=sc,
                        is_sweep=True,
                        init_checkpoint=args.init_checkpoint,
                        preds_dir=args.preds_dir,
                        bn_reest_init=args.bn_reest_init,
                        freeze_bn=args.freeze_bn,
                        freeze_bn_affine=args.freeze_bn_affine,
                        lr_scheduler=args.lr_scheduler,
                        lr_override=args.lr,
                        bright_aug=args.bright_aug,
                        balanced_negatives=args.balanced_negatives,
                        save_probs=args.save_probs,
                    )
                    merged = [r for r in merged if (str(r.get("site_count")), str(r.get("seed"))) != key] + [res]
                    tmp_log = out_file.with_name(f".{out_file.name}.tmp")
                    with open(tmp_log, "w") as f:
                        json.dump(merged, f, indent=2)
                    os.replace(tmp_log, out_file)
                    print(f"U-Net sweep checkpoint saved to {out_file} ({len(merged)} runs): site={sc}, seed={s}, IoU={res['formatted_result']}")

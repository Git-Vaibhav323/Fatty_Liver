"""Train HAMIL-Net with mixed precision, uncertainty weighting, and early stopping."""

from __future__ import annotations

import argparse
import os
import random
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from data.augmentation import cutmix_data, mixup_data
from data.dataset import get_loaders
from losses import attention_consistency_loss, build_loss_fn
from models.hamil_net import HAMILNet
from utils import load_checkpoint, save_checkpoint, set_seed

# Step-by-step prints for the first successful training batch only, then silenced.
_TRAIN_STEP_DEBUG_VERBOSE: bool = True


def _soft_targets_from_labels(labels: torch.Tensor) -> torch.Tensor:
    return labels.float() / 2.0


def apply_mixup(
    full_img: torch.Tensor,
    lesion: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    mixed_full, mixed_lesion, y_a, y_b, lam = mixup_data(full_img, lesion, labels, alpha)
    return mixed_full, mixed_lesion, y_a, y_b, lam


def apply_cutmix(
    full_img: torch.Tensor,
    lesion: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    mixed_full, mixed_lesion, y_a, y_b, lam = cutmix_data(full_img, lesion, labels, alpha)
    return mixed_full, mixed_lesion, y_a, y_b, lam


def focal_on_pair(
    focal: torch.nn.Module,
    logits: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    return lam * focal(logits, y_a) + (1.0 - lam) * focal(logits, y_b)


def _autocast_ctx(config: Config):
    """torch.amp.autocast with explicit device_type (API-safe for CPU/CUDA)."""
    device_type = "cuda" if config.device == "cuda" else "cpu"
    enabled = bool(config.use_amp and device_type == "cuda")
    return torch.amp.autocast(device_type=device_type, enabled=enabled, dtype=torch.float16)


class _CpuGradScaler:
    """Passthrough when CUDA GradScaler is not used (CPU or AMP off)."""

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        pass

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        pass


def _make_scaler(config: Config) -> Any:
    if config.device == "cuda" and config.use_amp:
        return torch.amp.GradScaler("cuda", enabled=True)
    return _CpuGradScaler()


@torch.no_grad()
def debug_single_batch(model: HAMILNet, loader: DataLoader, config: Config) -> None:
    print("Running debug batch...")
    batch = next(iter(loader))
    print(f"  full_image shape: {batch['full_image'].shape}")
    print(f"  lesion_crop shape: {batch['lesion_crop'].shape}")
    print(f"  label shape: {batch['label'].shape}")
    print(f"  labels sample: {batch['label'][:5]}")
    model.eval()
    with _autocast_ctx(config):
        out = model(
            batch["full_image"].to(config.device),
            batch["lesion_crop"].to(config.device),
        )
    print(f"  classification output: {out['classification'].shape}")
    print(f"  malignancy score: {out['malignancy_score'].shape}")
    print("Debug batch PASSED")


def train_one_epoch(
    model: HAMILNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fns: Tuple[torch.nn.Module, Any, torch.nn.Module, torch.nn.Module],
    scaler: Any,
    scheduler: Any,
    config: Config,
) -> Dict[str, float]:
    global _TRAIN_STEP_DEBUG_VERBOSE
    model.train()
    focal_loss, _loc_unused, score_loss_fn, uncertainty_weighter = loss_fns

    total = 0.0
    n_batches = 0
    total_cls = 0.0
    total_loc = 0.0
    total_score = 0.0

    accumulation_steps = max(int(getattr(config, "accumulation_steps", 1)), 1)
    optimizer.zero_grad(set_to_none=True)
    for batch_idx, batch in enumerate(tqdm(loader, desc="train", leave=False)):
        verbose = _TRAIN_STEP_DEBUG_VERBOSE and config.debug_train_loop
        use_mix = config.use_mixup and random.random() > 0.5
        use_cut = config.use_cutmix and not use_mix
        lam = 1.0
        y_a, y_b = batch["label"], batch["label"]

        if use_mix:
            mixed = apply_mixup(
                batch["full_image"].float(),
                batch["lesion_crop"].float(),
                batch["label"],
                config.mixup_alpha,
            )
            batch = {
                **batch,
                "full_image": mixed[0],
                "lesion_crop": mixed[1],
            }
            y_a, y_b, lam = mixed[2], mixed[3], mixed[4]
        elif use_cut:
            mixed = apply_cutmix(
                batch["full_image"].float(),
                batch["lesion_crop"].float(),
                batch["label"],
                config.cutmix_alpha,
            )
            batch = {**batch, "full_image": mixed[0], "lesion_crop": mixed[1]}
            y_a, y_b, lam = mixed[2], mixed[3], mixed[4]

        try:
            if verbose:
                print(f"  [DEBUG] batch_idx={batch_idx}, moving to device...")
            full_img = batch["full_image"].to(config.device)
            lesion_crop = batch["lesion_crop"].to(config.device)
            labels = batch["label"].to(config.device)
            if verbose:
                print(
                    f"  [DEBUG] full_img={full_img.shape}, labels={labels.shape}, unique={labels.unique()}"
                )

            if verbose:
                print("  [DEBUG] forward pass...")
            with _autocast_ctx(config):
                outputs = model(full_img, lesion_crop)
                if verbose:
                    print(f"  [DEBUG] outputs keys: {list(outputs.keys())}")

                if lam >= 1.0 - 1e-8:
                    if verbose:
                        print("  [DEBUG] computing cls_loss...")
                    cls_loss = focal_loss(outputs["classification"], labels)
                else:
                    if verbose:
                        print("  [DEBUG] computing cls_loss (mixup/cutmix)...")
                    cls_loss = focal_on_pair(
                        focal_loss, outputs["classification"], y_a.to(config.device), y_b.to(config.device), lam
                    )
                if verbose:
                    print(f"  [DEBUG] cls_loss={cls_loss.item():.4f}")

                if verbose:
                    print("  [DEBUG] computing loc_loss...")
                attn = outputs["attn_weights"]
                if isinstance(attn, tuple):
                    attn = attn[0]
                if attn is None:
                    raise RuntimeError("attn_weights is None; MultiheadAttention must use need_weights=True.")
                if not isinstance(attn, torch.Tensor):
                    raise TypeError(
                        f"attn_weights must be a Tensor (got {type(attn)}); do not wrap with torch.tensor()."
                    )
                attn_t = attn.to(device=config.device, dtype=torch.float32)
                loc_loss = attention_consistency_loss(attn_t)
                # The attention entropy auxiliary is unstable; keep only as a tiny regularizer.
                loc_loss_scaled = loc_loss * 0.001
                if verbose:
                    print(f"  [DEBUG] loc_loss={loc_loss.item():.4f}")

                if verbose:
                    print("  [DEBUG] computing score_loss...")
                if lam >= 1.0 - 1e-8:
                    soft_targets = labels.float() / 2.0
                else:
                    soft_targets = lam * _soft_targets_from_labels(y_a.to(config.device)) + (
                        1.0 - lam
                    ) * _soft_targets_from_labels(y_b.to(config.device))
                score_loss = score_loss_fn(
                    outputs["malignancy_score"].squeeze(-1), soft_targets
                )
                if verbose:
                    print(f"  [DEBUG] score_loss={score_loss.item():.4f}")

                if verbose:
                    print("  [DEBUG] combining losses...")
                if config.use_uncertainty_weighting:
                    total_loss = uncertainty_weighter([cls_loss, score_loss])
                else:
                    total_loss = cls_loss + score_loss
                # Add the scaled auxiliary term outside uncertainty weighting.
                total_loss = total_loss + loc_loss_scaled
                if verbose:
                    print(f"  [DEBUG] total_loss={total_loss.item():.4f}")

            if verbose:
                print("  [DEBUG] backward...")
            loss_for_backprop = total_loss / float(accumulation_steps)
            scaler.scale(loss_for_backprop).backward()

            do_step = ((batch_idx + 1) % accumulation_steps == 0) or ((batch_idx + 1) == len(loader))
            if do_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if verbose:
                print(f"  [DEBUG] batch {batch_idx} DONE")

            if batch_idx == 0 and verbose:
                print(
                    "  [DEBUG] FIRST BATCH SUCCEEDED — disabling step debug prints for remaining batches."
                )
                _TRAIN_STEP_DEBUG_VERBOSE = False

        except Exception as e:
            print(f"\n CRASH at batch_idx={batch_idx}")
            print(f" Error type: {type(e).__name__}")
            print(f" Error message: {e}")
            traceback.print_exc()
            raise

        loss_item = float(total_loss.item())
        total += loss_item
        total_cls += float(cls_loss.item())
        total_loc += float(loc_loss_scaled.item())
        total_score += float(score_loss.item())
        n_batches += 1
        if batch_idx % 5 == 0 and not verbose:
            print(f"  Batch {batch_idx}/{len(loader)} — loss: {loss_item:.4f}")

    denom = max(n_batches, 1)
    return {
        "loss": total / denom,
        "cls_loss": total_cls / denom,
        "loc_loss": total_loc / denom,
        "score_loss": total_score / denom,
    }


@torch.no_grad()
def validate(
    model: HAMILNet,
    loader: DataLoader,
    focal_loss: torch.nn.Module,
    mse_loss: torch.nn.Module,
    uncertainty_weighter: torch.nn.Module,
    config: Config,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    for batch in loader:
        full_img = batch["full_image"].to(config.device)
        lesion = batch["lesion_crop"].to(config.device)
        labels = batch["label"].to(config.device)

        with _autocast_ctx(config):
            outputs = model(full_img, lesion)
            cls_loss = focal_loss(outputs["classification"], labels)
            attn = outputs["attn_weights"]
            if isinstance(attn, tuple):
                attn = attn[0]
            if attn is None:
                raise RuntimeError("attn_weights is None during validation.")
            attn_t = attn.to(device=config.device, dtype=torch.float32)
            loc_loss = attention_consistency_loss(attn_t)
            loc_loss_scaled = loc_loss * 0.001
            soft = _soft_targets_from_labels(labels)
            score_loss = mse_loss(outputs["malignancy_score"].squeeze(-1), soft)
            if config.use_uncertainty_weighting:
                loss = uncertainty_weighter([cls_loss, score_loss])
            else:
                loss = cls_loss + score_loss
            loss = loss + loc_loss_scaled

        total_loss += float(loss.item())
        n_batches += 1
        logits = outputs["classification"]
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    preds_arr = np.concatenate(all_preds, axis=0)
    try:
        y_oh = np.eye(config.num_classes)[labels_arr]
        auc = float(roc_auc_score(y_oh, probs_arr, multi_class="ovr", average="macro"))
    except ValueError:
        auc = 0.0

    pred_counter = Counter(preds_arr.tolist())
    true_counter = Counter(labels_arr.tolist())
    print(f"  Val pred dist: {dict(sorted(pred_counter.items()))}")
    print(f"  Val true dist: {dict(sorted(true_counter.items()))}")
    for cls in range(config.num_classes):
        if pred_counter.get(cls, 0) == 0:
            print(f"  COLLAPSE: Never predicting class {cls}!")

    rep = classification_report(
        labels_arr,
        preds_arr,
        target_names=["Normal", "Benign", "Malignant"],
        zero_division=0,
        output_dict=True,
    )
    for cls_name in ["Normal", "Benign", "Malignant"]:
        r = rep[cls_name]
        print(
            f"  {cls_name}: P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1-score']:.2f}"
        )

    return {
        "loss": total_loss / max(n_batches, 1),
        "auc": auc,
        "pred_classes": int(len(set(preds_arr.tolist()))),
        "all_val_preds": preds_arr.tolist(),
    }


def _build_optimizer(
    model: HAMILNet, uncertainty_weighter: torch.nn.Module, config: Config
) -> torch.optim.Optimizer:
    backbone_params = list(model.shared_backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_model_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    other_params = other_model_params + list(uncertainty_weighter.parameters())
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.lr * config.backbone_lr_multiplier},
            {"params": other_params, "lr": config.lr},
        ],
        weight_decay=config.weight_decay,
    )


def _build_scheduler(optimizer: torch.optim.Optimizer) -> Any:
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-7
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HAMIL-Net on liver ultrasound.")
    parser.add_argument("--data_root", type=str, default=None, help="Dataset root (train/ and test/ subfolders).")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU (avoids GPU driver/CUDA crashes on some setups).")
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config()
    if args.data_root is not None:
        config.data_root = args.data_root
    if args.epochs is not None:
        config.epochs = int(args.epochs)
    if args.cpu:
        config.device = "cpu"
    if args.no_amp:
        config.use_amp = False
    if args.batch_size is not None:
        config.batch_size = int(args.batch_size)
    if config.device == "cpu":
        config.use_amp = False

    # Windows stability knobs: reduce native thread contention (OpenCV/OMP/CUDA).
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        import cv2  # type: ignore

        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    try:
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    set_seed(config.seed)

    try:
        # Always retrain from scratch after objective/sampler/schedule changes.
        ckpt_del = os.path.join(config.checkpoint_dir, "hamil_net_best.pt")
        if os.path.exists(ckpt_del):
            os.remove(ckpt_del)
            print(f"Deleted old checkpoint: {ckpt_del}")

        train_loader, val_loader, test_loader, _train_class_counts = get_loaders(config)
        # IMPORTANT: because we already use a WeightedRandomSampler (balanced sampling),
        # adding inverse-frequency class weights in the loss can over-correct and collapse
        # the model to predicting the rarest class. We therefore disable class weights here.
        class_weights = None

        model = HAMILNet(config).to(config.device)
        print(f"HAMIL-Net parameters: {model.count_parameters():,}")

        debug_single_batch(model, train_loader, config)

        focal_loss, _loc_unused, score_loss_fn, uncertainty_weighter = build_loss_fn(
            config, class_weights=class_weights
        )
        focal_loss = focal_loss.to(config.device)
        uncertainty_weighter = uncertainty_weighter.to(config.device)

        loss_fns = (focal_loss, _loc_unused, score_loss_fn, uncertainty_weighter)

        optimizer = _build_optimizer(model, uncertainty_weighter, config)
        scheduler = _build_scheduler(optimizer)

        scaler = _make_scaler(config)

        best_auc = 0.0
        patience_counter = 0
        ckpt_path = Path(config.checkpoint_dir) / "hamil_net_best.pt"

        # Phase 1: Freeze backbone, train only new layers (epochs 1..freeze_backbone_epochs)
        freeze_epochs = max(int(getattr(config, "freeze_backbone_epochs", 0)), 0)
        if freeze_epochs > 0:
            for param in model.shared_backbone.parameters():
                param.requires_grad = False
            print(f"Backbone frozen — Phase 1 training ({freeze_epochs} epochs)")

        for epoch in range(config.epochs):
            # Phase 2: Unfreeze backbone after warmup
            if freeze_epochs > 0 and epoch == freeze_epochs:
                for param in model.shared_backbone.parameters():
                    param.requires_grad = True
                print("Backbone unfrozen — Phase 2 training started")
                # IMPORTANT: rebuild optimizer/scheduler so unfrozen params are fully picked up.
                optimizer = _build_optimizer(model, uncertainty_weighter, config)
                scheduler = _build_scheduler(optimizer)
                remaining_epochs = config.epochs - epoch
                print(f"Optimizer rebuilt for Phase 2, remaining={remaining_epochs} epochs")

            print(f"Epoch {epoch+1}/{config.epochs}")
            train_metrics = train_one_epoch(
                model,
                train_loader,
                optimizer,
                loss_fns,
                scaler,
                scheduler,
                config,
            )
            val_metrics = validate(
                model,
                val_loader,
                focal_loss,
                score_loss_fn,
                uncertainty_weighter,
                config,
            )
            scheduler.step(epoch)
            wts = uncertainty_weighter.get_weights()
            print(
                f"Epoch {epoch+1}/{config.epochs} | "
                f"cls={train_metrics['cls_loss']:.4f} loc={train_metrics['loc_loss']:.4f} "
                f"score={train_metrics['score_loss']:.4f} total={train_metrics['loss']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | val_auc={val_metrics['auc']:.4f}"
            )
            print(
                f"Task weights — Cls:{wts[0]:.3f} Score:{wts[1]:.3f}"
            )

            # Convergence guard: after backbone unfreeze, detect collapse and intervene.
            if epoch >= 8:
                all_val_preds = val_metrics.get("all_val_preds", [])
                if len(set(all_val_preds)) < 2:
                    print("CRITICAL: Model collapsed after backbone unfreeze!")
                    print("Intervention: resetting classification head weights")

                    def _reset(m: torch.nn.Module) -> None:
                        if hasattr(m, "reset_parameters"):
                            m.reset_parameters()

                    model.cls_head.apply(_reset)
                    for pg in optimizer.param_groups:
                        pg["lr"] *= 0.1
                    print(f"Backbone lr reduced to: {optimizer.param_groups[0]['lr']:.2e}")

            if val_metrics["auc"] > best_auc:
                best_auc = val_metrics["auc"]
                patience_counter = 0
                save_checkpoint(
                    ckpt_path,
                    model,
                    optimizer,
                    epoch,
                    val_metrics,
                    {"data_root": str(config.data_root_path)},
                )
                print(f"Saved new best checkpoint (AUC={best_auc:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= config.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if ckpt_path.is_file():
            load_checkpoint(ckpt_path, model, optimizer=None)
            print(f"Loaded best checkpoint from {ckpt_path}")
    except Exception as e:
        print(f"TRAINING CRASHED: {e}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

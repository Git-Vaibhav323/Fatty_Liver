"""Train baseline models (ResNet, DenseNet, EfficientNet, ViT, late fusion)."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
from tqdm import tqdm

from config import Config

from data.dataset import get_loaders
from models.baselines.cnn_late_fusion import CNNLateFusionBaseline
from models.baselines.densenet121 import DenseNet121Baseline
from models.baselines.efficientnet_b4 import EfficientNetB4Baseline
from models.baselines.resnet50 import ResNet50Baseline
from models.baselines.vit_b16 import ViTB16Baseline
from utils import save_checkpoint, set_seed


def _amp_cm(config: Config):
    if config.device == "cuda":
        try:
            from torch.amp import autocast as amp_autocast

            return amp_autocast("cuda", enabled=config.use_amp)
        except ImportError:
            from torch.cuda.amp import autocast as cuda_autocast

            return cuda_autocast(enabled=config.use_amp)
    return nullcontext()


def build_model(name: str, config: Config) -> torch.nn.Module:
    name = name.lower()
    if name == "resnet50":
        return ResNet50Baseline(num_classes=config.num_classes)
    if name == "densenet121":
        return DenseNet121Baseline(num_classes=config.num_classes)
    if name == "efficientnet_b4":
        return EfficientNetB4Baseline(num_classes=config.num_classes)
    if name == "vit_b16":
        return ViTB16Baseline(num_classes=config.num_classes)
    if name == "cnn_late_fusion":
        return CNNLateFusionBaseline(config)
    raise ValueError(f"Unknown model: {name}")


def train_loop(config: Config, model_name: str) -> None:
    set_seed(config.seed)
    train_loader, val_loader, _, class_weights = get_loaders(config)
    model = build_model(model_name, config).to(config.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.lr,
        epochs=config.epochs,
        steps_per_epoch=max(len(train_loader), 1),
    )
    scaler = GradScaler(enabled=config.use_amp and config.device == "cuda")
    w = class_weights.to(config.device)

    best_acc = 0.0
    ckpt_path = Path(config.checkpoint_dir) / f"baseline_{model_name}.pt"

    for epoch in range(config.epochs):
        model.train()
        for batch in tqdm(train_loader, desc=f"{model_name} ep{epoch+1}"):
            x = batch["full_image"].to(config.device)
            les = batch["lesion_crop"].to(config.device)
            y = batch["label"].to(config.device)
            optimizer.zero_grad(set_to_none=True)
            with _amp_cm(config):
                out = model(x, les)
                logits = out["classification"]
                loss = F.cross_entropy(logits, y, weight=w)
                soft = y.float() / 2.0
                loss = loss + F.mse_loss(out["malignancy_score"].squeeze(1), soft)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["full_image"].to(config.device)
                les = batch["lesion_crop"].to(config.device)
                y = batch["label"].to(config.device)
                with _amp_cm(config):
                    logits = model(x, les)["classification"]
                pred = logits.argmax(dim=1)
                correct += int((pred == y).sum().item())
                total += y.numel()
        acc = correct / max(total, 1)
        print(f"Epoch {epoch+1}: val acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            save_checkpoint(
                ckpt_path,
                model,
                optimizer,
                epoch,
                {"acc": acc},
                {"model": model_name},
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["resnet50", "densenet121", "efficientnet_b4", "vit_b16", "cnn_late_fusion"],
    )
    args = p.parse_args()
    train_loop(Config(), args.model)


if __name__ == "__main__":
    main()

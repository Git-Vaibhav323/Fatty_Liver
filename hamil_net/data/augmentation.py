"""Albumentations pipelines and MixUp / CutMix for ultrasound images."""

from __future__ import annotations

from typing import Tuple

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2


_IMAGENET_RGB_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_RGB_STD = [0.229, 0.224, 0.225]


def get_train_transforms(img_size: int = 224) -> A.Compose:
    """Strong augmentation pipeline for RGB medical ultrasound."""
    size = (img_size, img_size)
    return A.Compose(
        [
            A.RandomResizedCrop(size=size, scale=(0.75, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.CLAHE(clip_limit=4.0, p=0.4),
            A.RandomShadow(p=0.2),
            A.Sharpen(alpha=(0.2, 0.5), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.GaussNoise(std_range=(0.02, 0.12), p=0.3),
            A.GridDistortion(p=0.2),
            A.ElasticTransform(alpha=120.0, sigma=120.0 * 0.05, p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 12),
                hole_height_range=(10, 30),
                hole_width_range=(10, 30),
                fill=0,
                p=0.4,
            ),
            A.Normalize(mean=_IMAGENET_RGB_MEAN, std=_IMAGENET_RGB_STD),
            ToTensorV2(),
        ]
    )


def get_val_transforms(img_size: int = 224) -> A.Compose:
    """Resize + ImageNet RGB normalize for validation and test."""
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=_IMAGENET_RGB_MEAN, std=_IMAGENET_RGB_STD),
            ToTensorV2(),
        ]
    )


def _rand_bbox_hw(size_hw: Tuple[int, int], lam: float) -> Tuple[int, int, int, int]:
    """Random box for CutMix; size_hw = (H, W); returns (h1, w1, h2, w2) for tensor[:, :, h1:h2, w1:w2]."""
    h, w = size_hw
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(h * cut_ratio)
    cut_w = int(w * cut_ratio)
    cy = np.random.randint(h)
    cx = np.random.randint(w)
    h1 = int(np.clip(cy - cut_h // 2, 0, h))
    w1 = int(np.clip(cx - cut_w // 2, 0, w))
    h2 = int(np.clip(cy + cut_h // 2, 0, h))
    w2 = int(np.clip(cx + cut_w // 2, 0, w))
    return h1, w1, h2, w2


def mixup_data(
    x_full: torch.Tensor,
    x_lesion: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """MixUp for two-branch inputs and one-hot or soft labels.

    Returns mixed tensors, lam, and index tensor for permutation.
    """
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0
    batch_size = x_full.size(0)
    index = torch.randperm(batch_size, device=x_full.device)
    mixed_full = lam * x_full + (1.0 - lam) * x_full[index]
    mixed_lesion = lam * x_lesion + (1.0 - lam) * x_lesion[index]
    y_a, y_b = y, y[index]
    return mixed_full, mixed_lesion, y_a, y_b, lam


def cutmix_data(
    x_full: torch.Tensor,
    x_lesion: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """CutMix on full-image branch; lesion branch uses same lambda mix."""
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0
    batch_size = x_full.size(0)
    index = torch.randperm(batch_size, device=x_full.device)
    _, _, height, width = x_full.shape
    h1, w1, h2, w2 = _rand_bbox_hw((height, width), lam)
    mixed_full = x_full.clone()
    mixed_full[:, :, h1:h2, w1:w2] = x_full[index, :, h1:h2, w1:w2]
    mixed_lesion = lam * x_lesion + (1.0 - lam) * x_lesion[index]
    y_a, y_b = y, y[index]
    return mixed_full, mixed_lesion, y_a, y_b, lam

"""
Liver ultrasound dataset: predefined train/ + test/ folders, RGB, center-crop lesion branch.

When ``<data_root>/train`` and ``<data_root>/test`` exist with class subfolders, the official
test split is preserved; validation is carved from train only (stratified, image-level).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import Config
from data.augmentation import get_train_transforms, get_val_transforms
from data.class_mapping import CLASS_NAMES, map_label

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _list_class_images(root: Path) -> List[Tuple[Path, int]]:
    """List (path, label_id) with label Normal=0, Benign=1, Malignant=2."""
    rows: List[Tuple[Path, int]] = []
    if not root.is_dir():
        return rows
    for class_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        try:
            lid = map_label(class_dir.name)
        except ValueError:
            continue
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.is_file() and _is_image(img_path):
                rows.append((img_path.resolve(), lid))
    return rows


def _print_split_distribution(tag: str, labels: List[int]) -> None:
    arr = np.array(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=3)
    n0, n1, n2 = int(counts[0]), int(counts[1]), int(counts[2])
    total = len(labels)
    print(
        f"[{tag}] {CLASS_NAMES[0]}:{n0}  {CLASS_NAMES[1]}:{n1}  {CLASS_NAMES[2]}:{n2} | Total: {total}"
    )


def _build_predefined_rows(config: Config, split: str) -> List[Dict[str, Any]]:
    """Train/val from ``train/``; test from ``test/`` only."""
    root = config.data_root_path.resolve()
    train_root = root / "train"
    test_root = root / "test"
    if not train_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(
            f"Expected {train_root} and {test_root} with class subfolders (Benign, Malignant, Normal)."
        )

    if split == "test":
        pairs = _list_class_images(test_root)
        rows = [{"img_path": str(p), "label": lid} for p, lid in pairs]
        _print_split_distribution("Test", [r["label"] for r in rows])
        return rows

    pairs = _list_class_images(train_root)
    if not pairs:
        raise FileNotFoundError(f"No images under {train_root}")
    paths = [p for p, _ in pairs]
    labels = np.array([lid for _, lid in pairs], dtype=np.int64)
    idx = np.arange(len(labels))
    val_fraction = float(config.val_holdout_fraction)
    strat = labels if np.bincount(labels).min() >= 2 else None
    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_fraction,
        random_state=config.seed,
        shuffle=True,
        stratify=strat,
    )

    if split == "train":
        sel = train_idx
    elif split == "val":
        sel = val_idx
    else:
        raise ValueError(f"split must be train, val, or test; got {split!r}")

    rows = [{"img_path": str(paths[i]), "label": int(labels[i])} for i in sel]
    tag = "Train" if split == "train" else "Val"
    _print_split_distribution(tag, [r["label"] for r in rows])
    return rows


class LiverUltrasoundDataset(Dataset):
    """
    RGB ultrasound samples with a full-field tensor and a center-crop lesion proxy.

    Lesion branch: center 112×112 from the augmented 224×224 field, resized to 224×224.
    """

    def __init__(self, config: Config, split: str) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test'; got {split!r}")

        self.config = config
        self.split = split

        if config.use_predefined_train_test_folders:
            self.data = _build_predefined_rows(config, split)
        else:
            raise NotImplementedError(
                "Only predefined train/ + test/ folder layout is supported. "
                "Set use_predefined_train_test_folders=True."
            )

        if split == "train":
            self.transform = get_train_transforms(config.img_size)
        else:
            self.transform = get_val_transforms(config.img_size)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data[idx]
        img_path = Path(row["img_path"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing image: {img_path}")

        img = Image.open(img_path).convert("RGB")
        arr = np.array(img)
        augmented = self.transform(image=arr)
        full_tensor: torch.Tensor = augmented["image"]
        if full_tensor.dim() != 3 or full_tensor.shape[0] != 3:
            raise ValueError(f"Expected CHW with 3 channels, got {tuple(full_tensor.shape)}")

        _, h, w = full_tensor.shape
        if h != self.config.img_size or w != self.config.img_size:
            raise ValueError(f"Expected spatial {self.config.img_size}, got {(h, w)}")

        crop_side = 112
        margin = (self.config.img_size - crop_side) // 2
        crop = full_tensor[:, margin : margin + crop_side, margin : margin + crop_side]
        lesion_crop = F.interpolate(
            crop.unsqueeze(0),
            size=(self.config.img_size, self.config.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        label = int(row["label"])
        return {
            "full_image": full_tensor,
            "lesion_crop": lesion_crop,
            "label": torch.tensor(label, dtype=torch.long),
            "has_annotation": torch.tensor(False, dtype=torch.bool),
            "img_path": str(img_path),
        }


def _collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "full_image": torch.stack([b["full_image"] for b in batch], dim=0),
        "lesion_crop": torch.stack([b["lesion_crop"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "has_annotation": torch.stack([b["has_annotation"] for b in batch], dim=0),
        "img_path": [b["img_path"] for b in batch],
    }


def _train_split_class_counts(train_labels: List[int]) -> np.ndarray:
    return np.bincount(np.array(train_labels, dtype=np.int64), minlength=3).astype(np.float64)


def _sampler_from_train_labels(train_labels: List[int]) -> tuple[WeightedRandomSampler, np.ndarray]:
    """
    WeightedRandomSampler with inverse-frequency weights computed from THIS train split.

    Also caps oversampling so the highest-weight class is at most 3× the lowest-weight class,
    preventing the model from seeing almost only the rarest class.
    """
    class_counts = _train_split_class_counts(train_labels)
    class_counts = np.clip(class_counts, 1.0, None)

    # Inverse frequency
    raw = 1.0 / class_counts
    # Normalize so sum == num_classes (doesn't matter for sampler, but keeps scales sane)
    w = raw / raw.sum() * len(class_counts)
    # Cap ratio (max <= 3 * min)
    w_min = float(w.min())
    w = np.minimum(w, w_min * 3.0)
    # Renormalize after capping
    w = w / w.sum() * len(class_counts)

    sample_weights = np.array([float(w[int(lab)]) for lab in train_labels], dtype=np.float64)
    sample_weights_t = torch.DoubleTensor(sample_weights.tolist())
    sampler = WeightedRandomSampler(
        weights=sample_weights_t,
        num_samples=len(sample_weights_t),
        replacement=True,
    )
    return sampler, sample_weights


def get_loaders(
    config: Config,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Returns train_loader, val_loader, test_loader, train_class_counts (3,).
    """
    train_ds = LiverUltrasoundDataset(config, split="train")
    val_ds = LiverUltrasoundDataset(config, split="val")
    test_ds = LiverUltrasoundDataset(config, split="test")

    train_labels = [int(train_ds.data[i]["label"]) for i in range(len(train_ds))]
    sampler, sample_weights = _sampler_from_train_labels(train_labels)
    train_class_counts = _train_split_class_counts(train_labels)
    train_class_counts_t = torch.tensor(train_class_counts, dtype=torch.float32)
    # Print effective sampling mass by class (sanity-check for inversion/collapse)
    labels_arr = np.array(train_labels, dtype=np.int64)
    effective = sample_weights / max(sample_weights.sum(), 1e-12)
    names = ["Normal", "Benign", "Malignant"]
    for i, name in enumerate(names):
        frac = float(effective[labels_arr == i].sum())
        print(f"  Sampler mass {name}: {frac:.3f}")

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_fn,
    )
    return train_loader, val_loader, test_loader, train_class_counts_t

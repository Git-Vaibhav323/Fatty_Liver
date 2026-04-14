"""Grad-CAM++ and cross-attention overlays for qualitative paper figures."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from io import BytesIO
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from data.dataset import get_loaders
from models.hamil_net import HAMILNet
from utils import load_checkpoint, set_seed


class _HAMILGradCAMWrapper(nn.Module):
    """Exposes class logits from ``HAMILNet`` for Grad-CAM (single tensor input)."""

    def __init__(self, core: HAMILNet) -> None:
        super().__init__()
        self.core = core
        self._lesion: torch.Tensor | None = None

    def set_lesion(self, lesion: torch.Tensor) -> None:
        self._lesion = lesion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._lesion is None:
            raise RuntimeError("Call set_lesion() before forward.")
        out = self.core(x, self._lesion)
        return out["classification"]


def _to_rgb_vis(img1: torch.Tensor) -> np.ndarray:
    """Normalize tensor (C,H,W) to float RGB [0,1]."""
    x = img1.detach().cpu().float().numpy()
    if x.ndim == 3 and x.shape[0] in (1, 3):
        if x.shape[0] == 3:
            x = x.transpose(1, 2, 0)
            x = (x - x.min()) / (x.max() - x.min() + 1e-8)
            return x
        x = x[0]
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return np.stack([x, x, x], axis=-1)


def _pick_target_layers(wrapper: _HAMILGradCAMWrapper) -> list[nn.Module]:
    """
    Robustly pick a conv layer for timm EfficientNet-B4 backbone.
    Preference: shared_backbone.proj[0] (1x1 Conv2d), else last Conv2d found.
    """
    core = wrapper.core
    try:
        layer = core.shared_backbone.proj[0]
        if isinstance(layer, nn.Conv2d):
            return [layer]
    except Exception:
        pass
    last_conv: nn.Module | None = None
    for m in core.shared_backbone.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError("Could not find any Conv2d layer in shared_backbone for Grad-CAM.")
    return [last_conv]


def generate_attention_overlay(
    model: HAMILNet,
    full_image: torch.Tensor,
    lesion_crop: torch.Tensor,
    class_idx: int | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """
    Build a horizontal panel: grayscale ultrasound | Grad-CAM++ | attention map.

    ``full_image`` and ``lesion_crop`` are expected as (1,1,H,W) batches.
    """
    model.eval()
    wrapper = _HAMILGradCAMWrapper(model).to(device)
    fi = full_image.to(device)
    lc = lesion_crop.to(device)
    wrapper.set_lesion(lc)

    target_layers = _pick_target_layers(wrapper)
    cam = GradCAMPlusPlus(model=wrapper, target_layers=target_layers)
    targets = None
    if class_idx is not None:
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        targets = [ClassifierOutputTarget(class_idx)]

    try:
        with torch.enable_grad():
            grayscale_cam = cam(input_tensor=fi, targets=targets)
    except Exception as e:
        print(f"GradCAM failed: {e}")
        traceback.print_exc()
        raise
    cam_np = grayscale_cam[0]

    rgb = _to_rgb_vis(fi[0])
    vis = show_cam_on_image(rgb, cam_np, use_rgb=True)

    with torch.no_grad():
        out = model(fi, lc)
        aw = out["attn_weights"].float().cpu()
        if aw.dim() == 4:
            heat = aw[0].mean(dim=0).numpy()
        elif aw.dim() == 3:
            heat = aw[0].numpy()
        else:
            heat = aw.numpy()
        heat = np.nan_to_num(heat, nan=0.0)
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(rgb, vmin=0, vmax=1)
    axes[0].set_title("Input")
    axes[0].axis("off")
    axes[1].imshow(vis)
    axes[1].set_title("Grad-CAM++")
    axes[1].axis("off")
    im = axes[2].imshow(heat, cmap="magma")
    axes[2].set_title("Cross-attn (mean)")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    bio = BytesIO()
    fig.savefig(bio, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    bio.seek(0)
    import matplotlib.image as mpimg

    img = mpimg.imread(bio)
    return img


def batch_visualize(
    model: HAMILNet,
    loader: DataLoader,
    num_samples: int = 20,
    save_dir: str | Path = "results/viz/",
) -> None:
    """Save side-by-side panels for the first ``num_samples`` batches."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    k = 0
    for batch in tqdm(loader, desc="viz"):
        if k >= num_samples:
            break
        full = batch["full_image"].to(device)
        les = batch["lesion_crop"].to(device)
        labels = batch["label"]
        bsz = full.shape[0]
        for i in range(bsz):
            if k >= num_samples:
                break
            cls_idx = int(labels[i].item())
            panel = generate_attention_overlay(
                model,
                full[i : i + 1],
                les[i : i + 1],
                class_idx=cls_idx,
                device=str(device),
            )
            out_path = save_dir / f"sample_{k:03d}.png"
            plt.imsave(out_path, panel)
            k += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="../dataset")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/hamil_net_best.pt"
    )
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="results/gradcam/")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    config = Config()
    config.data_root = args.data_root
    set_seed(config.seed)

    _, _, test_loader, _ = get_loaders(config)
    model = HAMILNet(config).to(config.device)
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    checkpoint = torch.load(ckpt, map_location=config.device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    model.to(config.device)

    batch_visualize(
        model,
        test_loader,
        num_samples=int(args.num_samples),
        save_dir=args.save_dir,
    )
    print(f"Saved {int(args.num_samples)} visualizations to {args.save_dir}")


if __name__ == "__main__":
    main()

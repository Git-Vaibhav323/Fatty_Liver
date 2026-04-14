"""Focal loss, soft BCE, and learned multi-task uncertainty weighting."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal loss for imbalanced lesion classes; emphasizes hard misclassified examples.

    When ``weight`` is provided, it scales per-class terms before focal modulation.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.1,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = float(label_smoothing)
        if weight is not None:
            self.register_buffer("class_weight", weight.float())
        else:
            self.class_weight = None
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Hard class indices
        if targets.dim() == 1:
            n_classes = int(logits.size(1))
            eps = self.label_smoothing
            if eps > 0.0:
                smooth = torch.full_like(
                    logits, eps / max(n_classes - 1, 1), dtype=logits.dtype
                )
                smooth.scatter_(1, targets.unsqueeze(1), 1.0 - eps)
                log_prob = F.log_softmax(logits, dim=1)
                ce = -(smooth * log_prob).sum(dim=1)
            else:
                ce = F.cross_entropy(logits, targets, reduction="none")

            pt = torch.exp(-ce)
            focal_weight = (1.0 - pt) ** self.gamma
            loss = focal_weight * ce

            if self.class_weight is not None:
                loss = loss * self.class_weight[targets]
        # Soft / one-hot targets (used for some augmentation setups)
        else:
            logp = F.log_softmax(logits, dim=1)
            p = logp.exp()
            ce = -(targets * logp).sum(dim=1)
            pt = (p * targets).sum(dim=1).clamp_min(1e-8)
            loss = (1.0 - pt) ** self.gamma * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class SmoothBCELoss(nn.Module):
    """BCE with label smoothing for scalar risk supervision."""

    def __init__(self, smoothing: float = 0.05) -> None:
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy(pred, t, reduction="mean")


class UncertaintyWeightedLoss(nn.Module):
    """
    Homoscedastic uncertainty weighting across tasks (Kendall et al., CVPR 2018).

    Learns scalar log-variance terms so each task's loss is scaled automatically.
    """

    def __init__(self, num_tasks: int = 3) -> None:
        super().__init__()
        self.log_sigma = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses: List[torch.Tensor]) -> torch.Tensor:
        total = torch.zeros((), device=losses[0].device, dtype=losses[0].dtype)
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_sigma[i])
            total = total + precision * loss + self.log_sigma[i]
        return total

    def get_weights(self) -> List[float]:
        return torch.exp(-self.log_sigma).detach().cpu().tolist()


def build_loss_fn(
    config,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[FocalLoss, nn.SmoothL1Loss, nn.MSELoss, UncertaintyWeightedLoss]:
    """Return classification, localization, score losses, and uncertainty combiner."""
    w = class_weights
    if w is not None:
        w = w.to(dtype=torch.float32)
    focal = FocalLoss(gamma=config.focal_gamma, weight=w, label_smoothing=0.1)
    loc = nn.SmoothL1Loss(reduction="mean")
    score = nn.MSELoss(reduction="mean")
    # We intentionally weight only the real supervised objectives:
    # classification + ordinal malignancy score. The attention-entropy auxiliary term
    # is unstable on this dataset and can dominate optimization.
    weighter = UncertaintyWeightedLoss(num_tasks=2)
    return focal, loc, score, weighter


def attention_consistency_loss(attn_weights: torch.Tensor) -> torch.Tensor:
    """
    Auxiliary loss when no bounding boxes exist: encourage sharp, low-entropy maps.

    Uses average attention over heads and minimizes entropy so the model assigns
    mass to a compact region (proxy for lesion salience).
    """
    if attn_weights.dim() == 4:
        p = attn_weights.float().mean(dim=1)
    else:
        p = attn_weights.float()
    p = p.reshape(p.shape[0], -1)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ent = -(p * (p + 1e-8).log()).sum(dim=-1).mean()
    return ent

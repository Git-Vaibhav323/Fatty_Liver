"""Full evaluation: classification, localization proxies, and risk score metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List
from collections import Counter

_ER = Path(__file__).resolve().parent
if str(_ER) not in sys.path:
    sys.path.insert(0, str(_ER))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from data.dataset import get_loaders
from models.hamil_net import HAMILNet
from utils import load_checkpoint, set_seed


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def evaluate_full(
    model: HAMILNet,
    test_loader: DataLoader,
    config: Config,
) -> Dict[str, Any]:
    """Run all metrics and save plots under ``config.results_dir``."""
    set_seed(config.seed)
    results_root = Path(config.results_dir)
    _ensure_dir(results_root)
    attn_dir = results_root / "attention_maps"
    _ensure_dir(attn_dir)

    model.eval()
    device = config.device

    all_y: List[int] = []
    all_pred: List[int] = []
    all_prob: List[np.ndarray] = []
    all_score_pred: List[float] = []
    all_score_true: List[float] = []
    sample_count = 0

    for batch in tqdm(test_loader, desc="eval"):
        full_img = batch["full_image"].to(device)
        lesion = batch["lesion_crop"].to(device)
        labels = batch["label"].cpu().numpy().tolist()

        out = model(full_img, lesion)
        logits = out["classification"]
        probs = F.softmax(logits, dim=1).cpu().numpy()
        pred = logits.argmax(dim=1).cpu().numpy()
        scores = out["malignancy_score"].squeeze(1).cpu().numpy()

        bsz = len(labels)
        for i in range(bsz):
            all_y.append(int(labels[i]))
            all_pred.append(int(pred[i]))
            all_prob.append(probs[i])
            all_score_pred.append(float(scores[i]))
            all_score_true.append(float(labels[i]) / 2.0)
            if sample_count < 10:
                _save_attention_overlay(
                    batch["img_path"][i],
                    out["attn_weights"][i : i + 1],
                    attn_dir / f"sample_{sample_count}.png",
                )
                sample_count += 1

    y = np.array(all_y)
    pred = np.array(all_pred)
    prob = np.vstack(all_prob)
    score_pred = np.array(all_score_pred)
    score_true = np.array(all_score_true)

    acc = float(accuracy_score(y, pred))
    acc_macro = float(np.mean(y == pred))
    f1_macro = float(f1_score(y, pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y, pred, average="weighted", zero_division=0))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, average=None, labels=[0, 1, 2], zero_division=0
    )

    y_oh = label_binarize(y, classes=[0, 1, 2])
    try:
        auc_macro = float(roc_auc_score(y_oh, prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc_macro = 0.0

    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    _plot_confusion(cm, results_root / "confusion_matrix.png")

    _plot_roc(y_oh, prob, results_root / "roc_curves.png")

    mae = float(np.mean(np.abs(score_pred - score_true)))
    rmse = float(np.sqrt(np.mean((score_pred - score_true) ** 2)))
    ss_res = float(np.sum((score_true - score_pred) ** 2))
    ss_tot = float(np.sum((score_true - np.mean(score_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    _plot_score_scatter(score_true, score_pred, results_root / "score_scatter.png")
    _plot_score_by_class(y, score_pred, results_root / "score_distribution.png")

    mean_iou = None

    report = {
        "accuracy": acc,
        "accuracy_macro_reported": acc_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "auc_ovr_macro": auc_macro,
        "precision_per_class": prec.tolist(),
        "recall_per_class": rec.tolist(),
        "f1_per_class": f1.tolist(),
        "confusion_matrix": cm.tolist(),
        "score_mae": mae,
        "score_rmse": rmse,
        "score_r2": r2,
        "mean_iou_when_bbox": mean_iou,
        "classification_report": classification_report(
            y,
            pred,
            labels=[0, 1, 2],
            target_names=["Normal", "Benign", "Malignant"],
            zero_division=0,
        ),
    }

    with (results_root / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    table_lines = [
        "HAMIL-Net Evaluation Summary",
        "=" * 60,
        f"Accuracy:           {acc:.4f}",
        f"F1 (macro):         {f1_macro:.4f}",
        f"F1 (weighted):      {f1_weighted:.4f}",
        f"AUC-ROC (OvR/macro): {auc_macro:.4f}",
        f"Score MAE:          {mae:.4f}",
        f"Score RMSE:         {rmse:.4f}",
        f"Score R²:           {r2:.4f}",
    ]
    if mean_iou is not None:
        table_lines.append(f"Mean IoU (bbox subset): {mean_iou:.4f}")
    text = "\n".join(table_lines) + "\n\n" + report["classification_report"]
    pred_dist = Counter(all_pred)
    true_dist = Counter(all_y)
    print(f"Prediction distribution: {dict(pred_dist)}")
    print(f"True label distribution: {dict(true_dist)}")
    for cls in [0, 1, 2]:
        if pred_dist.get(cls, 0) == 0:
            print(f"WARNING: Model NEVER predicted class {cls}!")
    (results_root / "metrics_table.txt").write_text(text, encoding="utf-8")
    print(text)
    return report


def _plot_confusion(cm: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0, 1, 2], yticklabels=[0, 1, 2])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_roc(y_oh: np.ndarray, prob: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(7, 6))
    n_classes = y_oh.shape[1]
    for c in range(n_classes):
        if y_oh[:, c].sum() < 1:
            continue
        fpr, tpr, _ = roc_curve(y_oh[:, c], prob[:, c])
        plt.plot(fpr, tpr, label=f"class {c}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.title("ROC (one-vs-rest)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_score_scatter(true: np.ndarray, pred: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.scatter(true, pred, alpha=0.4, s=12)
    plt.xlabel("Soft target (from class)")
    plt.ylabel("Predicted malignancy score")
    plt.title("Malignancy score")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_score_by_class(y: np.ndarray, score: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(7, 5))
    for c in [0, 1, 2]:
        m = y == c
        if m.any():
            plt.hist(score[m], bins=20, alpha=0.45, label=f"class {c}")
    plt.legend()
    plt.xlabel("Predicted score")
    plt.title("Score distribution by true class")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _save_attention_overlay(img_path_str: str, attn_weights: torch.Tensor, out_path: Path) -> None:
    """Save a simple visualization of cross-attention averages."""
    aw = attn_weights.detach().float().cpu()
    if aw.dim() == 3:
        heat = aw.mean(dim=0).numpy()
    elif aw.dim() == 4:
        heat = aw.mean(dim=1).mean(dim=0).numpy()
    else:
        heat = aw.numpy()
    heat = np.nan_to_num(heat, nan=0.0)
    plt.figure(figsize=(4, 4))
    sns.heatmap(heat, cmap="viridis", square=True, cbar=True)
    plt.title(Path(img_path_str).name[:40])
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main() -> None:
    config = Config()
    set_seed(config.seed)
    _, _, test_loader, _ = get_loaders(config)
    model = HAMILNet(config).to(config.device)
    ckpt = Path(config.checkpoint_dir) / "hamil_net_best.pt"
    if ckpt.is_file():
        load_checkpoint(ckpt, model, optimizer=None)
        print(f"Loaded weights from {ckpt}")
    else:
        print("Warning: no checkpoint found; evaluating randomly initialized model.")
    evaluate_full(model, test_loader, config)


if __name__ == "__main__":
    main()

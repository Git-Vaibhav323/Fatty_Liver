## Fatty Liver (Ultrasound) — HAMIL‑Net + Baselines

This repository trains **HAMIL‑Net** (dual‑branch EfficientNet‑B4 + cross‑attention + light transformer neck) for **3‑class liver ultrasound classification**:
**Normal (0), Benign (1), Malignant (2)**.

It also includes baseline models (EfficientNet‑B4, ResNet50, DenseNet121, ViT‑B/16, late‑fusion CNN).

### What’s inside
- **`hamil_net/`**: full training pipeline (data, aug, models, losses, train/eval, Grad‑CAM viz)
- **Predefined split**: uses `dataset/train/` and `dataset/test/` folders. Validation is carved from train (stratified).
- **Stability fixes** (Windows):
  - mixed precision guarded (disabled on CPU)
  - backbone warmup + optimizer rebuild on unfreeze
  - attention entropy auxiliary scaled down
  - sampler sanity prints and collapse diagnostics

---

## Dataset layout (required)
Put your Kaggle dataset under a `dataset/` folder like this:

```
dataset/
  train/
    Normal/
    Benign/
    Malignant/
  test/
    Normal/
    Benign/
    Malignant/
```

Images can be `jpg/png/webp/tif/...` — the loader reads them as RGB.

---

## Setup
From the repo root:

```bash
cd hamil_net
pip install -r requirements.txt
```

---

## Train HAMIL‑Net
From `hamil_net/`:

```bash
python train.py --data_root ../dataset
```

Key behaviors:
- **Phase 1 (epochs 1–5)**: backbone frozen (train new layers only)
- **Phase 2 (epoch 6+)**: backbone unfrozen; **optimizer/scheduler rebuilt** automatically
- **Sampler**: WeightedRandomSampler prints effective sampling mass per class:
  - `Sampler mass Normal: ...`
  - `Sampler mass Benign: ...`
  - `Sampler mass Malignant: ...`
- **Loss logging**:
  - `cls=... loc=... score=... total=...`
  - `loc` is scaled by `0.001` and is not a primary objective
- **Collapse detection**:
  - `Val pred dist: {...}`
  - warns if any class is never predicted

Checkpoints:
- Best model saved to **`hamil_net/checkpoints/hamil_net_best.pt`**
- Training deletes old `hamil_net_best.pt` at startup (forces clean retrain when code changes)

---

## Evaluate
From `hamil_net/`:

```bash
python evaluate.py
```

Outputs:
- prints accuracy/F1/AUC summary
- prints **prediction distribution** and warns on collapse
- writes plots + metrics under `hamil_net/results/`

---

## Grad‑CAM / qualitative visualizations
From `hamil_net/`:

```bash
python gradcam_viz.py --data_root ../dataset --checkpoint checkpoints/hamil_net_best.pt --num_samples 10 --save_dir results/gradcam/
```

This saves `sample_###.png` panels (input + Grad‑CAM++ + cross‑attention heatmap).

---

## Troubleshooting (high‑signal)
- **Training “stops” with exit code `3221225477`**: this is a Windows native access violation.
  - try `--no_amp`, reduce batch size, or run `--cpu` to confirm it’s not a Python exception.
- **Model collapse**: if you see `Val pred dist: {0: 89}` (or any single class), paste epochs 1–3 logs.

---

## Baselines
From `hamil_net/`:

```bash
python train_baseline.py --data_root ../dataset --model efficientnet_b4
```

Available baseline model names live under `hamil_net/models/baselines/`.

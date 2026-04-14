"""Global hyperparameters and paths for HAMIL-Net training and evaluation."""

from dataclasses import dataclass, field
from pathlib import Path

import torch


def _default_data_root() -> str:
    """Default: ``../dataset`` relative to ``hamil_net/`` (repo ``dataset/`` folder)."""
    here = Path(__file__).resolve().parent
    sibling = here.parent / "dataset"
    if sibling.is_dir():
        return str(sibling)
    return str((here / "../dataset").resolve())


@dataclass
class Config:
    """Training, data, and model configuration for liver ultrasound experiments."""

    # ── Paths (use pathlib in code; strings here for dataclass simplicity) ──
    data_root: str = field(default_factory=_default_data_root)
    checkpoint_dir: str = "checkpoints/"
    results_dir: str = "results/"
    log_dir: str = "logs/"

    # ── Data ──
    img_size: int = 224
    lesion_size: int = 112
    img_channels: int = 3
    num_classes: int = 3
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    # If True and ``<data_root>/train`` and ``<data_root>/test`` exist with class
    # subfolders, use official test set; hold out ``val_holdout_fraction`` of train for val.
    use_predefined_train_test_folders: bool = True
    # Fraction of ``train/`` images used for validation (stratified, image-level).
    val_holdout_fraction: float = 0.15

    # ── Training ──
    batch_size: int = 16
    epochs: int = 100
    lr: float = 1e-4
    backbone_lr_multiplier: float = 0.01
    weight_decay: float = 1e-2
    patience: int = 20
    grad_clip: float = 1.0
    num_workers: int = 0
    use_amp: bool = True
    # Gradient accumulation (effective batch = batch_size * accumulation_steps)
    accumulation_steps: int = 4
    # Freeze pretrained backbone for first N epochs (1..N), then unfreeze.
    freeze_backbone_epochs: int = 5
    # Verbose per-step prints inside train_one_epoch (disable after pipeline is stable).
    debug_train_loop: bool = True

    # ── Model ──
    embed_dim: int = 512
    num_attention_heads: int = 8
    num_swin_blocks: int = 2
    dropout: float = 0.5

    # ── Augmentation ──
    use_mixup: bool = True
    mixup_alpha: float = 0.4
    use_cutmix: bool = True
    cutmix_alpha: float = 1.0

    # ── Loss ──
    focal_gamma: float = 2.0
    use_uncertainty_weighting: bool = True

    # ── Device ──
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self) -> None:
        for d in [self.checkpoint_dir, self.results_dir, self.log_dir]:
            Path(d).mkdir(parents=True, exist_ok=True)
        if self.device == "cpu":
            self.use_amp = False

    @property
    def data_root_path(self) -> Path:
        return Path(self.data_root)


def get_config() -> Config:
    return Config()

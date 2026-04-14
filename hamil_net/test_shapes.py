"""Quick tensor-shape sanity check for HAMIL-Net (run before long training)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from config import Config
from models.hamil_net import HAMILNet


def test_forward_pass() -> None:
    config = Config()
    model = HAMILNet(config)
    model.eval()
    b = 2
    full_img = torch.randn(b, 3, 224, 224)
    lesion = torch.randn(b, 3, 224, 224)
    with torch.no_grad():
        outputs = model(full_img, lesion)

    assert outputs["classification"].shape == (b, 3), (
        f"Expected ({b},3), got {tuple(outputs['classification'].shape)}"
    )
    assert outputs["localization"].shape == (b, 4), (
        f"Expected ({b},4), got {tuple(outputs['localization'].shape)}"
    )
    assert outputs["malignancy_score"].shape == (b, 1), (
        f"Expected ({b},1), got {tuple(outputs['malignancy_score'].shape)}"
    )
    aw = outputs["attn_weights"]
    assert aw.dim() in (3, 4), f"Unexpected attention rank: {aw.dim()}"

    print("All shape assertions passed")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Classification: {outputs['classification'].shape}")
    print(f"Localization:   {outputs['localization'].shape}")
    print(f"Score:          {outputs['malignancy_score'].shape}")
    print(f"Attn weights:   {tuple(outputs['attn_weights'].shape)}")


if __name__ == "__main__":
    test_forward_pass()

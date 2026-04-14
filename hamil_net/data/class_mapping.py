"""Map raw folder or annotation labels to Normal / Benign / Malignant indices."""

from __future__ import annotations

# Handles the fact that exact label names may vary until dataset inspection.

LABEL_VARIANTS = {
    # Normal liver
    "normal": 0,
    "healthy": 0,
    "no_lesion": 0,
    "none": 0,
    # Benign lesions
    "benign": 1,
    "cyst": 1,
    "hemangioma": 1,
    "hmg": 1,
    "hmg_cyst": 1,
    # Malignant lesions
    "malignant": 2,
    "hcc": 2,
    "metastasis": 2,
    "mlc": 2,
    "cancer": 2,
    "hepatocellular": 2,
    "carcinoma": 2,
}

CLASS_NAMES = {0: "Normal", 1: "Benign", 2: "Malignant"}


def map_label(raw_label: str) -> int:
    """Map any raw folder or annotation label string to class id 0, 1, or 2."""
    key = raw_label.lower().strip().replace(" ", "_").replace("-", "_")
    for variant, class_id in LABEL_VARIANTS.items():
        if variant in key:
            return class_id
    raise ValueError(f"Unknown label: '{raw_label}'. Add it to LABEL_VARIANTS.")

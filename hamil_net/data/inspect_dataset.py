#!/usr/bin/env python3
"""
Walk a liver ultrasound dataset tree, summarize structure, and write a report.

Run this before training so loaders and label maps match the on-disk layout.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Set, Tuple

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _iter_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return
    for p in root.rglob("*"):
        if p.is_file():
            yield p


def _count_by_folder(root: Path) -> Tuple[Dict[str, int], Counter]:
    folder_counts: Dict[str, int] = {}
    ext_counter: Counter = Counter()
    for p in _iter_files(root):
        rel = p.relative_to(root)
        parent = str(rel.parent) if rel.parent != Path(".") else "."
        folder_counts[parent] = folder_counts.get(parent, 0) + 1
        ext_counter[p.suffix.lower()] += 1
    return folder_counts, ext_counter


def _load_json_sample(path: Path) -> Any:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def _print_json_structure(obj: Any, depth: int = 0, max_depth: int = 4) -> List[str]:
    lines: List[str] = []
    indent = "  " * depth
    if depth > max_depth:
        lines.append(f"{indent}...")
        return lines
    if isinstance(obj, dict):
        lines.append(f"{indent}dict keys: {list(obj.keys())[:50]}")
        for k, v in list(obj.items())[:3]:
            lines.append(f"{indent}  [{k}]:")
            lines.extend(_print_json_structure(v, depth + 2, max_depth))
    elif isinstance(obj, list):
        lines.append(f"{indent}list len={len(obj)}")
        if len(obj) > 0:
            lines.extend(_print_json_structure(obj[0], depth + 1, max_depth))
    else:
        lines.append(f"{indent}{type(obj).__name__}: {str(obj)[:200]}")
    return lines


def _csv_preview(path: Path, max_rows: int = 3) -> List[str]:
    lines: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        rows = []
        for i, row in enumerate(reader):
            rows.append(row)
            if i >= max_rows:
                break
    if not rows:
        return ["(empty csv)"]
    lines.append(f"columns ({len(rows[0])}): {rows[0]}")
    for r in rows[1 : max_rows + 1]:
        lines.append(f"row: {r}")
    return lines


def _image_shape_sample(path: Path, max_samples: int = 5) -> List[str]:
    lines: List[str] = []
    count = 0
    for p in sorted(_iter_files(path)):
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
                mode = im.mode
                ch = len(im.getbands())
                lines.append(f"{p.name}: size=({h},{w}) mode={mode} channels={ch}")
        except OSError as e:
            lines.append(f"{p.name}: ERROR {e}")
        count += 1
        if count >= max_samples:
            break
    if count == 0:
        lines.append("No image files sampled under this root.")
    return lines


def _count_images_per_class_folder(root: Path) -> Dict[str, int]:
    """If images live in class-named subfolders, count images per folder name."""
    counts: Dict[str, int] = defaultdict(int)
    for p in _iter_files(root):
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            rel = p.relative_to(root)
            top = rel.parts[0] if rel.parts else "."
        except ValueError:
            top = "."
        counts[top] += 1
    return dict(counts)


def run_inspection(root: Path, report_path: Path) -> str:
    lines: List[str] = []
    lines.append("HAMIL-Net Dataset Inspection Report")
    lines.append("=" * 72)
    lines.append(f"Root: {root.resolve()}")
    lines.append("")

    if not root.exists():
        lines.append("ERROR: Root path does not exist. Create it or set Config.data_root.")
        text = "\n".join(lines)
        report_path.write_text(text, encoding="utf-8")
        return text

    folder_counts, ext_counter = _count_by_folder(root)
    lines.append("--- Folder names and file counts ---")
    for folder in sorted(folder_counts.keys()):
        lines.append(f"  {folder}: {folder_counts[folder]} files")
    lines.append("")

    lines.append("--- Unique file extensions ---")
    for ext, c in sorted(ext_counter.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"  {ext or '(no ext)'}: {c}")
    lines.append("")

    json_files = [p for p in _iter_files(root) if p.suffix.lower() == ".json"]
    if json_files:
        sample = json_files[0]
        lines.append(f"--- JSON sample (first file): {sample} ---")
        try:
            data = _load_json_sample(sample)
            lines.extend(_print_json_structure(data))
        except Exception as e:
            lines.append(f"Failed to load JSON: {e}")
        lines.append("")

    csv_files = [p for p in _iter_files(root) if p.suffix.lower() == ".csv"]
    if csv_files:
        sample_csv = csv_files[0]
        lines.append(f"--- CSV sample: {sample_csv} ---")
        try:
            lines.extend(_csv_preview(sample_csv))
        except Exception as e:
            lines.append(f"Failed to read CSV: {e}")
        lines.append("")

    xml_files = [p for p in _iter_files(root) if p.suffix.lower() == ".xml"]
    if xml_files:
        sample_xml = xml_files[0]
        lines.append(f"--- XML sample (root tag): {sample_xml} ---")
        try:
            tree = ET.parse(sample_xml)
            r = tree.getroot()
            lines.append(f"  tag={r.tag}, attrib={dict(r.attrib)}")
            for child in list(r)[:5]:
                lines.append(f"    child tag={child.tag}, attrib={dict(child.attrib)}")
        except Exception as e:
            lines.append(f"Failed to parse XML: {e}")
        lines.append("")

    lines.append("--- Image counts by top-level folder (proxy for class folders) ---")
    per_class = _count_images_per_class_folder(root)
    for k in sorted(per_class.keys()):
        lines.append(f"  {k}: {per_class[k]} images")
    lines.append("")

    lines.append("--- Sample image shapes (up to 5) ---")
    lines.extend(_image_shape_sample(root))
    lines.append("")
    lines.append("End of report.")

    text = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect liver ultrasound dataset tree.")
    parser.add_argument(
        "--root",
        type=str,
        default="dataset",
        help="Dataset root directory (default: dataset/)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Output report path (default: <this_dir>/dataset_report.txt)",
    )
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "dataset_report.txt"
    text = run_inspection(root, out)
    print(text)
    print(f"\nWrote report to: {out.resolve()}")


if __name__ == "__main__":
    main()

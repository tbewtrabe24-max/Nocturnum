"""scripts/audit_detection_labels.py
CLI script to audit bounding boxes, check class distributions, detect duplicates, and generate visual annotation samples.
Saves:
  - data/derived/detection/csgo_label_audit.csv
  - data/derived/detection/valorant_label_audit.csv
  - reports/figs/week3/csgo_sample_01.png ... csgo_sample_10.png
  - reports/figs/week3/valorant_sample_01.png ... valorant_sample_10.png
"""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.detection_data import (
    audit_dataset_labels,
    detect_dataset_duplicates,
    render_annotation_preview,
)


def select_diverse_samples(manifest_df: pd.DataFrame, min_samples: int = 10) -> list[pd.Series]:
    """Select a diverse subset of images across splits and class counts."""
    selected = []
    non_empty = manifest_df[manifest_df["object_count"] > 0]
    
    for split in ["train", "valid", "test", "val"]:
        sub = non_empty[non_empty["split"] == split]
        if len(sub) > 0:
            for _, r in sub.head(4).iterrows():
                if len(selected) < min_samples:
                    selected.append(r)

    for _, r in non_empty.iterrows():
        if len(selected) >= min_samples:
            break
        if not any(r["image_path"] == s["image_path"] for s in selected):
            selected.append(r)

    return selected[:min_samples]


def main() -> None:
    print("=" * 75)
    print("Nocturnum Week 3 Part 2: Annotation Audit, Duplicate Detection & Previews")
    print("=" * 75)

    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    figs_dir = _REPO_ROOT / "reports" / "figs" / "week3"
    figs_dir.mkdir(parents=True, exist_ok=True)

    cfg_dir = _REPO_ROOT / "configs" / "datasets"
    with (cfg_dir / "csgo.yaml").open("r", encoding="utf-8") as f:
        csgo_cfg = yaml.safe_load(f)
    csgo_classes = {int(k): str(v) for k, v in csgo_cfg["names"].items()}

    with (cfg_dir / "valorant.yaml").open("r", encoding="utf-8") as f:
        val_cfg = yaml.safe_load(f)
    val_classes = {int(k): str(v) for k, v in val_cfg["names"].items()}

    # -------------------------------------------------------------
    # 1. CS:GO Label Audit
    # -------------------------------------------------------------
    csgo_manifest_path = det_dir / "csgo_image_manifest.csv"
    csgo_manifest = pd.read_csv(csgo_manifest_path)
    print(f"\n[1/2] Auditing CS:GO Annotations ({len(csgo_manifest)} images)...")

    # Map cleaned split status from path lists
    csgo_val_paths = set(line.strip() for line in (det_dir / "csgo_val.txt").read_text(encoding="utf-8").splitlines() if line.strip())
    csgo_test_paths = set(line.strip() for line in (det_dir / "csgo_test.txt").read_text(encoding="utf-8").splitlines() if line.strip())
    csgo_train_paths = set(line.strip() for line in (det_dir / "csgo_train.txt").read_text(encoding="utf-8").splitlines() if line.strip())

    csgo_cleaned_manifest = csgo_manifest[
        csgo_manifest["image_path"].isin(csgo_train_paths | csgo_val_paths | csgo_test_paths)
    ].copy()

    csgo_audit_df = audit_dataset_labels(csgo_cleaned_manifest, csgo_classes)
    csgo_audit_csv = det_dir / "csgo_label_audit.csv"
    csgo_audit_df.to_csv(csgo_audit_csv, index=False)
    print(f" -> Saved CS:GO label audit ({len(csgo_audit_df)} records across {len(csgo_cleaned_manifest)} cleaned images): {csgo_audit_csv}")

    # CS:GO Duplicates on Cleaned Split
    print(" -> Checking CS:GO image duplicates and split leakage on cleaned splits...")
    csgo_dup_stats = detect_dataset_duplicates(csgo_cleaned_manifest, threshold=2)
    print(f"  Exact duplicate groups (MD5):        {csgo_dup_stats['exact_duplicate_groups']}")
    print(f"  Exact duplicates crossing splits:    {csgo_dup_stats['exact_cross_split_groups']}")
    print(f"  Near-duplicate pairs (dHash <= 2):   within-split={csgo_dup_stats['within_split_near_duplicates']}, cross-split={csgo_dup_stats['cross_split_near_duplicates']}")

    # Render CS:GO preview images
    print(" -> Generating visual preview figures for CS:GO...")
    csgo_samples = select_diverse_samples(csgo_cleaned_manifest, min_samples=10)
    for idx, sample in enumerate(csgo_samples, start=1):
        out_fig = figs_dir / f"csgo_sample_{idx:02d}.png"
        render_annotation_preview(sample["image_path"], sample["annotation_path"], csgo_classes, out_fig)
    print(f" -> Generated {len(csgo_samples)} preview images in: {figs_dir}")

    # -------------------------------------------------------------
    # 2. Valorant Label Audit
    # -------------------------------------------------------------
    val_manifest_path = det_dir / "valorant_image_manifest.csv"
    val_manifest = pd.read_csv(val_manifest_path)
    print(f"\n[2/2] Auditing Valorant Annotations ({len(val_manifest)} images)...")

    val_audit_df = audit_dataset_labels(val_manifest, val_classes)
    val_audit_csv = det_dir / "valorant_label_audit.csv"
    val_audit_df.to_csv(val_audit_csv, index=False)
    print(f" -> Saved Valorant label audit ({len(val_audit_df)} records across {len(val_manifest)} cleaned images): {val_audit_csv}")

    # Valorant Duplicates on Cleaned Split
    print(" -> Checking Valorant image duplicates and split leakage on cleaned splits...")
    val_dup_stats = detect_dataset_duplicates(val_manifest, threshold=2)
    print(f"  Exact duplicate groups (MD5):        {val_dup_stats['exact_duplicate_groups']}")
    print(f"  Exact duplicates crossing splits:    {val_dup_stats['exact_cross_split_groups']}")
    print(f"  Near-duplicate pairs (dHash <= 2):   within-split={val_dup_stats['within_split_near_duplicates']}, cross-split={val_dup_stats['cross_split_near_duplicates']}")

    # Render Valorant preview images
    print(" -> Generating visual preview figures for Valorant...")
    val_palette = {
        0: (0, 255, 255),    # Yellow: crosshair
        1: (0, 0, 255),      # Red: enemy
        2: (0, 255, 0),      # Green: enemyhead
        3: (255, 255, 0),    # Cyan: teammate
    }
    val_samples = select_diverse_samples(val_manifest, min_samples=10)
    for idx, sample in enumerate(val_samples, start=1):
        out_fig = figs_dir / f"valorant_sample_{idx:02d}.png"
        render_annotation_preview(sample["image_path"], sample["annotation_path"], val_classes, out_fig, color_palette=val_palette)
    print(f" -> Generated {len(val_samples)} preview images in: {figs_dir}")

    print("\n" + "=" * 75)
    print("Annotation audit and preview generation completed successfully.")
    print("=" * 75)


if __name__ == "__main__":
    main()

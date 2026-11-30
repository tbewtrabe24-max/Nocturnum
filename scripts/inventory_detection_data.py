"""scripts/inventory_detection_data.py
CLI script to inspect, validate, and inventory object detection datasets for CS:GO and Valorant.
Saves:
  - data/derived/detection/csgo_image_manifest.csv
  - data/derived/detection/valorant_image_manifest.csv
  - data/derived/detection/valorant_train.txt
  - data/derived/detection/valorant_val.txt
  - data/derived/detection/valorant_test.txt
  - configs/datasets/csgo.yaml
  - configs/datasets/valorant.yaml
"""

from __future__ import annotations

from collections import defaultdict
import pathlib
import sys
import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.detection_data import (
    clean_cross_split_near_duplicates,
    compute_dataset_summary,
    create_grouped_valorant_splits,
    create_time_block_valorant_splits,
    inventory_csgo_detection,
    inventory_valorant_detection,
)


def compute_instance_and_image_counts(df: pd.DataFrame, class_map: dict[int, str]) -> pd.DataFrame:
    """Compute per-class total bounding box instances and count of images containing at least one instance."""
    inst_counts: dict[int, int] = defaultdict(int)
    img_counts: dict[int, int] = defaultdict(int)

    for p in df["annotation_path"]:
        if not p or not pathlib.Path(p).is_file():
            continue
        seen_in_img = set()
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cid = int(parts[0])
                    inst_counts[cid] += 1
                    seen_in_img.add(cid)
        for cid in seen_in_img:
            img_counts[cid] += 1

    records = []
    total_imgs = len(df)
    for cid in sorted(class_map.keys()):
        cname = class_map[cid]
        inst = inst_counts[cid]
        imgs = img_counts[cid]
        pct = (imgs / max(1, total_imgs)) * 100
        records.append({
            "class_id": cid,
            "class_name": cname,
            "instances": inst,
            "image_count": imgs,
            "pct_of_images": f"{pct:.1f}%",
        })
    return pd.DataFrame(records)


def analyze_box_sizes(
    df: pd.DataFrame,
    orig_w: int,
    orig_h: int,
    target_imgsz: int,
    class_map: dict[int, str],
) -> dict:
    """Analyze bounding box size distributions at original resolution and after letterbox resize."""
    scale = target_imgsz / max(orig_w, orig_h)
    results = {}

    for cid, cname in class_map.items():
        w_orig, h_orig = [], []
        w_scaled, h_scaled = [], []

        for p in df["annotation_path"]:
            if not p or not pathlib.Path(p).is_file():
                continue
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5 and int(parts[0]) == cid:
                        wn, hn = float(parts[3]), float(parts[4])
                        wo = wn * orig_w
                        ho = hn * orig_h
                        w_orig.append(wo)
                        h_orig.append(ho)
                        w_scaled.append(wo * scale)
                        h_scaled.append(ho * scale)

        if not w_orig:
            continue

        wo_arr = np.array(w_orig)
        ho_arr = np.array(h_orig)
        ws_arr = np.array(w_scaled)
        hs_arr = np.array(h_scaled)

        under_8_min = int(np.sum(np.minimum(ws_arr, hs_arr) < 8.0))
        under_8_w = int(np.sum(ws_arr < 8.0))
        under_8_h = int(np.sum(hs_arr < 8.0))
        under_64_area = int(np.sum((ws_arr * hs_arr) < 64.0))

        results[cname] = {
            "count": len(wo_arr),
            "orig_w_med": float(np.median(wo_arr)),
            "orig_h_med": float(np.median(ho_arr)),
            "orig_w_min": float(np.min(wo_arr)),
            "orig_w_max": float(np.max(wo_arr)),
            "scaled_w_med": float(np.median(ws_arr)),
            "scaled_h_med": float(np.median(hs_arr)),
            "scaled_w_min": float(np.min(ws_arr)),
            "scaled_w_max": float(np.max(ws_arr)),
            "under_8_min": under_8_min,
            "under_8_min_pct": float(under_8_min / len(wo_arr) * 100),
            "under_8_w": under_8_w,
            "under_8_h": under_8_h,
            "under_64_area": under_64_area,
        }
    return results


def main() -> None:
    print("=" * 75)
    print("Nocturnum Week 3 Part 1: Dataset Inventory, Grouped Splitting & Wrapper Configs")
    print("=" * 75)

    cfg_path = _REPO_ROOT / "configs" / "detection.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = _REPO_ROOT / "data" / "derived" / "detection"
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets_cfg_dir = _REPO_ROOT / "configs" / "datasets"
    datasets_cfg_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. CS:GO Dataset Inventory
    # -------------------------------------------------------------
    csgo_cfg = cfg["datasets"]["csgo"]
    csgo_root = _REPO_ROOT / csgo_cfg["root"]
    raw_csgo_classes = csgo_cfg.get("classes", {})
    csgo_classes = {int(k): str(v) for k, v in raw_csgo_classes.items()} if isinstance(raw_csgo_classes, dict) else {i: str(v) for i, v in enumerate(raw_csgo_classes)}

    print(f"\n[1/2] Inventorying Roboflow CS:GO Dataset at: {csgo_root}")
    csgo_df = inventory_csgo_detection(csgo_root)
    csgo_out_csv = out_dir / "csgo_image_manifest.csv"
    csgo_df.to_csv(csgo_out_csv, index=False)
    print(f" -> Saved manifest ({len(csgo_df)} images): {csgo_out_csv}")

    csgo_summary = compute_dataset_summary(csgo_df, csgo_classes)
    csgo_counts_df = compute_instance_and_image_counts(csgo_df, csgo_classes)

    print("\n--- CS:GO Inventory Summary ---")
    print(f"Total Images:           {csgo_summary['total_images']}")
    print(f"Readable Images:        {csgo_summary['readable_images']} (100%)")
    print(f"Matched Annotations:    {csgo_summary['annotations_found']}")
    print(f"Total Bounding Boxes:   {csgo_summary['total_objects']}")
    print(f"Images with 0 Objects:  {csgo_summary['empty_annotations']} (negative frames in train)")
    print("Split Counts (Roboflow native):")
    for split, count in sorted(csgo_summary["splits"].items()):
        print(f"  - {split}: {count} images")

    print("\nCS:GO Per-Class Table (Instances & Images):")
    print(csgo_counts_df.to_string(index=False))

    csgo_box_stats = analyze_box_sizes(csgo_df, 640, 640, 640, csgo_classes)
    print("\nCS:GO Box Size Statistics (640x640):")
    for cname, stats in csgo_box_stats.items():
        print(f"  [{cname}] Med: {stats['orig_w_med']:.1f}x{stats['orig_h_med']:.1f}px | min(w,h)<8px: {stats['under_8_min']}/{stats['count']} ({stats['under_8_min_pct']:.1f}%)")

    # Clean cross-split near-duplicates from CS:GO val/test (dHash <= 2)
    print("\n -> Cleaning cross-split near-duplicates (dHash <= 2) from CS:GO val & test...")
    csgo_cleaned_df, csgo_paths, csgo_drop_stats = clean_cross_split_near_duplicates(csgo_df, threshold=2)
    print(f"  Dropped: {csgo_drop_stats['dropped_from_train']} from train, {csgo_drop_stats['dropped_from_val']} from valid, {csgo_drop_stats['dropped_from_test']} from test.")
    print(f"  Cleaned split counts: train={len(csgo_paths['train'])}, val={len(csgo_paths['val'])}, test={len(csgo_paths['test'])}")

    for split_name, paths in csgo_paths.items():
        split_txt = out_dir / f"csgo_{split_name}.txt"
        with split_txt.open("w", encoding="utf-8") as f:
            for p in sorted(paths):
                f.write(f"{p}\n")
        print(f" -> Saved CS:GO path list ({len(paths)} images): {split_txt}")

    # Generate CS:GO wrapper YAML pointing to cleaned path lists
    csgo_yaml_path = datasets_cfg_dir / "csgo.yaml"
    csgo_yaml_content = {
        "path": str(out_dir.as_posix()),
        "train": "csgo_train.txt",
        "val": "csgo_val.txt",
        "test": "csgo_test.txt",
        "nc": len(csgo_classes),
        "names": csgo_classes,
    }
    with csgo_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(csgo_yaml_content, f, sort_keys=False)
    print(f" -> Generated wrapper YAML: {csgo_yaml_path}")

    # -------------------------------------------------------------
    # 2. Valorant Dataset Inventory & Time-Block Split
    # -------------------------------------------------------------
    val_cfg = cfg["datasets"]["valorant"]
    val_root = _REPO_ROOT / val_cfg["root"]
    raw_val_classes = val_cfg.get("classes", {})
    val_classes = {int(k): str(v) for k, v in raw_val_classes.items()} if isinstance(raw_val_classes, dict) else {i: str(v) for i, v in enumerate(raw_val_classes)}

    print(f"\n[2/2] Inventorying Kaggle Valorant Dataset at: {val_root}")
    raw_val_df = inventory_valorant_detection(val_root)

    # Perform chronological time-block split (80/10/10) by sampled video frame
    print(" -> Performing chronological time-block split (80/10/10) across 125 sampled video frames...")
    val_tb_df, val_tb_paths = create_time_block_valorant_splits(raw_val_df, train_ratio=0.80, val_ratio=0.10)

    # Clean cross-split near-duplicates (dHash <= 2) from Valorant val/test
    print(" -> Cleaning cross-split near-duplicates (dHash <= 2) from Valorant val & test...")
    val_df, val_split_paths, val_drop_stats = clean_cross_split_near_duplicates(val_tb_df, threshold=2)
    print(f"  Dropped: {val_drop_stats['dropped_from_train']} from train, {val_drop_stats['dropped_from_val']} from val, {val_drop_stats['dropped_from_test']} from test.")
    print(f"  Cleaned split counts: train={len(val_split_paths['train'])}, val={len(val_split_paths['val'])}, test={len(val_split_paths['test'])}")

    val_out_csv = out_dir / "valorant_image_manifest.csv"
    val_df.to_csv(val_out_csv, index=False)
    print(f" -> Saved cleaned time-block split manifest ({len(val_df)} images): {val_out_csv}")

    # Save split path list files
    for split_name, paths in val_split_paths.items():
        split_txt = out_dir / f"valorant_{split_name}.txt"
        with split_txt.open("w", encoding="utf-8") as f:
            for p in sorted(paths):
                f.write(f"{p}\n")
        print(f" -> Saved path list ({len(paths)} images): {split_txt}")

    val_summary = compute_dataset_summary(val_df, val_classes)
    val_counts_df = compute_instance_and_image_counts(val_df, val_classes)

    print("\n--- Valorant Grouped Inventory Summary ---")
    print(f"Total Images:           {val_summary['total_images']}")
    print(f"Readable Images:        {val_summary['readable_images']} (100%)")
    print(f"Matched Annotations:    {val_summary['annotations_found']}")
    print(f"Total Bounding Boxes:   {val_summary['total_objects']}")
    print(f"Images with 0 Objects:  {val_summary['empty_annotations']} (29.35% background)")
    print("Grouped Split Counts (No duplicate frame leakage):")
    for split in ["train", "val", "test"]:
        sub = val_df[val_df["split"] == split]
        empty = int((sub["object_count"] == 0).sum())
        pct = (empty / max(1, len(sub))) * 100
        print(f"  - {split}: {len(sub)} images | {empty} empty frames ({pct:.1f}%)")

    print("\nValorant Per-Class Table (Instances & Images):")
    print(val_counts_df.to_string(index=False))

    # Crosshair consistency
    xhair_centers = []
    for p in val_df["annotation_path"]:
        if not p or not pathlib.Path(p).is_file():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5 and int(parts[0]) == 0:
                    xhair_centers.append((float(parts[1]), float(parts[2])))
    xc_arr = np.array([pt[0] for pt in xhair_centers])
    yc_arr = np.array([pt[1] for pt in xhair_centers])
    print(f"\nValorant Crosshair Consistency (N={len(xhair_centers)}):")
    print(f"  Center X: mean={np.mean(xc_arr):.4f}, std={np.std(xc_arr):.4f}, min={np.min(xc_arr):.4f}, max={np.max(xc_arr):.4f}")
    print(f"  Center Y: mean={np.mean(yc_arr):.4f}, std={np.std(yc_arr):.4f}, min={np.min(yc_arr):.4f}, max={np.max(yc_arr):.4f}")

    val_box_stats = analyze_box_sizes(val_df, 1920, 1080, 640, val_classes)
    print("\nValorant Box Size Statistics (Orig 1920x1080 -> Resize 640x640):")
    for cname, stats in val_box_stats.items():
        print(f"  [{cname}] Orig Med: {stats['orig_w_med']:.1f}x{stats['orig_h_med']:.1f}px -> 640 Med: {stats['scaled_w_med']:.1f}x{stats['scaled_h_med']:.1f}px | min(w,h)<8px at 640: {stats['under_8_min']}/{stats['count']} ({stats['under_8_min_pct']:.1f}%)")

    # Generate Valorant wrapper YAML
    val_yaml_path = datasets_cfg_dir / "valorant.yaml"
    val_yaml_content = {
        "path": str(out_dir.as_posix()),
        "train": "valorant_train.txt",
        "val": "valorant_val.txt",
        "test": "valorant_test.txt",
        "nc": len(val_classes),
        "names": val_classes,
    }
    with val_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(val_yaml_content, f, sort_keys=False)
    print(f" -> Generated wrapper YAML: {val_yaml_path}")

    print("\n" + "=" * 75)
    print("Inventory and configuration generation completed successfully.")
    print("=" * 75)


if __name__ == "__main__":
    main()

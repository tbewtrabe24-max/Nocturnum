"""src/nocturnum/detection_data.py
Dataset inventory and structural inspection for object detection datasets.
Covers Roboflow CS:GO and Kaggle Valorant object detection datasets.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import yaml

# Required manifest columns per Week 3 Part 1 specification
MANIFEST_COLUMNS = [
    "image_path",
    "annotation_path",
    "subset",
    "split",
    "width",
    "height",
    "channels",
    "image_readable",
    "annotation_found",
    "annotation_format",
    "class_ids_present",
    "object_count",
]


def parse_yolo_annotation_file(annotation_path: pathlib.Path) -> Tuple[List[int], int, bool]:
    """Parse a YOLO-format txt annotation file.
    
    Returns:
        (class_ids_present, object_count, is_valid_format)
    """
    if not annotation_path.is_file():
        return [], 0, False

    class_ids: List[int] = []
    object_count = 0
    try:
        with annotation_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) != 5:
                    return class_ids, object_count, False
                cid = int(parts[0])
                class_ids.append(cid)
                object_count += 1
        return class_ids, object_count, True
    except Exception:
        return class_ids, object_count, False


def inspect_image_file(image_path: pathlib.Path) -> Tuple[bool, int, int, int]:
    """Read image dimensions and verify readability without loading entire image into heavy memory if possible.
    
    Returns:
        (readable, width, height, channels)
    """
    if not image_path.is_file():
        return False, 0, 0, 0
    try:
        # cv2.imread works reliably for standard formats
        img = cv2.imread(str(image_path))
        if img is None:
            return False, 0, 0, 0
        h, w, c = img.shape
        return True, int(w), int(h), int(c)
    except Exception:
        return False, 0, 0, 0


def inventory_csgo_detection(
    root_path: Union[pathlib.Path, str],
    subsets: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Inspect and inventory the Roboflow CS:GO YOLOv8 dataset recursively.
    
    The Roboflow CS:GO dataset contains:
      - train/images/, train/labels/
      - valid/images/, valid/labels/
      - test/images/, test/labels/
    """
    root = pathlib.Path(root_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"CS:GO dataset root not found: {root}")

    if subsets is None:
        subsets = ["train", "valid", "test"]

    records: List[Dict[str, Any]] = []

    for split in subsets:
        split_dir = root / split
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"

        if not img_dir.is_dir():
            continue

        image_files = sorted(
            [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )

        for img_p in image_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            annotation_found = lbl_p.is_file()

            readable, width, height, channels = inspect_image_file(img_p)

            if annotation_found:
                cids, obj_count, valid_fmt = parse_yolo_annotation_file(lbl_p)
                fmt_str = "yolo_txt" if valid_fmt else "invalid_txt"
                cids_str = ";".join(str(c) for c in sorted(set(cids)))
            else:
                cids_str = ""
                obj_count = 0
                fmt_str = "none"

            records.append({
                "image_path": str(img_p.as_posix()),
                "annotation_path": str(lbl_p.as_posix()) if annotation_found else "",
                "subset": "roboflow_csgo",
                "split": split,
                "width": width,
                "height": height,
                "channels": channels,
                "image_readable": readable,
                "annotation_found": annotation_found,
                "annotation_format": fmt_str,
                "class_ids_present": cids_str,
                "object_count": obj_count,
            })

    return pd.DataFrame(records, columns=MANIFEST_COLUMNS)


def inventory_valorant_detection(
    root_path: Union[pathlib.Path, str],
) -> pd.DataFrame:
    """Inspect and inventory the Kaggle Valorant object detection dataset recursively.
    
    The raw Kaggle Valorant dataset contains:
      - labeled data/images/
      - labeled data/labels/
    """
    root = pathlib.Path(root_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Valorant dataset root not found: {root}")

    img_dir = root / "labeled data" / "images"
    lbl_dir = root / "labeled data" / "labels"

    records: List[Dict[str, Any]] = []

    if img_dir.is_dir():
        image_files = sorted(
            [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )

        for img_p in image_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            annotation_found = lbl_p.is_file()

            readable, width, height, channels = inspect_image_file(img_p)

            if annotation_found:
                cids, obj_count, valid_fmt = parse_yolo_annotation_file(lbl_p)
                fmt_str = "yolo_txt" if valid_fmt else "invalid_txt"
                cids_str = ";".join(str(c) for c in sorted(set(cids)))
            else:
                cids_str = ""
                obj_count = 0
                fmt_str = "none"

            records.append({
                "image_path": str(img_p.as_posix()),
                "annotation_path": str(lbl_p.as_posix()) if annotation_found else "",
                "subset": "kaggle_valorant",
                "split": "unsplit",  # Single unsplit folder in raw dataset
                "width": width,
                "height": height,
                "channels": channels,
                "image_readable": readable,
                "annotation_found": annotation_found,
                "annotation_format": fmt_str,
                "class_ids_present": cids_str,
                "object_count": obj_count,
            })

    return pd.DataFrame(records, columns=MANIFEST_COLUMNS)


def compute_dataset_summary(df: pd.DataFrame, class_map: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """Compute high-level summary statistics from an image manifest DataFrame."""
    total_images = len(df)
    readable_images = int(df["image_readable"].sum()) if total_images > 0 else 0
    annotations_found = int(df["annotation_found"].sum()) if total_images > 0 else 0
    total_objects = int(df["object_count"].sum()) if total_images > 0 else 0
    empty_annotations = int((df["object_count"] == 0).sum()) if total_images > 0 else 0

    splits = df["split"].value_counts().to_dict() if total_images > 0 else {}
    resolutions = df.groupby(["width", "height"]).size().to_dict() if total_images > 0 else {}

    # Aggregate class counts
    class_box_counts: Dict[Union[int, str], int] = {}
    for _, row in df.iterrows():
        p = row.get("annotation_path")
        if not p or not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cid = int(parts[0])
                        cname = class_map.get(cid, str(cid)) if class_map else cid
                        class_box_counts[cname] = class_box_counts.get(cname, 0) + 1
        except Exception:
            pass

    return {
        "total_images": total_images,
        "readable_images": readable_images,
        "annotations_found": annotations_found,
        "total_objects": total_objects,
        "empty_annotations": empty_annotations,
        "splits": splits,
        "resolutions": resolutions,
        "class_box_counts": class_box_counts,
    }
    

def create_grouped_valorant_splits(
    df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Group Valorant frames by base frame identifier to prevent near-duplicate/augmentation leakage."""
    import numpy as np
    import re

    frame_to_indices: Dict[str, List[int]] = {}
    for idx, row in df.iterrows():
        p = pathlib.Path(row["image_path"])
        m = re.match(r"^(frame_\d+)", p.name)
        base = m.group(1) if m else p.stem
        frame_to_indices.setdefault(base, []).append(idx)

    unique_bases = sorted(list(frame_to_indices.keys()))
    rng = np.random.default_rng(seed)
    shuffled_bases = rng.permutation(unique_bases)

    n_total = len(shuffled_bases)
    n_train = int(round(train_ratio * n_total))
    n_val = int(round(val_ratio * n_total))

    train_bases = set(shuffled_bases[:n_train])
    val_bases = set(shuffled_bases[n_train:n_train + n_val])
    test_bases = set(shuffled_bases[n_train + n_val:])

    updated_df = df.copy()
    split_paths: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for idx, row in updated_df.iterrows():
        p = pathlib.Path(row["image_path"])
        m = re.match(r"^(frame_\d+)", p.name)
        base = m.group(1) if m else p.stem

        if base in train_bases:
            split_name = "train"
        elif base in val_bases:
            split_name = "val"
        else:
            split_name = "test"

        updated_df.at[idx, "split"] = split_name
        split_paths[split_name].append(str(p.as_posix()))

    return updated_df, split_paths


def create_time_block_valorant_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Partition Valorant frames by chronological time blocks based on sampled video frame number.
    
    All 620 images originate from 125 sampled timestamps (frame_00001 to frame_03781) of a continuous
    match recording. Partitioning chronologically separates train (first 80%), val (middle 10%),
    and test (final 10%), preventing temporal leakage into evaluation splits.
    
    Returns:
        (updated_df, split_path_lists)
    """
    import re

    frame_data: List[Tuple[int, str, int]] = []
    for idx, row in df.iterrows():
        p = pathlib.Path(row["image_path"])
        m = re.match(r"^frame_(\d+)", p.name)
        fnum = int(m.group(1)) if m else idx
        base = f"frame_{m.group(1)}" if m else p.stem
        frame_data.append((fnum, base, idx))

    # Sort base frames chronologically
    unique_bases = sorted(list(set((f[0], f[1]) for f in frame_data)))
    n_total = len(unique_bases)
    n_train = int(round(train_ratio * n_total))
    n_val = int(round(val_ratio * n_total))

    train_bases = set(b[1] for b in unique_bases[:n_train])
    val_bases = set(b[1] for b in unique_bases[n_train:n_train + n_val])
    test_bases = set(b[1] for b in unique_bases[n_train + n_val:])

    updated_df = df.copy()
    split_paths: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for idx, row in updated_df.iterrows():
        p = pathlib.Path(row["image_path"])
        m = re.match(r"^frame_(\d+)", p.name)
        base = f"frame_{m.group(1)}" if m else p.stem

        if base in train_bases:
            split_name = "train"
        elif base in val_bases:
            split_name = "val"
        else:
            split_name = "test"

        updated_df.at[idx, "split"] = split_name
        split_paths[split_name].append(str(p.as_posix()))

    return updated_df, split_paths


def clean_cross_split_near_duplicates(
    manifest_df: pd.DataFrame,
    threshold: int = 2,
) -> Tuple[pd.DataFrame, Dict[str, List[str]], Dict[str, int]]:
    """Detect near-duplicates crossing splits (dHash <= threshold) and drop them from val and test ONLY.
    
    Never removes anything from train.
    Returns:
        (cleaned_df, cleaned_split_paths, drop_counts)
    """
    import numpy as np

    items = []
    for _, row in manifest_df.iterrows():
        p = pathlib.Path(row["image_path"])
        split = row["split"]
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            resized = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
            diff = (resized[:, 1:] > resized[:, :-1]).flatten()
            items.append((p.name, split, diff, str(p.as_posix())))

    train_items = [it for it in items if it[1] == "train"]
    val_items = [it for it in items if it[1] in ("val", "valid")]
    test_items = [it for it in items if it[1] == "test"]

    val_drop = set()
    for v_name, v_split, v_diff, v_path in val_items:
        for t_name, t_split, t_diff, t_path in train_items:
            if int(np.count_nonzero(v_diff != t_diff)) <= threshold:
                val_drop.add(v_path)
                break

    test_drop = set()
    for te_name, te_split, te_diff, te_path in test_items:
        for t_name, t_split, t_diff, t_path in train_items:
            if int(np.count_nonzero(te_diff != t_diff)) <= threshold:
                test_drop.add(te_path)
                break

    # Also drop test frames that match remaining val frames
    for te_name, te_split, te_diff, te_path in test_items:
        if te_path in test_drop:
            continue
        for v_name, v_split, v_diff, v_path in val_items:
            if v_path in val_drop:
                continue
            if int(np.count_nonzero(te_diff != v_diff)) <= threshold:
                test_drop.add(te_path)
                break

    all_drop = val_drop | test_drop
    cleaned_df = manifest_df[~manifest_df["image_path"].isin(all_drop)].copy()

    cleaned_paths: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for _, row in cleaned_df.iterrows():
        s = "val" if row["split"] in ("val", "valid") else row["split"]
        cleaned_paths[s].append(str(row["image_path"]))

    drop_counts = {
        "dropped_from_train": 0,
        "dropped_from_val": len(val_drop),
        "dropped_from_test": len(test_drop),
        "total_dropped": len(all_drop),
    }

    return cleaned_df, cleaned_paths, drop_counts



def audit_dataset_labels(
    manifest_df: pd.DataFrame,
    class_map: Dict[int, str],
    oob_epsilon: float = 1e-4,
) -> pd.DataFrame:
    """Inspect every bounding box and image to generate a detailed label audit table.
    
    Audits coordinates, boundary clipping, zero-area boxes, unknown classes, and normalized fractions.
    Images with 0 objects receive a single record with box_index=-1.
    """
    records: List[Dict[str, Any]] = []

    for _, row in manifest_df.iterrows():
        img_p = row["image_path"]
        lbl_p = row["annotation_path"]
        split = row["split"]
        w_img = int(row["width"])
        h_img = int(row["height"])

        if not lbl_p or not os.path.isfile(lbl_p):
            records.append({
                "image_path": img_p,
                "annotation_path": lbl_p,
                "split": split,
                "image_width": w_img,
                "image_height": h_img,
                "box_index": -1,
                "class_id": -1,
                "class_name": "none",
                "x_center": 0.0,
                "y_center": 0.0,
                "width": 0.0,
                "height": 0.0,
                "x1_px": 0.0,
                "y1_px": 0.0,
                "x2_px": 0.0,
                "y2_px": 0.0,
                "width_px": 0.0,
                "height_px": 0.0,
                "area_px": 0.0,
                "area_fraction": 0.0,
                "touches_boundary": False,
                "is_out_of_bounds": False,
                "is_zero_area": False,
                "is_known_class": False,
            })
            continue

        with open(lbl_p, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            records.append({
                "image_path": img_p,
                "annotation_path": lbl_p,
                "split": split,
                "image_width": w_img,
                "image_height": h_img,
                "box_index": -1,
                "class_id": -1,
                "class_name": "none",
                "x_center": 0.0,
                "y_center": 0.0,
                "width": 0.0,
                "height": 0.0,
                "x1_px": 0.0,
                "y1_px": 0.0,
                "x2_px": 0.0,
                "y2_px": 0.0,
                "width_px": 0.0,
                "height_px": 0.0,
                "area_px": 0.0,
                "area_fraction": 0.0,
                "touches_boundary": False,
                "is_out_of_bounds": False,
                "is_zero_area": False,
                "is_known_class": False,
            })
            continue

        for b_idx, line in enumerate(lines):
            parts = line.split()
            if len(parts) != 5:
                continue

            cid = int(parts[0])
            xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

            x1_norm = xc - w / 2.0
            y1_norm = yc - h / 2.0
            x2_norm = xc + w / 2.0
            y2_norm = yc + h / 2.0

            x1_px = x1_norm * w_img
            y1_px = y1_norm * h_img
            x2_px = x2_norm * w_img
            y2_px = y2_norm * h_img
            w_px = w * w_img
            h_px = h * h_img
            area_px = w_px * h_px
            area_frac = w * h

            touches_boundary = (x1_norm <= 0.002 or y1_norm <= 0.002 or x2_norm >= 0.998 or y2_norm >= 0.998)
            is_oob = (x1_norm < -oob_epsilon or y1_norm < -oob_epsilon or x2_norm > 1.0 + oob_epsilon or y2_norm > 1.0 + oob_epsilon)
            is_zero_area = (w <= 0.0 or h <= 0.0)
            is_known = cid in class_map

            records.append({
                "image_path": img_p,
                "annotation_path": lbl_p,
                "split": split,
                "image_width": w_img,
                "image_height": h_img,
                "box_index": b_idx,
                "class_id": cid,
                "class_name": class_map.get(cid, "unknown"),
                "x_center": xc,
                "y_center": yc,
                "width": w,
                "height": h,
                "x1_px": x1_px,
                "y1_px": y1_px,
                "x2_px": x2_px,
                "y2_px": y2_px,
                "width_px": w_px,
                "height_px": h_px,
                "area_px": area_px,
                "area_fraction": area_frac,
                "touches_boundary": touches_boundary,
                "is_out_of_bounds": is_oob,
                "is_zero_area": is_zero_area,
                "is_known_class": is_known,
            })

    return pd.DataFrame(records)


def detect_dataset_duplicates(
    manifest_df: pd.DataFrame,
    threshold: int = 2,
) -> Dict[str, Any]:
    """Detect exact file duplicates (MD5) and near-duplicate images (dHash).
    
    Reports counts within splits and crossing splits.
    """
    import hashlib
    import numpy as np

    file_hashes: Dict[str, List[Tuple[str, str]]] = {}
    items: List[Tuple[str, str, np.ndarray]] = []

    for _, row in manifest_df.iterrows():
        p = pathlib.Path(row["image_path"])
        split = row["split"]
        if not p.is_file():
            continue

        with p.open("rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        file_hashes.setdefault(h, []).append((p.name, split))

        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            resized = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
            diff = (resized[:, 1:] > resized[:, :-1]).flatten()
            items.append((p.name, split, diff))

    exact_dup_groups = {k: v for k, v in file_hashes.items() if len(v) > 1}
    exact_cross_split = 0
    for v in exact_dup_groups.values():
        splits = set(s for _, s in v)
        if len(splits) > 1:
            exact_cross_split += 1

    # Near-duplicates using dHash Hamming distance
    n = len(items)
    within_split_near: List[Tuple[str, str, str, str, int]] = []
    cross_split_near: List[Tuple[str, str, str, str, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            dist = int(np.count_nonzero(items[i][2] != items[j][2]))
            if dist <= threshold:
                record = (items[i][0], items[i][1], items[j][0], items[j][1], dist)
                if items[i][1] != items[j][1]:
                    cross_split_near.append(record)
                else:
                    within_split_near.append(record)

    return {
        "exact_duplicate_groups": len(exact_dup_groups),
        "exact_cross_split_groups": exact_cross_split,
        "within_split_near_duplicates": len(within_split_near),
        "cross_split_near_duplicates": len(cross_split_near),
        "sample_cross_split_near_duplicates": cross_split_near[:10],
    }


def render_annotation_preview(
    image_path: Union[pathlib.Path, str],
    annotation_path: Union[pathlib.Path, str],
    class_map: Dict[int, str],
    out_path: Union[pathlib.Path, str],
    color_palette: Optional[Dict[int, Tuple[int, int, int]]] = None,
) -> bool:
    """Render image with drawn bounding boxes, class names, IDs, and top banner info.
    
    Visibly displays:
      - Original image
      - Bounding boxes with distinct class colors
      - Class names and IDs
      - Image dimensions and metadata banner
    """
    img_p = pathlib.Path(image_path)
    lbl_p = pathlib.Path(annotation_path) if annotation_path else None
    out_p = pathlib.Path(out_path)

    if not img_p.is_file():
        return False

    img = cv2.imread(str(img_p))
    if img is None:
        return False

    h_img, w_img, _ = img.shape

    # Default distinct BGR colors
    if color_palette is None:
        color_palette = {
            0: (0, 255, 0),     # Green
            1: (255, 128, 0),   # Light Blue / Orange
            2: (0, 0, 255),     # Red
            3: (255, 255, 0),   # Cyan
        }

    boxes_info: List[str] = []
    box_count = 0

    if lbl_p and lbl_p.is_file():
        with lbl_p.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cid = int(parts[0])
                    xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    box_count += 1

                    x1 = int(round((xc - w / 2.0) * w_img))
                    y1 = int(round((yc - h / 2.0) * h_img))
                    x2 = int(round((xc + w / 2.0) * w_img))
                    y2 = int(round((yc + h / 2.0) * h_img))

                    color = color_palette.get(cid, (200, 200, 200))
                    cname = class_map.get(cid, f"Class {cid}")
                    boxes_info.append(cname)

                    # Draw rectangle
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                    # Label with solid background
                    label_text = f"{cname} ({cid})"
                    (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    text_y1 = max(0, y1 - th - 4)
                    text_y2 = y1
                    cv2.rectangle(img, (x1, text_y1), (x1 + tw + 4, text_y2), color, -1)
                    # Use black text on bright background
                    cv2.putText(img, label_text, (x1 + 2, text_y2 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # Draw header banner for metadata
    banner_height = 36
    banner = np.zeros((banner_height, w_img, 3), dtype=np.uint8)
    banner[:] = (35, 35, 35)
    banner_text = f"File: {img_p.name[:45]} | Dims: {w_img}x{h_img} | Objects: {box_count} | Classes: {', '.join(sorted(set(boxes_info))) if boxes_info else 'None (Empty)'}"
    cv2.putText(banner, banner_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    combined = np.vstack([banner, img])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out_p), combined)




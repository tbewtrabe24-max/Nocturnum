"""scripts/eval_d3b.py
Evaluates the champion Valorant detector (valorant_1280/weights/best.pt) once on the
independent D3b held-out combat test set (40 frames across 40 distinct clips, MOUSE_L == 1).
Strictly read-only against raw datasets; no tuning, no training, no re-runs.
Remaps D3b Roboflow class IDs by name to match model taxonomy:
  D3b 0 ('enemy') -> Model 1 ('enemy')
  D3b 1 ('enemyhead') -> Model 2 ('enemyhead')
  D3b 2 ('teammate') -> Model 3 ('teammate')
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import cv2
import pandas as pd
import yaml
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.train_detector import assert_no_d3_frames_in_training


def clean_rf_stem(s: str) -> str:
    """Normalize stem by stripping Roboflow hash suffixes."""
    if ".rf." in s:
        s = s.split(".rf.")[0]
        for ext in ["_png", "_jpg", "_jpeg", "_bmp"]:
            if s.endswith(ext):
                s = s[:-len(ext)]
    return s


def prepare_mapped_d3b_dataset() -> pathlib.Path:
    """Map D3b export annotations to match the model's 4-class taxonomy."""
    exp_dir = _REPO_ROOT / "data" / "derived" / "detection" / "labelling" / "d3b_export" / "train"
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"D3b export train directory not found: {exp_dir}")

    mapped_dir = _REPO_ROOT / "data" / "derived" / "detection" / "labelling" / "d3b_mapped"
    images_dir = mapped_dir / "images"
    labels_dir = mapped_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Class ID mapping: D3b export has ['enemy', 'enemyhead', 'teammate'] -> [0, 1, 2]
    # Model expects: 0: crosshair, 1: enemy, 2: enemyhead, 3: teammate
    remap = {0: 1, 1: 2, 2: 3}

    img_files = sorted(list((exp_dir / "images").glob("*.jpg")) + list((exp_dir / "images").glob("*.png")))
    if len(img_files) != 40:
        raise ValueError(f"Expected 40 D3b images in export, found {len(img_files)}")

    for img_p in img_files:
        dest_img = images_dir / img_p.name
        if not dest_img.is_file():
            shutil.copy2(img_p, dest_img)

        # Map label file
        src_lbl = exp_dir / "labels" / img_p.with_suffix(".txt").name
        dest_lbl = labels_dir / img_p.with_suffix(".txt").name

        if src_lbl.is_file():
            lines = [l.strip() for l in src_lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
            new_lines = []
            for line in lines:
                parts = line.split()
                if len(parts) == 5:
                    old_cid = int(parts[0])
                    if old_cid not in remap:
                        raise ValueError(f"Unexpected class ID {old_cid} in {src_lbl}")
                    new_cid = remap[old_cid]
                    new_lines.append(f"{new_cid} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
            dest_lbl.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
        else:
            dest_lbl.write_text("", encoding="utf-8")

    return mapped_dir


def build_d3b_path_lists(mapped_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Partition D3b images into full, 1080p, and 1200p path lists."""
    images_dir = mapped_dir / "images"
    imgs = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    if len(imgs) != 40:
        raise ValueError(f"Expected 40 images in {images_dir}, found {len(imgs)}")

    all_paths = []
    p1080_paths = []
    p1200_paths = []

    for img in imgs:
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        p_str = str(img.resolve().as_posix())
        all_paths.append(p_str)
        if h == 1080:
            p1080_paths.append(p_str)
        elif h == 1200:
            p1200_paths.append(p_str)
        else:
            raise ValueError(f"Unexpected resolution {w}x{h} for {img}")

    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    det_dir.mkdir(parents=True, exist_ok=True)

    all_txt = det_dir / "valorant_d3b_all.txt"
    p1080_txt = det_dir / "valorant_d3b_1080p.txt"
    p1200_txt = det_dir / "valorant_d3b_1200p.txt"

    all_txt.write_text("\n".join(all_paths) + "\n", encoding="utf-8")
    p1080_txt.write_text("\n".join(p1080_paths) + "\n", encoding="utf-8")
    p1200_txt.write_text("\n".join(p1200_paths) + "\n", encoding="utf-8")

    return all_txt, p1080_txt, p1200_txt


def create_dataset_yaml(txt_path: pathlib.Path, out_yaml: pathlib.Path) -> pathlib.Path:
    """Create a dataset wrapper YAML for Ultralytics val."""
    content = {
        "path": str(_REPO_ROOT.resolve().as_posix()),
        "train": str((_REPO_ROOT / "data" / "derived" / "detection" / "valorant_train.txt").resolve().as_posix()),
        "val": str(txt_path.resolve().as_posix()),
        "names": {
            0: "crosshair",
            1: "enemy",
            2: "enemyhead",
            3: "teammate",
        },
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(content, f, sort_keys=False)
    return out_yaml


def extract_metrics(val_results) -> dict:
    """Extract per-class and overall metrics from Ultralytics val result object."""
    metrics = {}
    box = val_results.box
    class_names = ["crosshair", "enemy", "enemyhead", "teammate"]

    metrics["all"] = {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
    }

    per_class = {c: {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0} for c in class_names}
    ap_classes = list(box.ap_class_index) if hasattr(box, "ap_class_index") else list(range(len(box.p)))
    for idx_in_res, class_id in enumerate(ap_classes):
        if class_id < len(class_names):
            cname = class_names[class_id]
            per_class[cname] = {
                "precision": float(box.p[idx_in_res]),
                "recall": float(box.r[idx_in_res]),
                "map50": float(box.ap50[idx_in_res]),
                "map50_95": float(box.ap[idx_in_res]),
            }
    metrics["classes"] = per_class
    return metrics


def main() -> None:
    print("=" * 75)
    print("D3b Independent Combat Held-Out Evaluation (Valorant 1280 Model)")
    print("=" * 75)

    # 1. Guard check
    print("\n[Guard Check] Verifying D3 & D3b test frames are not in training...")
    val_yaml_path = _REPO_ROOT / "configs" / "datasets" / "valorant.yaml"
    assert_no_d3_frames_in_training(val_yaml_path)
    print("[Guard Check] Passed! Zero test frames present in training.")

    # 2. Map dataset
    print("\n[Data Setup] Remapping D3b export annotations to model taxonomy...")
    mapped_dir = prepare_mapped_d3b_dataset()

    # 3. Build path lists
    all_txt, p1080_txt, p1200_txt = build_d3b_path_lists(mapped_dir)
    print(f"  All (40):   {all_txt}")
    print(f"  1080p (37): {p1080_txt}")
    print(f"  1200p (3):  {p1200_txt}")

    # 4. Create YAML
    cfg_dir = _REPO_ROOT / "configs" / "datasets"
    yaml_all = create_dataset_yaml(all_txt, cfg_dir / "valorant_d3b_all.yaml")

    # 5. Load model
    weights_path = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "weights" / "best.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    print(f"\n[Model] Loading champion checkpoint: {weights_path}")
    model = YOLO(str(weights_path))

    eval_proj = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280"

    print("\n--- Running Evaluation: All D3b (40 frames, MOUSE_L == 1) ---")
    res_all = model.val(
        data=str(yaml_all.as_posix()),
        imgsz=1280,
        batch=4,
        device=0,
        split="val",
        save_json=False,
        plots=True,
        project=str(eval_proj.as_posix()),
        name="d3b_eval_all",
        exist_ok=True,
        verbose=True,
    )
    metrics_all = extract_metrics(res_all)

    # Save summary json
    summary_out = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "d3b_eval_summary.json"
    d3b_summary_data = {
        "model": "valorant_1280",
        "dataset": "D3b (40 frames across 40 clips, MOUSE_L == 1)",
        "overall": metrics_all["all"],
        "per_class": metrics_all["classes"],
        "counts": {"enemy": 27, "enemyhead": 27, "teammate": 14, "crosshair": 0},
    }
    summary_out.write_text(json.dumps(d3b_summary_data, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation summary: {summary_out}")


if __name__ == "__main__":
    main()

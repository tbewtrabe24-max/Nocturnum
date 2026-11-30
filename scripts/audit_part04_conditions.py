"""scripts/audit_part04_conditions.py
Audits Part 4 conditions 3, 4, 5, and 6 for the CS:GO YOLOv8 detector:
- Cond 3: Single held-out evaluation on csgo_test.txt (53 images) using best.pt
- Cond 4: Head-centre localization error in pixels on csgo_val.txt (85 images)
- Cond 5: Sample 20 frames across several csgo_competitive clips (800x600 with HUD) and run inference
- Cond 6: Check train vs val loss curves in results.csv for overfitting before epoch 50
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CSGO_DIR = REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo"
BEST_PT = CSGO_DIR / "weights" / "best.pt"
CSGO_YAML = REPO_ROOT / "configs" / "datasets" / "csgo.yaml"
CSGO_VAL_TXT = REPO_ROOT / "data" / "derived" / "detection" / "csgo_val.txt"
MANIFEST_CSV = REPO_ROOT / "data" / "derived" / "manifest.csv"
SAMPLE_OUT_DIR = REPO_ROOT / "reports" / "figs" / "week3" / "csgo_competitive_sample"


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def run_test_evaluation(model: YOLO) -> Dict[str, Any]:
    print("\n--- Condition 3: Evaluating best.pt on CS:GO Test Split (53 images) ---")
    metrics = model.val(
        data=str(CSGO_YAML.as_posix()),
        split="test",
        imgsz=640,
        batch=8,
        workers=2,
        device=0,
        project=str(CSGO_DIR.as_posix()),
        name="test_eval",
        exist_ok=True,
        verbose=True,
    )
    box = metrics.box
    per_class = []
    names = metrics.names
    for idx, cls_idx in enumerate(box.ap_class_index):
        c_idx = int(cls_idx)
        p, r, ap50, ap = box.class_result(idx)
        per_class.append({
            "class_id": c_idx,
            "class_name": names[c_idx],
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
        })

    result = {
        "split": "test",
        "overall": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
        },
        "per_class": per_class,
        "speed_ms": {k: round(float(v), 2) for k, v in metrics.speed.items()},
    }
    return result


def compute_val_head_center_error(model: YOLO) -> Dict[str, Any]:
    print("\n--- Condition 4: Computing Head-Centre Pixel Error on CS:GO Val (85 images) ---")
    with CSGO_VAL_TXT.open("r", encoding="utf-8") as f:
        val_images = [line.strip() for line in f if line.strip()]

    gt_head_count = 0
    pred_head_count = 0
    errors_iou50: List[float] = []
    errors_iou10: List[float] = []
    gt_sizes_matched50: List[float] = []

    for img_path_str in val_images:
        img_path = pathlib.Path(img_path_str)
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # Derive label path from Roboflow images/ -> labels/
        lbl_path = pathlib.Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
        gt_heads = []
        if lbl_path.is_file():
            with lbl_path.open("r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 5 and int(parts[0]) == 0:  # class 0 = Head
                        xc, yc, bw, bh = map(float, parts[1:5])
                        x1 = (xc - bw / 2.0) * w
                        y1 = (yc - bh / 2.0) * h
                        x2 = (xc + bw / 2.0) * w
                        y2 = (yc + bh / 2.0) * h
                        gt_heads.append(np.array([x1, y1, x2, y2], dtype=float))

        gt_head_count += len(gt_heads)

        preds = model.predict(source=str(img_path), imgsz=640, conf=0.25, iou=0.45, verbose=False)
        pred_heads = []
        for r in preds:
            if r.boxes is not None and len(r.boxes) > 0:
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                xyxy = r.boxes.xyxy.cpu().numpy()
                for c, box in zip(cls_ids, xyxy):
                    if c == 0:  # Head
                        pred_heads.append(box)
        pred_head_count += len(pred_heads)

        # Greedy bipartite matching by highest IoU
        pairs: List[Tuple[float, int, int]] = []
        for gi, gbox in enumerate(gt_heads):
            for pi, pbox in enumerate(pred_heads):
                iou = compute_iou(gbox, pbox)
                if iou > 0.0:
                    pairs.append((iou, gi, pi))
        pairs.sort(key=lambda x: x[0], reverse=True)

        used_g = set()
        used_p = set()
        for iou, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            if iou >= 0.10:
                used_g.add(gi)
                used_p.add(pi)
                gbox = gt_heads[gi]
                pbox = pred_heads[pi]
                gcx, gcy = (gbox[0] + gbox[2]) / 2.0, (gbox[1] + gbox[3]) / 2.0
                pcx, pcy = (pbox[0] + pbox[2]) / 2.0, (pbox[1] + pbox[3]) / 2.0
                dist = float(np.hypot(pcx - gcx, pcy - gcy))
                errors_iou10.append(dist)
                if iou >= 0.50:
                    errors_iou50.append(dist)
                    gt_sizes_matched50.append(float(max(gbox[2] - gbox[0], gbox[3] - gbox[1])))

    def summarize(arr: List[float]) -> Dict[str, Any]:
        if not arr:
            return {"count": 0}
        a = np.array(arr)
        return {
            "count": int(len(a)),
            "mean_px": round(float(np.mean(a)), 3),
            "median_px": round(float(np.median(a)), 3),
            "std_px": round(float(np.std(a)), 3),
            "p90_px": round(float(np.percentile(a, 90)), 3),
            "max_px": round(float(np.max(a)), 3),
            "min_px": round(float(np.min(a)), 3),
        }

    return {
        "val_images": len(val_images),
        "gt_head_boxes": gt_head_count,
        "pred_head_boxes_conf025": pred_head_count,
        "matched_iou_ge_0_50": summarize(errors_iou50),
        "matched_iou_ge_0_10": summarize(errors_iou10),
        "mean_gt_head_max_dim_matched50_px": round(float(np.mean(gt_sizes_matched50)), 2) if gt_sizes_matched50 else None,
    }


def run_csgo_competitive_sample(model: YOLO) -> Dict[str, Any]:
    print("\n--- Condition 5: Inference on 20 frames across csgo_competitive clips (800x600 with HUD) ---")
    SAMPLE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mdf = pd.read_csv(MANIFEST_CSV)
    comp_df = mdf[mdf["subset"] == "csgo_competitive"].copy()
    # Select 5 diverse clips across different rounds/matches
    comp_df = comp_df.sort_values("clip_id").reset_index(drop=True)
    step = max(1, len(comp_df) // 5)
    selected_clips = comp_df.iloc[::step].head(5)

    records = []
    frame_summaries = []
    frame_counter = 0

    for _, row in selected_clips.iterrows():
        vid_path = pathlib.Path(row["video_path"])
        clip_id = str(row["clip_id"])
        cap = cv2.VideoCapture(str(vid_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Sample 4 evenly spaced frames across the active part of each clip (20% to 80%)
        indices = [int(total_frames * f) for f in (0.20, 0.40, 0.60, 0.80)]
        for fidx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame_counter += 1
            preds = model.predict(source=frame, imgsz=640, conf=0.25, iou=0.45, verbose=False)
            res = preds[0]
            annotated = res.plot()
            out_name = f"comp_{frame_counter:02d}_{clip_id[:28]}_f{fidx}.jpg"
            out_path = SAMPLE_OUT_DIR / out_name
            cv2.imwrite(str(out_path), annotated)

            n_head = 0
            n_target = 0
            if res.boxes is not None and len(res.boxes) > 0:
                for cls_id, conf, xyxy in zip(
                    res.boxes.cls.cpu().numpy().astype(int),
                    res.boxes.conf.cpu().numpy(),
                    res.boxes.xyxy.cpu().numpy(),
                ):
                    cname = res.names[int(cls_id)]
                    if cname == "Head":
                        n_head += 1
                    elif cname == "Target":
                        n_target += 1
                    records.append({
                        "sample_idx": frame_counter,
                        "image_file": out_name,
                        "clip_id": clip_id,
                        "frame_idx": fidx,
                        "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                        "class": cname,
                        "conf": round(float(conf), 4),
                        "x1": round(float(xyxy[0]), 1),
                        "y1": round(float(xyxy[1]), 1),
                        "x2": round(float(xyxy[2]), 1),
                        "y2": round(float(xyxy[3]), 1),
                    })
            frame_summaries.append({
                "sample_idx": frame_counter,
                "image_file": out_name,
                "clip_id": clip_id,
                "frame_idx": fidx,
                "n_head": n_head,
                "n_target": n_target,
            })
        cap.release()

    det_df = pd.DataFrame(records)
    det_df.to_csv(SAMPLE_OUT_DIR / "detections.csv", index=False)
    return {
        "frames_sampled": frame_counter,
        "clips_used": list(selected_clips["clip_id"]),
        "total_detections": len(records),
        "frame_summaries": frame_summaries,
        "output_dir": str(SAMPLE_OUT_DIR.as_posix()),
    }


def analyze_overfitting_curves() -> Dict[str, Any]:
    print("\n--- Condition 6: Analyzing results.csv for Overfitting ---")
    df = pd.read_csv(CSGO_DIR / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    df["train/total_loss"] = df["train/box_loss"] + df["train/cls_loss"] + df["train/dfl_loss"]
    df["val/total_loss"] = df["val/box_loss"] + df["val/cls_loss"] + df["val/dfl_loss"]

    def min_info(col: str) -> Dict[str, Any]:
        idx = int(df[col].idxmin())
        return {
            "min_epoch": int(df.loc[idx, "epoch"]),
            "min_val": round(float(df.loc[idx, col]), 4),
            "epoch_45_val": round(float(df.loc[df["epoch"] == 45, col].values[0]), 4),
            "epoch_50_val": round(float(df.loc[df["epoch"] == 50, col].values[0]), 4),
        }

    return {
        "train_box": min_info("train/box_loss"),
        "train_cls": min_info("train/cls_loss"),
        "train_dfl": min_info("train/dfl_loss"),
        "train_total": min_info("train/total_loss"),
        "val_box": min_info("val/box_loss"),
        "val_cls": min_info("val/cls_loss"),
        "val_dfl": min_info("val/dfl_loss"),
        "val_total": min_info("val/total_loss"),
        "best_mAP50_epoch": int(df.loc[df["metrics/mAP50(B)"].idxmax(), "epoch"]),
        "best_mAP50_val": round(float(df["metrics/mAP50(B)"].max()), 4),
        "best_mAP50_95_epoch": int(df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"]),
        "best_mAP50_95_val": round(float(df["metrics/mAP50-95(B)"].max()), 4),
    }


def main() -> None:
    model = YOLO(str(BEST_PT))
    report = {
        "test_evaluation": run_test_evaluation(model),
        "val_head_center_error": compute_val_head_center_error(model),
        "csgo_competitive_sample": run_csgo_competitive_sample(model),
        "loss_curve_overfitting_check": analyze_overfitting_curves(),
    }
    out_json = CSGO_DIR / "part04_conditions_audit.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nAudit complete! Saved to {out_json}")
    print(json.dumps({
        "test_evaluation": report["test_evaluation"],
        "val_head_center_error": report["val_head_center_error"],
        "loss_curve_overfitting_check": report["loss_curve_overfitting_check"],
    }, indent=2))


if __name__ == "__main__":
    main()


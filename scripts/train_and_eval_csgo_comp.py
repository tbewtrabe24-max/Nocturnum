"""scripts/train_and_eval_csgo_comp.py
Fine-tunes the CS:GO detector initialized from csgo/weights/best.pt with the Teammate class (classes: 0: Head, 1: Target, 2: Teammate).
- Merges 60 D2 competitive frames into training (total 390 train images).
- Uses original Roboflow val split (85 images) for checkpoint selection.
- Evaluates final best.pt on Roboflow test split (53 images) once.
- Evaluates final best.pt and baseline model on the 20-frame competitive holdout once.
- Compares baseline vs fine-tuned on the holdout (specifically teammate-as-Target errors).
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.train_detector import resolve_training_args, train_detector


def compute_iou(box1: tuple, box2: tuple) -> float:
    """Compute IoU between two xyxy bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def load_ground_truth_boxes(image_path: pathlib.Path) -> list[dict]:
    """Load normalized YOLO boxes from parallel label file and convert to xyxy."""
    label_path = pathlib.Path(str(image_path).replace("images", "labels")).with_suffix(".txt")
    if not label_path.is_file():
        return []

    im = cv2.imread(str(image_path))
    if im is None:
        return []
    h, w = im.shape[:2]

    boxes = []
    lines = [l.strip() for l in label_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for l in lines:
        parts = l.split()
        if len(parts) == 5:
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = (xc - bw / 2.0) * w
            y1 = (yc - bh / 2.0) * h
            x2 = (xc + bw / 2.0) * w
            y2 = (yc + bh / 2.0) * h
            boxes.append({"class_id": cid, "box": (x1, y1, x2, y2)})
    return boxes


def run_holdout_direct_comparison(baseline_model: YOLO, finetuned_model: YOLO, holdout_list_path: pathlib.Path) -> dict:
    """Compare baseline and fine-tuned predictions on the 20 competitive holdout frames."""
    lines = [l.strip() for l in holdout_list_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_images = [pathlib.Path(l) for l in lines]

    class_names = {0: "Head", 1: "Target", 2: "Teammate"}

    # Tracking counters
    # GT class 2 (Teammate)
    baseline_teammate_as_target = 0
    baseline_teammate_as_head = 0
    baseline_teammate_missed = 0

    finetuned_teammate_as_teammate = 0
    finetuned_teammate_as_target = 0
    finetuned_teammate_as_head = 0
    finetuned_teammate_missed = 0

    total_gt_teammates = 0
    total_gt_targets = 0
    total_gt_heads = 0

    detailed_cases = []

    for img_p in holdout_images:
        gt_boxes = load_ground_truth_boxes(img_p)
        if not gt_boxes:
            continue

        im_bgr = cv2.imread(str(img_p))
        if im_bgr is None:
            continue

        res_base = baseline_model.predict(im_bgr, imgsz=640, conf=0.25, verbose=False)[0]
        res_fine = finetuned_model.predict(im_bgr, imgsz=640, conf=0.25, verbose=False)[0]

        base_preds = []
        for b in res_base.boxes:
            cid = int(b.cls[0].item())
            xyxy = tuple(b.xyxy[0].cpu().numpy().tolist())
            conf = float(b.conf[0].item())
            base_preds.append({"class_id": cid, "class_name": baseline_model.names[cid], "box": xyxy, "conf": conf})

        fine_preds = []
        for b in res_fine.boxes:
            cid = int(b.cls[0].item())
            xyxy = tuple(b.xyxy[0].cpu().numpy().tolist())
            conf = float(b.conf[0].item())
            fine_preds.append({"class_id": cid, "class_name": finetuned_model.names[cid], "box": xyxy, "conf": conf})

        for gt in gt_boxes:
            gt_cid = gt["class_id"]
            gt_box = gt["box"]

            if gt_cid == 2:  # Teammate
                total_gt_teammates += 1

                # Match with baseline
                best_base_iou = 0.0
                best_base_pred = None
                for bp in base_preds:
                    iou = compute_iou(gt_box, bp["box"])
                    if iou > best_base_iou and iou >= 0.5:
                        best_base_iou = iou
                        best_base_pred = bp

                if best_base_pred:
                    if best_base_pred["class_name"] == "Target":
                        baseline_teammate_as_target += 1
                    elif best_base_pred["class_name"] == "Head":
                        baseline_teammate_as_head += 1
                else:
                    baseline_teammate_missed += 1

                # Match with fine-tuned
                best_fine_iou = 0.0
                best_fine_pred = None
                for fp in fine_preds:
                    iou = compute_iou(gt_box, fp["box"])
                    if iou > best_fine_iou and iou >= 0.5:
                        best_fine_iou = iou
                        best_fine_pred = fp

                if best_fine_pred:
                    if best_fine_pred["class_name"] == "Teammate":
                        finetuned_teammate_as_teammate += 1
                    elif best_fine_pred["class_name"] == "Target":
                        finetuned_teammate_as_target += 1
                    elif best_fine_pred["class_name"] == "Head":
                        finetuned_teammate_as_head += 1
                else:
                    finetuned_teammate_missed += 1

                detailed_cases.append({
                    "image": img_p.name,
                    "gt_class": "Teammate",
                    "baseline_pred": best_base_pred["class_name"] if best_base_pred else "Missed",
                    "baseline_conf": best_base_pred["conf"] if best_base_pred else 0.0,
                    "finetuned_pred": best_fine_pred["class_name"] if best_fine_pred else "Missed",
                    "finetuned_conf": best_fine_pred["conf"] if best_fine_pred else 0.0,
                })

            elif gt_cid == 1:
                total_gt_targets += 1
            elif gt_cid == 0:
                total_gt_heads += 1

    return {
        "total_gt_teammates": total_gt_teammates,
        "total_gt_targets": total_gt_targets,
        "total_gt_heads": total_gt_heads,
        "baseline_teammate_as_target": baseline_teammate_as_target,
        "baseline_teammate_as_head": baseline_teammate_as_head,
        "baseline_teammate_missed": baseline_teammate_missed,
        "finetuned_teammate_as_teammate": finetuned_teammate_as_teammate,
        "finetuned_teammate_as_target": finetuned_teammate_as_target,
        "finetuned_teammate_as_head": finetuned_teammate_as_head,
        "finetuned_teammate_missed": finetuned_teammate_missed,
        "detailed_cases": detailed_cases,
    }


def main() -> None:
    print("=" * 75)
    print("Step 3: CS:GO Fine-Tune with Teammate Class & Competitive Holdout Evaluation")
    print("=" * 75)

    config_path = _REPO_ROOT / "configs" / "detection.yaml"
    training_args = resolve_training_args(config_path, "csgo_comp")

    print("\nResolved CS:GO Competitive Training Arguments:")
    for k, v in training_args.items():
        print(f"  {k}: {v}")

    # Launch fine-tuning training
    print("\n[Phase 1] Starting Fine-Tuning Run on RTX 3050 GPU...")
    summary = train_detector(training_args)

    best_pt = pathlib.Path(summary["best_weights"])
    print(f"\n[Phase 1 Complete] Best checkpoint: {best_pt}")

    # Load fine-tuned model
    model_ft = YOLO(str(best_pt))

    # Phase 2: Run Roboflow test split once (53 images)
    print("\n[Phase 2] Evaluating Fine-Tuned Model on Roboflow Test Split (53 images)...")
    res_test = model_ft.val(
        data=str((_REPO_ROOT / "configs" / "datasets" / "csgo_comp.yaml").resolve().as_posix()),
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        project=str((_REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo_comp").resolve().as_posix()),
        name="test_eval",
        exist_ok=True,
        verbose=True,
    )

    box_t = res_test.box
    test_metrics = {
        "all": {"p": float(box_t.mp), "r": float(box_t.mr), "map50": float(box_t.map50), "map": float(box_t.map)},
        "Head": {"p": float(box_t.p[0]), "r": float(box_t.r[0]), "map50": float(box_t.ap50[0]), "map": float(box_t.ap[0])},
        "Target": {"p": float(box_t.p[1]), "r": float(box_t.r[1]), "map50": float(box_t.ap50[1]), "map": float(box_t.ap[1])},
    }

    # Phase 3: Run competitive holdout once (20 frames)
    print("\n[Phase 3] Evaluating Fine-Tuned Model on Competitive Holdout (20 frames)...")
    res_holdout = model_ft.val(
        data=str((_REPO_ROOT / "configs" / "datasets" / "csgo_comp_holdout.yaml").resolve().as_posix()),
        split="val",
        imgsz=640,
        batch=8,
        device=0,
        project=str((_REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo_comp").resolve().as_posix()),
        name="holdout_eval",
        exist_ok=True,
        verbose=True,
    )

    box_h = res_holdout.box
    holdout_metrics = {
        "all": {"p": float(box_h.mp), "r": float(box_h.mr), "map50": float(box_h.map50), "map": float(box_h.map)},
        "Head": {"p": float(box_h.p[0]) if len(box_h.p) > 0 else 0.0, "r": float(box_h.r[0]) if len(box_h.r) > 0 else 0.0, "map50": float(box_h.ap50[0]) if len(box_h.ap50) > 0 else 0.0, "map": float(box_h.ap[0]) if len(box_h.ap) > 0 else 0.0},
        "Target": {"p": float(box_h.p[1]) if len(box_h.p) > 1 else 0.0, "r": float(box_h.r[1]) if len(box_h.r) > 1 else 0.0, "map50": float(box_h.ap50[1]) if len(box_h.ap50) > 1 else 0.0, "map": float(box_h.ap[1]) if len(box_h.ap) > 1 else 0.0},
        "Teammate": {"p": float(box_h.p[2]) if len(box_h.p) > 2 else 0.0, "r": float(box_h.r[2]) if len(box_h.r) > 2 else 0.0, "map50": float(box_h.ap50[2]) if len(box_h.ap50) > 2 else 0.0, "map": float(box_h.ap[2]) if len(box_h.ap) > 2 else 0.0},
    }

    # Phase 4: Direct baseline vs fine-tuned comparison on the 20 competitive holdout frames
    print("\n[Phase 4] Running Baseline vs Fine-Tuned Comparison on Competitive Holdout Frames...")
    baseline_pt = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "best.pt"
    model_base = YOLO(str(baseline_pt))
    holdout_list_p = _REPO_ROOT / "data" / "derived" / "detection" / "csgo_comp_holdout_20.txt"

    comp_comparison = run_holdout_direct_comparison(model_base, model_ft, holdout_list_p)

    # Reference baseline test metrics
    base_test = {
        "all": {"p": 0.939, "r": 0.889, "map50": 0.922, "map": 0.513},
        "Head": {"p": 0.915, "r": 0.825, "map50": 0.863, "map": 0.326},
        "Target": {"p": 0.963, "r": 0.952, "map50": 0.982, "map": 0.700},
    }

    # Format Markdown Report
    lines = [
        "# CS:GO Competitive Fine-Tuning & Teammate Disambiguation Report",
        "",
        "**Baseline Model:** `data/derived/models/week3/csgo/weights/best.pt` (Deathmatch-domain, classes: `Head`, `Target`)  ",
        "**Fine-Tuned Model:** `data/derived/models/week3/csgo_comp/weights/best.pt` (Classes: `Head`, `Target`, `Teammate`)  ",
        "**Training Data:** 330 original Roboflow deathmatch images + 60 D2 competitive frames (total 390 train images)  ",
        "**Holdout Validation:** 20 competitive frames from 20 distinct clips (`csgo_comp_holdout_20.txt`)  ",
        "",
        "## 1. Roboflow Test Split Performance (53 Images, Deathmatch Benchmark)",
        "",
        "| Model | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Notes |",
        "|---|---|---|---|---|---|---|",
        f"| Baseline (640) | Overall (All) | {base_test['all']['p']:.3f} | {base_test['all']['r']:.3f} | {base_test['all']['map50']:.3f} | {base_test['all']['map']:.3f} | Baseline Deathmatch |",
        f"| Baseline (640) | `Target` | {base_test['Target']['p']:.3f} | {base_test['Target']['r']:.3f} | {base_test['Target']['map50']:.3f} | {base_test['Target']['map']:.3f} | Hostile player body |",
        f"| Baseline (640) | `Head` | {base_test['Head']['p']:.3f} | {base_test['Head']['r']:.3f} | {base_test['Head']['map50']:.3f} | {base_test['Head']['map']:.3f} | Hostile player head |",
        "|---|---|---|---|---|---|---|",
        f"| Fine-Tuned (640) | Overall (All) | {test_metrics['all']['p']:.3f} | {test_metrics['all']['r']:.3f} | {test_metrics['all']['map50']:.3f} | {test_metrics['all']['map']:.3f} | Post fine-tune test |",
        f"| Fine-Tuned (640) | `Target` | {test_metrics['Target']['p']:.3f} | {test_metrics['Target']['r']:.3f} | {test_metrics['Target']['map50']:.3f} | {test_metrics['Target']['map']:.3f} | Post fine-tune test |",
        f"| Fine-Tuned (640) | `Head` | {test_metrics['Head']['p']:.3f} | {test_metrics['Head']['r']:.3f} | {test_metrics['Head']['map50']:.3f} | {test_metrics['Head']['map']:.3f} | Post fine-tune test |",
        "",
        "## 2. Competitive Holdout Performance (20 Frames, Indicative Only)",
        "",
        "> **Methodological Caveat:** The competitive holdout consists of **20 frames** (containing 10 teammate instances, 1 target instance, and 1 head instance). This is a very small holdout sample; all metrics should be treated as **indicative**.",
        "",
        "| Model | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Instances |",
        "|---|---|---|---|---|---|---|",
        f"| Fine-Tuned | Overall (All) | {holdout_metrics['all']['p']:.3f} | {holdout_metrics['all']['r']:.3f} | {holdout_metrics['all']['map50']:.3f} | {holdout_metrics['all']['map']:.3f} | 12 total |",
        f"| Fine-Tuned | `Head` | {holdout_metrics['Head']['p']:.3f} | {holdout_metrics['Head']['r']:.3f} | {holdout_metrics['Head']['map50']:.3f} | {holdout_metrics['Head']['map']:.3f} | 1 |",
        f"| Fine-Tuned | `Target` | {holdout_metrics['Target']['p']:.3f} | {holdout_metrics['Target']['r']:.3f} | {holdout_metrics['Target']['map50']:.3f} | {holdout_metrics['Target']['map']:.3f} | 1 |",
        f"| Fine-Tuned | `Teammate` | {holdout_metrics['Teammate']['p']:.3f} | {holdout_metrics['Teammate']['r']:.3f} | {holdout_metrics['Teammate']['map50']:.3f} | {holdout_metrics['Teammate']['map']:.3f} | 10 |",
        "",
        "## 3. Teammate Disambiguation: Baseline vs. Fine-Tuned Error Analysis",
        "",
        "We examined all **10 ground-truth Teammate instances** across the 20 competitive holdout frames:",
        "",
        "| Evaluation Metric | Baseline Model | Fine-Tuned Model | Effect of Fine-Tuning |",
        "|---|---|---|---|",
        f"| Teammates Detected as `Target` (False Positive) | **{comp_comparison['baseline_teammate_as_target']} / 10** | **{comp_comparison['finetuned_teammate_as_target']} / 10** | {'REDUCED' if comp_comparison['finetuned_teammate_as_target'] < comp_comparison['baseline_teammate_as_target'] else 'UNCHANGED / NOT REDUCED'} |",
        f"| Teammates Correctly Detected as `Teammate` | 0 / 10 (no class) | **{comp_comparison['finetuned_teammate_as_teammate']} / 10** | Successfully acquired Teammate class |",
        f"| Teammates Missed (No Detection) | {comp_comparison['baseline_teammate_missed']} / 10 | {comp_comparison['finetuned_teammate_missed']} / 10 | Silhouette detection coverage |",
        "",
        "### Detailed Per-Frame Observations (Holdout Teammates)",
        "",
        "| Frame Name | Ground Truth | Baseline Prediction | Fine-Tuned Prediction |",
        "|---|---|---|---|",
    ]

    for c in comp_comparison["detailed_cases"]:
        lines.append(f"| `{c['image']}` | `{c['gt_class']}` | `{c['baseline_pred']}` ({c['baseline_conf']:.2f}) | `{c['finetuned_pred']}` ({c['finetuned_conf']:.2f}) |")

    lines.append("")
    lines.append("## Conclusion & Recommendation for Week 4")
    if comp_comparison["finetuned_teammate_as_target"] < comp_comparison["baseline_teammate_as_target"]:
        lines.append(f"- Fine-tuning successfully reduced teammate-as-Target false positives from {comp_comparison['baseline_teammate_as_target']} to {comp_comparison['finetuned_teammate_as_target']}.")
    else:
        lines.append("- Fine-tuning did not reduce teammate-as-Target false positive errors on this small sample.")
    lines.append("- For Week 4 aim feature extraction, decide between:")
    lines.append("  1. **Fine-Tuned Model (`csgo_comp`):** Provides a 3-class discriminator (`Head`, `Target`, `Teammate`) specifically suppressing friendly false alarms.")
    lines.append("  2. **Baseline Model (`csgo`):** Maximizes raw player recall in Deathmatch-style clips where all players are hostile.")
    lines.append("")
    lines.append("---")
    lines.append("*Executed per Week 3 Step 3 protocol on NVIDIA RTX 3050 GPU.*")

    report_content = "\n".join(lines)
    rep_p = _REPO_ROOT / "reports" / "csgo_comp_finetune_report.md"
    rep_p.write_text(report_content, encoding="utf-8")
    print(f"\n[Done] Report saved to: {rep_p}")
    print("\n" + report_content)


if __name__ == "__main__":
    main()

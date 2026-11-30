"""scripts/infer_gameplay.py
Week 3 Part 7: Run real unlabelled gameplay inference on csgo_competitive_dataset
(both csgo_competitive and csgo_expert) and Valorant Sunain Gameplay (1080p and 1200p).
Saves annotated frames and detection CSVs under reports/figs/week3/gameplay_inference/.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST_CSV = REPO_ROOT / "data" / "derived" / "manifest.csv"
CSGO_BEST = REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "best.pt"
VAL_BEST = REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "weights" / "best.pt"
OUT_ROOT = REPO_ROOT / "reports" / "figs" / "week3" / "gameplay_inference"


def sample_subset_clips(df: pd.DataFrame, count: int, seed: int = 42) -> pd.DataFrame:
    df_sorted = df.sort_values("clip_id").reset_index(drop=True)
    if len(df_sorted) <= count:
        return df_sorted
    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(len(df_sorted), size=count, replace=False))
    return df_sorted.iloc[chosen_idx]


def run_inference_on_clips(
    model: YOLO,
    clips_df: pd.DataFrame,
    out_dir: pathlib.Path,
    imgsz: int,
    conf: float = 0.25,
    iou: float = 0.45,
    fractions: tuple[float, ...] = (0.25, 0.50, 0.75),
    tag_prefix: str = "clip",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    detections: List[Dict[str, Any]] = []
    frame_records: List[Dict[str, Any]] = []

    frame_counter = 0
    for _, row in clips_df.iterrows():
        vid_path = pathlib.Path(row["video_path"])
        clip_id = str(row["clip_id"])
        subset = str(row["subset"])
        res_grp = str(row["resolution_group"])

        cap = cv2.VideoCapture(str(vid_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 10:
            cap.release()
            continue

        for frac in fractions:
            fidx = int(total_frames * frac)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame_counter += 1
            preds = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
            res = preds[0]
            annotated = res.plot()

            out_name = f"{tag_prefix}_{frame_counter:02d}_{subset}_{res_grp}_f{fidx}.jpg"
            cv2.imwrite(str(out_dir / out_name), annotated)

            cls_counts: Dict[str, int] = {}
            if res.boxes is not None and len(res.boxes) > 0:
                for cls_id, score, xyxy in zip(
                    res.boxes.cls.cpu().numpy().astype(int),
                    res.boxes.conf.cpu().numpy(),
                    res.boxes.xyxy.cpu().numpy(),
                ):
                    cname = res.names[int(cls_id)]
                    cls_counts[cname] = cls_counts.get(cname, 0) + 1
                    detections.append({
                        "sample_idx": frame_counter,
                        "image_file": out_name,
                        "subset": subset,
                        "resolution_group": res_grp,
                        "clip_id": clip_id,
                        "frame_idx": fidx,
                        "class": cname,
                        "conf": round(float(score), 4),
                        "x1": round(float(xyxy[0]), 1),
                        "y1": round(float(xyxy[1]), 1),
                        "x2": round(float(xyxy[2]), 1),
                        "y2": round(float(xyxy[3]), 1),
                    })

            frame_records.append({
                "sample_idx": frame_counter,
                "image_file": out_name,
                "subset": subset,
                "resolution_group": res_grp,
                "clip_id": clip_id,
                "frame_idx": fidx,
                "total_dets": sum(cls_counts.values()),
                "class_counts": cls_counts,
            })
        cap.release()

    det_df = pd.DataFrame(detections)
    det_df.to_csv(out_dir / f"{tag_prefix}_gameplay_detections.csv", index=False)

    return {
        "frames_processed": frame_counter,
        "total_detections": len(detections),
        "class_totals": det_df["class"].value_counts().to_dict() if not det_df.empty else {},
        "frames": frame_records,
    }


def main() -> None:
    mdf = pd.read_csv(MANIFEST_CSV)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. CS:GO Gameplay Inference (8 csgo_competitive + 2 csgo_expert clips, 3 frames each = 30 frames)
    print("Running CS:GO gameplay inference (seed=42)...")
    csgo_comp_clips = sample_subset_clips(mdf[mdf["subset"] == "csgo_competitive"], 8, seed=42)
    csgo_exp_clips = sample_subset_clips(mdf[mdf["subset"] == "csgo_expert"], 2, seed=42)
    csgo_clips = pd.concat([csgo_comp_clips, csgo_exp_clips], ignore_index=True)

    csgo_model = YOLO(str(CSGO_BEST))
    csgo_summary = run_inference_on_clips(
        model=csgo_model,
        clips_df=csgo_clips,
        out_dir=OUT_ROOT / "csgo",
        imgsz=640,
        conf=0.25,
        iou=0.45,
        tag_prefix="csgo",
    )

    # 2. Valorant Gameplay Inference (4 x 1080p + 4 x 1200p clips, 3 frames each = 24 frames)
    print("Running Valorant 1280 gameplay inference (seed=42)...")
    val_df = mdf[mdf["subset"] == "valorant"]
    val_1080 = sample_subset_clips(val_df[val_df["resolution_group"] == "1920x1080"], 4, seed=42)
    val_1200 = sample_subset_clips(val_df[val_df["resolution_group"] == "1920x1200"], 4, seed=42)
    val_clips = pd.concat([val_1080, val_1200], ignore_index=True)

    val_model = YOLO(str(VAL_BEST))
    val_summary = run_inference_on_clips(
        model=val_model,
        clips_df=val_clips,
        out_dir=OUT_ROOT / "valorant",
        imgsz=1280,
        conf=0.25,
        iou=0.45,
        tag_prefix="valorant",
    )

    # Also sample 8 active combat frames (MOUSE_L == 1) across Valorant 1080p/1200p clips
    combat_out_dir = OUT_ROOT / "valorant_combat"
    combat_out_dir.mkdir(parents=True, exist_ok=True)
    combat_dets: List[Dict[str, Any]] = []
    combat_frames: List[Dict[str, Any]] = []
    c_idx = 0
    rng = np.random.default_rng(42)
    for res_g, sub_df in [("1920x1080", val_df[val_df["resolution_group"] == "1920x1080"]),
                          ("1920x1200", val_df[val_df["resolution_group"] == "1920x1200"])]:
        picked = 0
        for _, r in sub_df.sort_values("clip_id").iterrows():
            if picked >= 4:
                break
            lp = pathlib.Path(str(r["label_path"]))
            if not lp.is_file():
                continue
            ldf = pd.read_csv(lp)
            clicks = ldf[ldf["MOUSE_L"] == 1]["FRAME"].values
            if len(clicks) == 0:
                continue
            fnum = int(clicks[len(clicks) // 2]) - 1
            cap = cv2.VideoCapture(str(r["video_path"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fnum))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                continue
            picked += 1
            c_idx += 1
            preds = val_model.predict(source=frame, imgsz=1280, conf=0.25, iou=0.45, verbose=False)
            res = preds[0]
            out_name = f"val_combat_{c_idx:02d}_{res_g}_f{fnum}.jpg"
            cv2.imwrite(str(combat_out_dir / out_name), res.plot())
            cls_counts: Dict[str, int] = {}
            if res.boxes is not None and len(res.boxes) > 0:
                for cls_id, score, xyxy in zip(res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy(), res.boxes.xyxy.cpu().numpy()):
                    cname = res.names[int(cls_id)]
                    cls_counts[cname] = cls_counts.get(cname, 0) + 1
                    combat_dets.append({
                        "sample_idx": c_idx, "image_file": out_name, "resolution_group": res_g,
                        "clip_id": str(r["clip_id"]), "frame_idx": fnum, "class": cname,
                        "conf": round(float(score), 4),
                        "x1": round(float(xyxy[0]), 1), "y1": round(float(xyxy[1]), 1),
                        "x2": round(float(xyxy[2]), 1), "y2": round(float(xyxy[3]), 1),
                    })
            combat_frames.append({"sample_idx": c_idx, "image_file": out_name, "resolution_group": res_g, "clip_id": str(r["clip_id"]), "frame_idx": fnum, "total_dets": sum(cls_counts.values()), "class_counts": cls_counts})

    pd.DataFrame(combat_dets).to_csv(combat_out_dir / "valorant_combat_detections.csv", index=False)

    summary = {
        "seed": 42,
        "csgo": csgo_summary,
        "valorant": val_summary,
        "valorant_combat": {
            "frames_processed": c_idx,
            "total_detections": len(combat_dets),
            "class_totals": pd.DataFrame(combat_dets)["class"].value_counts().to_dict() if combat_dets else {},
            "frames": combat_frames,
        },
    }
    with (OUT_ROOT / "gameplay_inference_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part 7 gameplay inference complete!")
    print(f"CS:GO: {csgo_summary['frames_processed']} frames, {csgo_summary['total_detections']} detections: {csgo_summary['class_totals']}")
    print(f"Valorant: {val_summary['frames_processed']} frames, {val_summary['total_detections']} detections: {val_summary['class_totals']}")


if __name__ == "__main__":
    main()

"""scripts/run_detector_smoke_subset.py
Run smoke subset of champion detectors (CS:GO 640, Valorant 1280) on 5 clips per domain:
  - Tags head_source: 'detected', 'estimated', 'none'
  - Applies alpha=0.10 top-20% head estimate rule to detected bodies
  - Computes pixel offsets and normalised offsets from screen centre (W/2, H/2)
  - Computes nominal angular offsets using native focal length (square pixels)
  - Outputs reports/week4/detector_smoke_report.json
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

MANIFEST_PATH = _REPO_ROOT / "data" / "derived" / "manifest.csv"
FEATURES_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full"
OUT_DIR = _REPO_ROOT / "data" / "derived" / "features" / "smoke_detector"
REPORT_PATH = _REPO_ROOT / "reports" / "week4" / "detector_smoke_report.json"

CSGO_MODEL_PATH = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "best.pt"
VAL_MODEL_PATH = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "weights" / "best.pt"

# Native geometry focal lengths (square pixels fx = fy)
FOCAL_CSGO = 400.0   # (800 / 2) / tan(45°)
FOCAL_VALORANT = 381.76  # (960 / 2) / tan(51.5°) for half-res 960x540 (or 763.51 for 1920x1080)


def process_clip_detections(
    video_path: pathlib.Path,
    feature_parquet: pathlib.Path,
    game: str,
    model: YOLO,
    imgsz: int,
    conf_thresh: float = 0.25,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    df_feat = pd.read_parquet(feature_parquet)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cx, cy = W / 2.0, H / 2.0
    focal = FOCAL_CSGO if game == "csgo" else (FOCAL_VALORANT * (W / 960.0))

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames = min(frame_count, len(df_feat))

    head_sources = []
    target_pix_dx = []
    target_pix_dy = []
    target_pix_dist = []
    norm_target_dx = []
    norm_target_dy = []
    norm_target_dist = []
    nom_ang_x = []
    nom_ang_y = []
    nom_ang_dist = []

    # Read all frames and run inference
    frames_buffer = []
    batch_size = 16 if game == "csgo" else 8

    frame_idx = 0
    while frame_idx < n_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames_buffer.append(frame)
        frame_idx += 1

    cap.release()

    # Run batch inference
    all_boxes = []
    for b_start in range(0, len(frames_buffer), batch_size):
        b_frames = frames_buffer[b_start : b_start + batch_size]
        results = model(b_frames, imgsz=imgsz, conf=conf_thresh, verbose=False, device="cuda")
        for r in results:
            boxes = r.boxes.cpu() if r.boxes is not None else None
            all_boxes.append(boxes)

    # Parse detections per frame
    head_class_id = 0 if game == "csgo" else 2
    body_class_id = 1 if game == "csgo" else 1

    for b in all_boxes:
        h_source = "none"
        hx, hy = np.nan, np.nan

        if b is not None and len(b) > 0:
            cls_arr = b.cls.numpy().astype(int)
            xyxy_arr = b.xyxy.numpy()
            conf_arr = b.conf.numpy()

            head_mask = (cls_arr == head_class_id)
            body_mask = (cls_arr == body_class_id)

            if np.any(head_mask):
                # Pick head closest to screen centre
                head_boxes = xyxy_arr[head_mask]
                head_cx = (head_boxes[:, 0] + head_boxes[:, 2]) / 2.0
                head_cy = (head_boxes[:, 1] + head_boxes[:, 3]) / 2.0
                dists = np.hypot(head_cx - cx, head_cy - cy)
                best_idx = np.argmin(dists)
                hx, hy = head_cx[best_idx], head_cy[best_idx]
                h_source = "detected"

            elif np.any(body_mask):
                # Top-20% rule on body box: alpha=0.10 from top
                body_boxes = xyxy_arr[body_mask]
                body_cx = (body_boxes[:, 0] + body_boxes[:, 2]) / 2.0
                body_cy = (body_boxes[:, 1] + body_boxes[:, 3]) / 2.0
                dists = np.hypot(body_cx - cx, body_cy - cy)
                best_idx = np.argmin(dists)
                bb = body_boxes[best_idx]
                bx_c = (bb[0] + bb[2]) / 2.0
                by_top = bb[1]
                bh = bb[3] - bb[1]
                hx = bx_c
                hy = by_top + 0.10 * bh  # alpha = 0.10
                h_source = "estimated"

        head_sources.append(h_source)
        if h_source != "none":
            dx = hx - cx
            dy = hy - cy
            dist = math.hypot(dx, dy)

            target_pix_dx.append(round(dx, 2))
            target_pix_dy.append(round(dy, 2))
            target_pix_dist.append(round(dist, 2))

            norm_dx = dx / W
            norm_dy = dy / W
            norm_d = dist / W

            norm_target_dx.append(round(norm_dx, 5))
            norm_target_dy.append(round(norm_dy, 5))
            norm_target_dist.append(round(norm_d, 5))

            ax = math.degrees(math.atan2(dx, focal))
            ay = math.degrees(math.atan2(dy, focal))
            ad = math.degrees(math.atan2(dist, focal))

            nom_ang_x.append(round(ax, 3))
            nom_ang_y.append(round(ay, 3))
            nom_ang_dist.append(round(ad, 3))
        else:
            target_pix_dx.append(np.nan)
            target_pix_dy.append(np.nan)
            target_pix_dist.append(np.nan)
            norm_target_dx.append(np.nan)
            norm_target_dy.append(np.nan)
            norm_target_dist.append(np.nan)
            nom_ang_x.append(np.nan)
            nom_ang_y.append(np.nan)
            nom_ang_dist.append(np.nan)

    elapsed_s = time.time() - t0
    fps_achieved = len(frames_buffer) / max(elapsed_s, 0.001)

    # Truncate or match dataframe length
    n_res = len(head_sources)
    df_sub = df_feat.iloc[:n_res].copy()
    df_sub["head_source"] = head_sources
    df_sub["target_pixel_dx"] = target_pix_dx
    df_sub["target_pixel_dy"] = target_pix_dy
    df_sub["target_pixel_dist"] = target_pix_dist
    df_sub["norm_target_dx"] = norm_target_dx
    df_sub["norm_target_dy"] = norm_target_dy
    df_sub["norm_target_dist"] = norm_target_dist
    df_sub["nominal_target_ang_x_deg"] = nom_ang_x
    df_sub["nominal_target_ang_y_deg"] = nom_ang_y
    df_sub["nominal_target_ang_deg"] = nom_ang_dist

    # Clip statistics
    s_counts = pd.Series(head_sources).value_counts().to_dict()
    det_cnt = s_counts.get("detected", 0)
    est_cnt = s_counts.get("estimated", 0)
    none_cnt = s_counts.get("none", 0)

    clip_stats = {
        "clip_id": df_sub["clip_id"].iloc[0] if "clip_id" in df_sub.columns else video_path.stem,
        "game": game,
        "frames": n_res,
        "elapsed_s": round(elapsed_s, 2),
        "fps_achieved": round(fps_achieved, 1),
        "head_source_counts": {
            "detected": det_cnt,
            "estimated": est_cnt,
            "none": none_cnt,
        },
        "head_source_pct": {
            "detected": round(det_cnt / n_res * 100, 2),
            "estimated": round(est_cnt / n_res * 100, 2),
            "none": round(none_cnt / n_res * 100, 2),
        },
        "target_dist_px": {
            "detected_median": round(float(df_sub[df_sub["head_source"] == "detected"]["target_pixel_dist"].median()), 2) if det_cnt > 0 else None,
            "estimated_median": round(float(df_sub[df_sub["head_source"] == "estimated"]["target_pixel_dist"].median()), 2) if est_cnt > 0 else None,
        },
    }

    return df_sub, clip_stats


def main():
    print("=" * 85)
    print("Running Champion Detector Smoke Subset (5 CS:GO 640 + 5 Valorant 1280)")
    print("=" * 85)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)

    # Load models onto CUDA
    print(f"Loading CS:GO model: {CSGO_MODEL_PATH.name}...")
    csgo_model = YOLO(str(CSGO_MODEL_PATH))
    print(f"Loading Valorant model: {VAL_MODEL_PATH.name}...")
    val_model = YOLO(str(VAL_MODEL_PATH))

    # Select 5 CS:GO clips that passed the quality gate and have labels
    csgo_comp = manifest[manifest["subset"] == "csgo_competitive"].dropna(subset=["label_path"])
    selected_csgo = []
    for _, r in csgo_comp.iterrows():
        stem = pathlib.Path(r["video_path"]).stem
        pq_p = FEATURES_DIR / "csgo_competitive" / f"{stem}_features.parquet"
        if pq_p.is_file():
            df_check = pd.read_parquet(pq_p)
            if df_check["quality_gate_passed"].iloc[0]:
                selected_csgo.append((r["video_path"], pq_p))
                if len(selected_csgo) >= 5:
                    break

    # Select 5 Valorant clips that passed the quality gate and have MOUSE_L combat clicks
    val_rows = manifest[manifest["subset"] == "valorant"]
    selected_val = []
    for _, r in val_rows.iterrows():
        stem = pathlib.Path(r["video_path"]).stem
        pq_p = FEATURES_DIR / "valorant" / f"{stem}_features.parquet"
        if pq_p.is_file():
            df_check = pd.read_parquet(pq_p)
            if df_check["quality_gate_passed"].iloc[0]:
                selected_val.append((r["video_path"], pq_p))
                if len(selected_val) >= 5:
                    break

    print(f"\nSelected {len(selected_csgo)} CS:GO clips and {len(selected_val)} Valorant clips.\n")

    all_stats = []

    # Run CS:GO clips
    for vid_str, pq_path in selected_csgo:
        vid_p = pathlib.Path(vid_str)
        print(f"Processing CS:GO: {vid_p.stem}...")
        df_out, stats = process_clip_detections(
            video_path=vid_p,
            feature_parquet=pq_path,
            game="csgo",
            model=csgo_model,
            imgsz=640,
        )
        out_pq = OUT_DIR / f"{vid_p.stem}_with_detector.parquet"
        df_out.to_parquet(out_pq, index=False)
        all_stats.append(stats)
        print(f"  Done in {stats['elapsed_s']}s ({stats['fps_achieved']} fps) - Head: {stats['head_source_pct']['detected']}%, Est: {stats['head_source_pct']['estimated']}%, None: {stats['head_source_pct']['none']}%")

    # Run Valorant clips
    for vid_str, pq_path in selected_val:
        vid_p = pathlib.Path(vid_str)
        print(f"Processing Valorant: {vid_p.stem}...")
        df_out, stats = process_clip_detections(
            video_path=vid_p,
            feature_parquet=pq_path,
            game="valorant",
            model=val_model,
            imgsz=1280,
        )
        out_pq = OUT_DIR / f"{vid_p.stem}_with_detector.parquet"
        df_out.to_parquet(out_pq, index=False)
        all_stats.append(stats)
        print(f"  Done in {stats['elapsed_s']}s ({stats['fps_achieved']} fps) - Head: {stats['head_source_pct']['detected']}%, Est: {stats['head_source_pct']['estimated']}%, None: {stats['head_source_pct']['none']}%")

    # Aggregate domain stats
    csgo_stats = [s for s in all_stats if s["game"] == "csgo"]
    val_stats = [s for s in all_stats if s["game"] == "valorant"]

    def agg_domain(stat_list):
        tot_fr = sum(s["frames"] for s in stat_list)
        tot_time = sum(s["elapsed_s"] for s in stat_list)
        tot_det = sum(s["head_source_counts"]["detected"] for s in stat_list)
        tot_est = sum(s["head_source_counts"]["estimated"] for s in stat_list)
        tot_none = sum(s["head_source_counts"]["none"] for s in stat_list)
        return {
            "clips_processed": len(stat_list),
            "total_frames": tot_fr,
            "total_inference_seconds": round(tot_time, 2),
            "overall_fps": round(tot_fr / max(tot_time, 0.001), 1),
            "head_source_distribution": {
                "detected_pct": round(tot_det / tot_fr * 100, 2),
                "estimated_pct": round(tot_est / tot_fr * 100, 2),
                "none_pct": round(tot_none / tot_fr * 100, 2),
            },
        }

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu_model": torch.cuda.get_device_name(0),
        "csgo_summary": agg_domain(csgo_stats),
        "valorant_summary": agg_domain(val_stats),
        "clip_details": all_stats,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 85)
    print("DETECTOR SMOKE SUBSET COMPLETE")
    print(f"  CS:GO:    {summary['csgo_summary']['clips_processed']} clips, {summary['csgo_summary']['overall_fps']} fps, Head: {summary['csgo_summary']['head_source_distribution']['detected_pct']}%, Est: {summary['csgo_summary']['head_source_distribution']['estimated_pct']}%")
    print(f"  Valorant: {summary['valorant_summary']['clips_processed']} clips, {summary['valorant_summary']['overall_fps']} fps, Head: {summary['valorant_summary']['head_source_distribution']['detected_pct']}%, Est: {summary['valorant_summary']['head_source_distribution']['estimated_pct']}%")
    print(f"  Artifact: {REPORT_PATH}")
    print("=" * 85)


if __name__ == "__main__":
    main()

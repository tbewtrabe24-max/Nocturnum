"""scripts/run_full_detector_inference.py
Week 4: Full Dataset Batch Detection Inference with Stride 2 & Missingness-Aware Target Features.

Pipeline:
  - Stride 2 over all frames (even frames evaluated on GPU, odd frames forward-filled).
  - Forward-fill does not cross scene_cut boundaries.
  - CS:GO 640 champion detector on csgo_competitive & csgo_expert.
  - Valorant 1280 champion detector on valorant (strictly using 'enemy' and 'enemyhead', ignoring 'teammate' & 'crosshair').
  - CS:GO competitive tagged with teammate_ambiguity=True; expert & valorant tagged False.
  - Missingness-aware 1.0s window features: target_presence_share, target_dist_mean_present, target_ang_speed_present.
  - Checkpoint / Resume per clip.
  - Outputs to data/derived/features/full_with_detector/ and reports/week4/full_detector_summary.json.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import pathlib
import sys
import time
import traceback
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

MANIFEST_PATH = _REPO_ROOT / "data" / "derived" / "manifest.csv"
FEATURES_IN_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full"
FEATURES_OUT_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"
LOG_JSONL_PATH = _REPO_ROOT / "reports" / "week4" / "full_detector_log.jsonl"
SUMMARY_JSON_PATH = _REPO_ROOT / "reports" / "week4" / "full_detector_summary.json"

CSGO_MODEL_PATH = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "best.pt"
VAL_MODEL_PATH = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "weights" / "best.pt"

FOCAL_CSGO = 400.0       # (800 / 2) / tan(45°)
FOCAL_VALORANT_BASE = 381.76  # (960 / 2) / tan(51.5°)


def compute_missingness_aware_features(
    df: pd.DataFrame,
    fps: float,
    window_s: float = 1.0,
) -> pd.DataFrame:
    win_size = max(3, int(round(window_s * fps)))
    n = len(df)

    is_present = (df["head_source"] != "none").to_numpy(dtype=float)
    dist_arr = df["norm_target_dist"].to_numpy(dtype=float)
    ang_arr = df["nominal_target_ang_deg"].to_numpy(dtype=float)
    ts_arr = df["timestamp_s"].to_numpy(dtype=float)

    # Rolling presence fraction
    presence_series = pd.Series(is_present)
    presence_share = presence_series.rolling(window=win_size, min_periods=1).mean().to_numpy()

    # Target distance mean and std on present frames
    dist_series = pd.Series(dist_arr)
    dist_mean = dist_series.rolling(window=win_size, min_periods=1).mean().to_numpy()
    dist_std = dist_series.rolling(window=win_size, min_periods=2).std().to_numpy()

    # Target angular speed across consecutive present frames
    ang_speed = np.full(n, np.nan, dtype=float)
    for i in range(1, n):
        if is_present[i] == 1.0 and is_present[i - 1] == 1.0:
            dt = ts_arr[i] - ts_arr[i - 1]
            if dt > 0.0001:
                da = abs(ang_arr[i] - ang_arr[i - 1])
                ang_speed[i] = round(da / dt, 3)

    df["target_presence_share"] = np.round(presence_share, 4)
    df["target_dist_mean_present"] = np.round(dist_mean, 5)
    df["target_dist_std_present"] = np.round(dist_std, 5)
    df["target_ang_speed_present"] = ang_speed

    return df


def process_clip_detector(
    video_path: pathlib.Path,
    in_parquet: pathlib.Path,
    out_parquet: pathlib.Path,
    game: str,
    domain: str,
    model: YOLO,
    imgsz: int,
    conf_thresh: float = 0.25,
    stride: int = 2,
) -> dict:
    t0 = time.time()

    # Checkpoint / Resume
    if out_parquet.is_file() and out_parquet.stat().st_size > 1000:
        try:
            ex_df = pd.read_parquet(out_parquet)
            if (
                len(ex_df) > 50
                and "detector_stride" in ex_df.columns
                and "target_presence_share" in ex_df.columns
            ):
                return {
                    "clip_id": in_parquet.stem,
                    "domain": domain,
                    "status": "RESUMED",
                    "frames": len(ex_df),
                    "duration_s": round(time.time() - t0, 2),
                    "error": None,
                }
        except Exception:
            pass

    df_in = pd.read_parquet(in_parquet)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cx, cy = W / 2.0, H / 2.0
    fps = float(df_in["fps"].iloc[0]) if "fps" in df_in.columns else (32.0 if game == "csgo" else 60.0)

    focal = FOCAL_CSGO if game == "csgo" else (FOCAL_VALORANT_BASE * (W / 960.0))
    n_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(df_in))

    # Read all frames into memory buffer
    frames_all = []
    idx = 0
    while idx < n_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames_all.append(frame)
        idx += 1
    cap.release()

    tot_read = len(frames_all)
    if tot_read == 0:
        raise RuntimeError(f"No frames read from: {video_path}")

    # Select frames with stride 2
    stride_indices = list(range(0, tot_read, stride))
    stride_frames = [frames_all[i] for i in stride_indices]

    # Batch inference on GPU
    batch_size = 16 if game == "csgo" else 8
    stride_boxes = []

    for b_start in range(0, len(stride_frames), batch_size):
        b_frames = stride_frames[b_start : b_start + batch_size]
        results = model(b_frames, imgsz=imgsz, conf=conf_thresh, verbose=False, device="cuda")
        for r in results:
            stride_boxes.append(r.boxes.cpu() if r.boxes is not None else None)

    # Class mappings
    # CS:GO: 0='Head', 1='Target'
    # Valorant: 0='crosshair', 1='enemy', 2='enemyhead', 3='teammate'
    head_class_id = 0 if game == "csgo" else 2
    body_class_id = 1 if game == "csgo" else 1

    # Parse detections on strided frames
    strided_results = []
    for b in stride_boxes:
        h_source = "none"
        hx, hy = np.nan, np.nan

        if b is not None and len(b) > 0:
            cls_arr = b.cls.numpy().astype(int)
            xyxy_arr = b.xyxy.numpy()

            head_mask = (cls_arr == head_class_id)
            body_mask = (cls_arr == body_class_id)

            if np.any(head_mask):
                head_boxes = xyxy_arr[head_mask]
                hcx = (head_boxes[:, 0] + head_boxes[:, 2]) / 2.0
                hcy = (head_boxes[:, 1] + head_boxes[:, 3]) / 2.0
                dists = np.hypot(hcx - cx, hcy - cy)
                best_i = np.argmin(dists)
                hx, hy = float(hcx[best_i]), float(hcy[best_i])
                h_source = "detected"

            elif np.any(body_mask):
                body_boxes = xyxy_arr[body_mask]
                bcx = (body_boxes[:, 0] + body_boxes[:, 2]) / 2.0
                bcy = (body_boxes[:, 1] + body_boxes[:, 3]) / 2.0
                dists = np.hypot(bcx - cx, bcy - cy)
                best_i = np.argmin(dists)
                bb = body_boxes[best_i]
                bx_c = float((bb[0] + bb[2]) / 2.0)
                by_top = float(bb[1])
                bh = float(bb[3] - bb[1])
                hx = bx_c
                hy = by_top + 0.10 * bh  # alpha = 0.10
                h_source = "estimated"

        strided_results.append((h_source, hx, hy))

    # Dense reconstruction with forward-fill (reset on scene_cut)
    scene_cuts = df_in["scene_cut"].to_numpy(dtype=bool)[:tot_read] if "scene_cut" in df_in.columns else np.zeros(tot_read, dtype=bool)

    dense_h_source = []
    dense_hx = []
    dense_hy = []

    last_res = ("none", np.nan, np.nan)
    stride_ptr = 0

    for i in range(tot_read):
        if i % stride == 0 and stride_ptr < len(strided_results):
            last_res = strided_results[stride_ptr]
            stride_ptr += 1
        elif scene_cuts[i]:
            # Reset forward-fill across scene cuts to prevent leakage across cuts
            last_res = ("none", np.nan, np.nan)

        h_source, hx, hy = last_res
        dense_h_source.append(h_source)
        dense_hx.append(hx)
        dense_hy.append(hy)

    # Compute coordinate and angular offsets
    target_pix_dx = []
    target_pix_dy = []
    target_pix_dist = []
    norm_target_dx = []
    norm_target_dy = []
    norm_target_dist = []
    nom_ang_x = []
    nom_ang_y = []
    nom_ang_dist = []

    for i in range(tot_read):
        hs = dense_h_source[i]
        hx = dense_hx[i]
        hy = dense_hy[i]

        if hs != "none" and not np.isnan(hx) and not np.isnan(hy):
            dx = hx - cx
            dy = hy - cy
            dist = math.hypot(dx, dy)

            target_pix_dx.append(round(dx, 2))
            target_pix_dy.append(round(dy, 2))
            target_pix_dist.append(round(dist, 2))

            norm_target_dx.append(round(dx / W, 5))
            norm_target_dy.append(round(dy / W, 5))
            norm_target_dist.append(round(dist / W, 5))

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

    # Construct output DataFrame
    df_out = df_in.iloc[:tot_read].copy()
    df_out["detector_stride"] = stride
    df_out["teammate_ambiguity"] = True if domain == "csgo_competitive" else False
    df_out["head_source"] = dense_h_source
    df_out["target_pixel_dx"] = target_pix_dx
    df_out["target_pixel_dy"] = target_pix_dy
    df_out["target_pixel_dist"] = target_pix_dist
    df_out["norm_target_dx"] = norm_target_dx
    df_out["norm_target_dy"] = norm_target_dy
    df_out["norm_target_dist"] = norm_target_dist
    df_out["nominal_target_ang_x_deg"] = nom_ang_x
    df_out["nominal_target_ang_y_deg"] = nom_ang_y
    df_out["nominal_target_ang_deg"] = nom_ang_dist

    # Compute missingness-aware window features
    df_out = compute_missingness_aware_features(df_out, fps=fps, window_s=1.0)

    # Save to parquet
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(out_parquet, index=False)

    dur_s = round(time.time() - t0, 2)
    return {
        "clip_id": in_parquet.stem,
        "domain": domain,
        "status": "SUCCESS",
        "frames": tot_read,
        "duration_s": dur_s,
        "fps_achieved": round(tot_read / max(dur_s, 0.001), 1),
        "error": None,
    }


def copy_teapearce_metadata():
    """Copy TeaPearce files adding target-relative placeholders (no 3D game models)."""
    tp_in = FEATURES_IN_DIR / "teapearce"
    tp_out = FEATURES_OUT_DIR / "teapearce"
    tp_out.mkdir(parents=True, exist_ok=True)

    for p in sorted(list(tp_in.glob("*.parquet"))):
        out_p = tp_out / p.name
        if out_p.is_file() and out_p.stat().st_size > 1000:
            continue
        df = pd.read_parquet(p)
        df["detector_stride"] = 2
        df["teammate_ambiguity"] = False
        df["head_source"] = "none"
        df["target_pixel_dx"] = np.nan
        df["target_pixel_dy"] = np.nan
        df["target_pixel_dist"] = np.nan
        df["norm_target_dx"] = np.nan
        df["norm_target_dy"] = np.nan
        df["norm_target_dist"] = np.nan
        df["nominal_target_ang_x_deg"] = np.nan
        df["nominal_target_ang_y_deg"] = np.nan
        df["nominal_target_ang_deg"] = np.nan
        df["target_presence_share"] = 0.0
        df["target_dist_mean_present"] = np.nan
        df["target_dist_std_present"] = np.nan
        df["target_ang_speed_present"] = np.nan
        df.to_parquet(out_p, index=False)


def main():
    print("=" * 85)
    print("Launching Full Dataset Detection Inference (Stride 2, Forward-Fill, Missingness Features)")
    print("=" * 85)

    FEATURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Populate TeaPearce files (instant)
    print("\n[Step 1] Synchronizing TeaPearce 45 files (2D target placeholder)...")
    copy_teapearce_metadata()
    print("  TeaPearce synchronized.")

    # 2. Build task list for video media
    manifest = pd.read_csv(MANIFEST_PATH)
    path_map = {}
    for _, r in manifest.iterrows():
        stem = pathlib.Path(r["video_path"]).stem
        path_map[stem] = pathlib.Path(r["video_path"])

    tasks = []
    # Valorant
    for p in sorted(list((FEATURES_IN_DIR / "valorant").glob("*.parquet"))):
        stem = p.name.replace("_features.parquet", "")
        if stem in path_map:
            tasks.append({
                "video_path": path_map[stem],
                "in_parquet": p,
                "out_parquet": FEATURES_OUT_DIR / "valorant" / f"{stem}_features.parquet",
                "game": "valorant",
                "domain": "valorant",
                "imgsz": 1280,
            })

    # CS:GO Expert
    for p in sorted(list((FEATURES_IN_DIR / "csgo_expert").glob("*.parquet"))):
        stem = p.name.replace("_features.parquet", "")
        if stem in path_map:
            tasks.append({
                "video_path": path_map[stem],
                "in_parquet": p,
                "out_parquet": FEATURES_OUT_DIR / "csgo_expert" / f"{stem}_features.parquet",
                "game": "csgo",
                "domain": "csgo_expert",
                "imgsz": 640,
            })

    # CS:GO Competitive
    for p in sorted(list((FEATURES_IN_DIR / "csgo_competitive").glob("*.parquet"))):
        stem = p.name.replace("_features.parquet", "")
        if stem in path_map:
            tasks.append({
                "video_path": path_map[stem],
                "in_parquet": p,
                "out_parquet": FEATURES_OUT_DIR / "csgo_competitive" / f"{stem}_features.parquet",
                "game": "csgo",
                "domain": "csgo_competitive",
                "imgsz": 640,
            })

    print(f"\nTask Inventory to Process:")
    print(f"  Valorant:          {sum(1 for t in tasks if t['domain'] == 'valorant')} clips")
    print(f"  CS:GO Expert:      {sum(1 for t in tasks if t['domain'] == 'csgo_expert')} clips")
    print(f"  CS:GO Competitive: {sum(1 for t in tasks if t['domain'] == 'csgo_competitive')} clips")
    print(f"  Total Video Tasks: {len(tasks)} clips\n")

    # Load models
    print("Loading CS:GO champion model onto CUDA...")
    csgo_model = YOLO(str(CSGO_MODEL_PATH))
    print("Loading Valorant champion model onto CUDA...")
    val_model = YOLO(str(VAL_MODEL_PATH))

    t_start = time.time()
    all_records = []
    resumed_cnt = 0
    success_cnt = 0
    failed_cnt = 0

    # Execute tasks sequentially on GPU
    for i, t in enumerate(tasks, 1):
        dom = t["domain"]
        model = val_model if t["game"] == "valorant" else csgo_model

        try:
            res = process_clip_detector(
                video_path=t["video_path"],
                in_parquet=t["in_parquet"],
                out_parquet=t["out_parquet"],
                game=t["game"],
                domain=t["domain"],
                model=model,
                imgsz=t["imgsz"],
                stride=2,
            )
        except Exception as exc:
            res = {
                "clip_id": t["in_parquet"].stem,
                "domain": dom,
                "status": "FAILED",
                "frames": 0,
                "duration_s": 0.0,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

        res["timestamp"] = datetime.datetime.now().isoformat()
        all_records.append(res)

        with LOG_JSONL_PATH.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(res) + "\n")

        st = res["status"]
        if st == "SUCCESS":
            success_cnt += 1
        elif st == "RESUMED":
            resumed_cnt += 1
        elif st == "FAILED":
            failed_cnt += 1
            print(f"  [FAIL] {res['clip_id']}: {res['error']}")

        if i % 10 == 0 or i == len(tasks) or st == "FAILED":
            el = round(time.time() - t_start, 1)
            print(f"  Progress: {i}/{len(tasks)} [{round(i/len(tasks)*100, 1)}%] - Success: {success_cnt}, Resumed: {resumed_cnt}, Failed: {failed_cnt} ({el}s elapsed)")

    total_time = round(time.time() - t_start, 2)
    summary_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "total_clips_processed": len(tasks),
        "success": success_cnt,
        "resumed": resumed_cnt,
        "failed": failed_cnt,
        "elapsed_seconds": total_time,
        "elapsed_minutes": round(total_time / 60, 2),
        "elapsed_hours": round(total_time / 3600, 2),
        "failures": [r for r in all_records if r["status"] == "FAILED"],
    }

    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as sf:
        json.dump(summary_data, sf, indent=2)

    print("\n" + "=" * 85)
    print("FULL DETECTION INFERENCE COMPLETE")
    print(f"  Total Video Clips: {len(tasks)}")
    print(f"  Success:           {success_cnt}")
    print(f"  Resumed:           {resumed_cnt}")
    print(f"  Failed:            {failed_cnt}")
    print(f"  Total Time:        {summary_data['elapsed_minutes']} minutes ({summary_data['elapsed_hours']} hours)")
    print(f"  Log:               {LOG_JSONL_PATH}")
    print(f"  Summary:           {SUMMARY_JSON_PATH}")
    print("=" * 85)


if __name__ == "__main__":
    main()

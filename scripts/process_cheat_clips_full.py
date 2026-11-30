"""scripts/process_cheat_clips_full.py
Executes Week 5 Step 3 full provisional processing on all cheat clips:
1. Canonical width resizing (CS:GO 800 px, Valorant 960 px, cv2.INTER_AREA).
2. Frame deduplication & true dt calculation for clips with > 10% duplicate pairs.
3. Domain-specific ROI slicing on optical flow fields:
   - CS:GO 16:9: (0.20, 0.70, 0.22, 0.78)
   - Valorant: (0.25, 0.72, 0.25, 0.75)
4. Quality flags & gate (static_period, low_texture, scene_cut, spectator_segment).
5. YOLO detector inference (stride 2, forward-fill) for clean-overlay clips;
   kinematics-only gating for ESP / menu clips.
6. Window assembly (2s & 4s windows, 50% overlap, >= 50% moving frames).
7. Window cap of 35 windows per clip, sampled evenly with seed 42.
8. CS2 exploratory isolation for cheat_csgo_04.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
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

from src.nocturnum.features import (
    MODEL_INPUT_KINEMATIC_FEATURES,
    MODEL_INPUT_TARGET_FEATURES,
    MODEL_INPUT_FEATURES,
    FORBIDDEN_DOMAIN_COLUMNS,
)
from scripts.extract_scalar_flow_features import (
    FLOW_PARAMS_CSGO,
    FLOW_PARAMS_VALORANT,
    V_FLOOR_NORM,
    REVERSAL_THRESH_DEG_S,
    REVERSAL_WINDOW_SEC,
)

CSV_PATH = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
FEATURES_DIR = _REPO_ROOT / "data" / "derived" / "features" / "cheat"
WINDOWS_DIR = _REPO_ROOT / "data" / "derived" / "windows_cheat"
LOGS_DIR = _REPO_ROOT / "reports" / "week5"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

CSGO_MODEL_PATH = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "best.pt"
VAL_MODEL_PATH = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "weights" / "best.pt"

ROI_CSGO_16X9 = (0.20, 0.70, 0.22, 0.78)
ROI_VALORANT = (0.25, 0.72, 0.25, 0.75)

CANONICAL_W_CSGO = 800
CANONICAL_W_VALORANT = 960

# Clips with confirmed/likely ESP or Menus (produce kinematics only)
KINEMATICS_ONLY_CLIPS = {
    "cheat_valorant_01",
    "cheat_valorant_02",
    "cheat_valorant_04",
    "cheat_valorant_05",
    "cheat_valorant_06",
    "cheat_valorant_08",
    "cheat_valorant_10",
    "cheat_csgo_03",
}

# Clips with > 10% duplicate frame pairs
COLLAPSE_DUPLICATES_CLIPS = {
    "cheat_csgo_05",
    "cheat_csgo_06",
    "cheat_csgo_08",
    "cheat_csgo_10",
    "cheat_csgo_11",
    "cheat_valorant_01",
    "cheat_valorant_09",
    "cheat_valorant_10",
}


def get_source_group(clip_id: str, local_filename: str) -> str:
    if clip_id in ["cheat_csgo_08", "cheat_csgo_11"]:
        return "cluster_flush_4_7"
    if "flush" in local_filename.lower():
        return f"unverified_flush_{clip_id}"
    return clip_id


def extract_clip_features_dedup(
    video_path: pathlib.Path,
    game: str,
    clip_id: str,
    collapse_dups: bool,
    kinematics_only: bool,
    yolo_model: YOLO | None = None,
) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    container_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.0

    proc_w = CANONICAL_W_CSGO if game in ["csgo", "cs2"] else CANONICAL_W_VALORANT
    proc_h = int(round(orig_h * (proc_w / orig_w)))
    scale_factor = proc_w / float(orig_w)

    # Focal lengths per game geometry
    if game in ["csgo", "cs2"]:
        fx = 0.375 * proc_w  # Hor+ 106.26 deg
        fy = fx
        roi_fracs = ROI_CSGO_16X9
        flow_params = FLOW_PARAMS_CSGO
    else:
        fx = (proc_w / 2.0) / math.tan(math.radians(103.0 / 2.0))  # Native 103 deg
        fy = fx
        roi_fracs = ROI_VALORANT
        flow_params = FLOW_PARAMS_VALORANT

    y1, y2 = int(roi_fracs[0] * proc_h), int(roi_fracs[1] * proc_h)
    x1, x2 = int(roi_fracs[2] * proc_w), int(roi_fracs[3] * proc_w)

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Empty video {video_path}")

    prev_res = cv2.resize(prev, (proc_w, proc_h), interpolation=cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_LINEAR)
    prev_g = cv2.cvtColor(prev_res, cv2.COLOR_BGR2GRAY)

    rows = []
    raw_frame_idx = 1
    last_unique_raw_idx = 0
    unique_seq_idx = 0

    scene_cut_times = []
    raw_frame_idx = 1

    while True:
        ret, curr = cap.read()
        if not ret or curr is None:
            break

        curr_res = cv2.resize(curr, (proc_w, proc_h), interpolation=cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_LINEAR)
        curr_g = cv2.cvtColor(curr_res, cv2.COLOR_BGR2GRAY)

        # Check duplicate frame if collapse_dups is enabled
        frame_diff = float(np.mean(np.abs(curr_g.astype(float) - prev_g.astype(float))))
        if collapse_dups and frame_diff < 0.5:
            # Duplicate frame: skip flow computation, advance raw counter
            raw_frame_idx += 1
            continue

        # True dt calculation
        if collapse_dups:
            delta_frames = raw_frame_idx - last_unique_raw_idx
            dt = delta_frames / container_fps
        else:
            dt = 1.0 / container_fps

        dt = max(dt, 0.0001)

        # 1. Quality flags
        roi_curr = curr_g[y1:y2, x1:x2]
        lap_var = float(cv2.Laplacian(roi_curr, cv2.CV_64F).var())
        low_texture = bool(lap_var < 30.0)

        mean_diff = abs(float(np.mean(curr_g)) - float(np.mean(prev_g)))
        scene_cut = bool(mean_diff > 25.0)

        # 2. Farneback flow on full canonical frame
        fl = cv2.calcOpticalFlowFarneback(prev_g, curr_g, None, **flow_params)
        roi_fl = fl[y1:y2, x1:x2]

        # Sobel texture filtering within ROI
        grad = np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 0, 1))
        tex_mask = grad > 5.0

        u = -roi_fl[..., 0]
        v = -roi_fl[..., 1]
        eval_u = u[tex_mask] if np.sum(tex_mask) > 100 else u
        eval_v = v[tex_mask] if np.sum(tex_mask) > 100 else v

        med_dx = float(np.median(eval_u))
        med_dy = float(np.median(eval_v))
        mag = math.sqrt(med_dx**2 + med_dy**2)

        if mag > 0.25 * proc_w:
            scene_cut = True

        norm_dx = med_dx / float(proc_w)
        norm_dy = med_dy / float(proc_w)
        norm_mag = mag / float(proc_w)

        # Angular speeds
        ang_vx = math.degrees(math.atan(med_dx / fx)) / dt
        ang_vy = math.degrees(math.atan(med_dy / fy)) / dt
        ang_speed = math.degrees(math.atan(mag / fx)) / dt

        static_period = bool(norm_mag < V_FLOOR_NORM)

        ts_s = round(raw_frame_idx / container_fps, 4)
        if scene_cut:
            scene_cut_times.append(ts_s)

        estimator_tag = f"{game}_w{flow_params['winsize']}_p{flow_params['poly_n']}_s{flow_params['poly_sigma']}"

        rows.append({
            "clip_id": clip_id,
            "game": game,
            "raw_frame_index": raw_frame_idx,
            "seq_frame_index": unique_seq_idx,
            "timestamp_s": ts_s,
            "dt": round(dt, 5),
            "flow_estimator": estimator_tag,
            "scale_factor": round(scale_factor, 4),
            "canonical_resolution": f"{proc_w}x{proc_h}",
            "norm_med_dx": norm_dx,
            "norm_med_dy": norm_dy,
            "norm_mag": norm_mag,
            "nominal_ang_speed_deg_s": ang_speed,
            "nominal_ang_vel_x_deg_s": ang_vx,
            "nominal_ang_vel_y_deg_s": ang_vy,
            "low_texture": low_texture,
            "scene_cut": scene_cut,
            "static_period": static_period,
            # YOLO fields initialized
            "head_source": "none",
            "norm_target_dist": np.nan,
            "nominal_target_ang_deg": np.nan,
        })

        unique_seq_idx += 1
        last_unique_raw_idx = raw_frame_idx
        raw_frame_idx += 1
        prev_g = curr_g

    cap.release()

    if len(rows) == 0:
        raise RuntimeError(f"No frames processed for {video_path}")

    df = pd.DataFrame(rows)
    n = len(df)

    # 3. Spectator segment extension rule: cluster of >= 5 cuts within 10s extends to clip end
    spectator_flags = np.zeros(n, dtype=bool)
    if len(scene_cut_times) >= 5:
        earliest_cluster_onset = None
        for i in range(len(scene_cut_times) - 4):
            if (scene_cut_times[i + 4] - scene_cut_times[i]) <= 10.0:
                earliest_cluster_onset = scene_cut_times[i]
                break
        if earliest_cluster_onset is not None:
            spectator_flags = (df["timestamp_s"] >= earliest_cluster_onset).to_numpy()
    df["spectator_segment"] = spectator_flags

    # 4. Compute kinematic derivatives & standardized within-clip ratios
    v = df["norm_mag"].to_numpy(dtype=float)
    dx = df["norm_med_dx"].to_numpy(dtype=float)
    dy = df["norm_med_dy"].to_numpy(dtype=float)
    dts = df["dt"].to_numpy(dtype=float)
    ang_vx = df["nominal_ang_vel_x_deg_s"].to_numpy(dtype=float)

    acc = np.zeros(n, dtype=float)
    acc[1:] = np.abs(np.diff(v)) / dts[1:]

    jerk = np.zeros(n, dtype=float)
    jerk[2:] = np.abs(np.diff(acc[1:])) / dts[2:]

    denom_v = np.maximum(v, V_FLOOR_NORM)
    jerk_over_vel = jerk / denom_v
    log_jerk_over_vel = np.log1p(jerk_over_vel)

    # Clean moving frames for baseline statistics
    clean_moving = (~df["static_period"]) & (~df["low_texture"]) & (~df["scene_cut"]) & (~df["spectator_segment"])
    if np.sum(clean_moving) > 10:
        clean_v = v[clean_moving]
        clean_dx = dx[clean_moving]
        clean_dy = dy[clean_moving]
    else:
        clean_v, clean_dx, clean_dy = v, dx, dy

    clip_med_v = max(float(np.median(clean_v)), V_FLOOR_NORM)
    clip_mu_v = float(np.mean(clean_v))
    clip_std_v = max(float(np.std(clean_v)), V_FLOOR_NORM)

    clip_mu_dx = float(np.mean(clean_dx))
    clip_std_dx = max(float(np.std(clean_dx)), V_FLOOR_NORM)
    clip_mu_dy = float(np.mean(clean_dy))
    clip_std_dy = max(float(np.std(clean_dy)), V_FLOOR_NORM)

    peak_over_med = v / clip_med_v
    # 10s rolling max
    win_10s_frames = max(3, int(round(10.0 * (1.0 / np.median(dts)))))
    rolling_max_10s = pd.Series(v).rolling(window=win_10s_frames, min_periods=1, center=True).max().to_numpy()
    rolling_max_over_med_10s = rolling_max_10s / clip_med_v

    # Physical directional reversal rate per second
    rev_flags = np.zeros(n, dtype=float)
    for i in range(1, n):
        if abs(ang_vx[i]) >= REVERSAL_THRESH_DEG_S and abs(ang_vx[i - 1]) >= REVERSAL_THRESH_DEG_S:
            if np.sign(ang_vx[i]) != np.sign(ang_vx[i - 1]):
                rev_flags[i] = 1.0

    win_1s_frames = max(3, int(round(1.0 * (1.0 / np.median(dts)))))
    rolling_rev_rate = pd.Series(rev_flags).rolling(window=win_1s_frames, min_periods=1, center=True).mean().to_numpy() * (1.0 / np.median(dts))

    # Standardized z-scores
    z_v = (v - clip_mu_v) / clip_std_v
    z_dx = (dx - clip_mu_dx) / clip_std_dx
    z_dy = (dy - clip_mu_dy) / clip_std_dy

    df["clip_acc"] = np.round(acc, 5)
    df["clip_jerk"] = np.round(jerk, 5)
    df["clip_log_jerk_over_vel"] = np.round(log_jerk_over_vel, 4)
    df["clip_peak_over_med"] = np.round(peak_over_med, 4)
    df["clip_max_over_med"] = np.round(rolling_max_over_med_10s, 4)
    df["clip_reversal_rate"] = np.round(rolling_rev_rate, 4)
    df["clip_zscore_vel"] = np.round(z_v, 4)
    df["clip_zscore_dx"] = np.round(z_dx, 4)
    df["clip_zscore_dy"] = np.round(z_dy, 4)

    # 5. Object Detection (YOLO) with Stride 2 & Forward Fill
    if not kinematics_only and yolo_model is not None:
        cap_yolo = cv2.VideoCapture(str(video_path))
        # Stride 2 inference
        stride_boxes = {}
        frame_cursor = 0
        while True:
            ret_y, frame_y = cap_yolo.read()
            if not ret_y or frame_y is None:
                break
            if frame_cursor % 2 == 0:
                # Run YOLO inference
                res_y = yolo_model.predict(
                    source=frame_y,
                    conf=0.25,
                    device="cuda:0" if torch.cuda.is_available() else "cpu",
                    verbose=False,
                )[0]
                stride_boxes[frame_cursor] = res_y.boxes
            frame_cursor += 1
        cap_yolo.release()

        # Map bounding boxes to dataframe rows
        h_orig, w_orig = orig_h, orig_w
        center_x, center_y = w_orig / 2.0, h_orig / 2.0

        for idx_row, r_row in df.iterrows():
            raw_f = int(r_row["raw_frame_index"])
            # Nearest even stride
            stride_f = (raw_f // 2) * 2
            boxes = stride_boxes.get(stride_f)

            if boxes is not None and len(boxes) > 0:
                # Find nearest enemy target
                best_dist = float("inf")
                best_head = None
                best_source = "none"

                for b in boxes:
                    cls_id = int(b.cls[0])
                    cls_name = yolo_model.names[cls_id]

                    # Filter class
                    if game in ["csgo", "cs2"]:
                        # CS:GO model: 0: Head, 1: Target
                        xyxy = b.xyxy[0].cpu().numpy()
                        if cls_name == "Head":
                            hx, hy = (xyxy[0] + xyxy[2]) / 2.0, (xyxy[1] + xyxy[3]) / 2.0
                            dist = math.hypot(hx - center_x, hy - center_y)
                            if dist < best_dist:
                                best_dist = dist
                                best_head = (hx, hy)
                                best_source = "detected"
                        elif cls_name == "Target" and best_source != "detected":
                            # Top-20% estimate fallback
                            bx, by1, by2 = (xyxy[0] + xyxy[2]) / 2.0, xyxy[1], xyxy[3]
                            hy = by1 + 0.10 * (by2 - by1)
                            dist = math.hypot(bx - center_x, hy - center_y)
                            if dist < best_dist:
                                best_dist = dist
                                best_head = (bx, hy)
                                best_source = "estimated"
                    elif game == "valorant":
                        # Strictly enemy and enemyhead
                        if cls_name in ["enemy", "enemyhead"]:
                            xyxy = b.xyxy[0].cpu().numpy()
                            if cls_name == "enemyhead":
                                hx, hy = (xyxy[0] + xyxy[2]) / 2.0, (xyxy[1] + xyxy[3]) / 2.0
                                dist = math.hypot(hx - center_x, hy - center_y)
                                if dist < best_dist:
                                    best_dist = dist
                                    best_head = (hx, hy)
                                    best_source = "detected"
                            elif cls_name == "enemy" and best_source != "detected":
                                bx, by1, by2 = (xyxy[0] + xyxy[2]) / 2.0, xyxy[1], xyxy[3]
                                hy = by1 + 0.10 * (by2 - by1)
                                dist = math.hypot(bx - center_x, hy - center_y)
                                if dist < best_dist:
                                    best_dist = dist
                                    best_head = (bx, hy)
                                    best_source = "estimated"

                if best_head is not None:
                    df.at[idx_row, "head_source"] = best_source
                    df.at[idx_row, "norm_target_dist"] = round(best_dist / float(w_orig), 5)
                    ang_deg = math.degrees(math.atan(best_dist / fx))
                    df.at[idx_row, "nominal_target_ang_deg"] = round(ang_deg, 3)

    # Compute frame-level target_ang_speed_present
    ang_target = df["nominal_target_ang_deg"].to_numpy(dtype=float)
    present_target = (df["head_source"] != "none").to_numpy(dtype=bool)
    tgt_ang_speed = np.full(n, np.nan, dtype=float)
    for i in range(1, n):
        if present_target[i] and present_target[i - 1]:
            dt_pair = dts[i]
            if dt_pair > 0.0001:
                da = abs(ang_target[i] - ang_target[i - 1])
                tgt_ang_speed[i] = round(da / dt_pair, 3)
    df["target_ang_speed_present"] = tgt_ang_speed

    return df


def assemble_cheat_windows(
    df_features: pd.DataFrame,
    clip_id: str,
    source_group: str,
    game: str,
    window_s: float,
    step_s: float,
    cap_max: int = 35,
    seed: int = 42,
) -> pd.DataFrame:
    """Assembles sliding windows with 50% overlap, gates, and caps to 35 evenly sampled windows."""
    ts = df_features["timestamp_s"].to_numpy(dtype=float)
    max_ts = ts[-1]
    min_ts = ts[0]

    window_records = []
    w_start = min_ts

    while (w_start + window_s) <= max_ts:
        w_end = w_start + window_s
        mask = (ts >= w_start) & (ts < w_end)
        w_df = df_features[mask]

        if len(w_df) >= 10:
            n_w = len(w_df)
            moving_count = np.sum((~w_df["static_period"]) & (~w_df["low_texture"]) & (~w_df["scene_cut"]))
            moving_frac = moving_count / float(n_w)

            # Exclusion checks
            has_spectator = bool(w_df["spectator_segment"].any())
            fails_gate = bool(moving_frac < 0.50)

            if not has_spectator and not fails_gate:
                # Compute Tier-1 Kinematic Features
                rec = {
                    "clip_id": clip_id,
                    "source_group": source_group,
                    "game": game,
                    "window_duration_s": window_s,
                    "window_start_s": round(w_start, 3),
                    "window_end_s": round(w_end, 3),
                    "n_frames": n_w,
                    "moving_fraction": round(moving_frac, 4),
                    "scale_factor": float(w_df["scale_factor"].iloc[0]),
                    # Kinematic features
                    "clip_log_jerk_over_vel_mean": round(float(w_df["clip_log_jerk_over_vel"].mean()), 5),
                    "clip_log_jerk_over_vel_std": round(float(w_df["clip_log_jerk_over_vel"].std()), 5),
                    "clip_acc_mean": round(float(w_df["clip_acc"].mean()), 5),
                    "clip_acc_std": round(float(w_df["clip_acc"].std()), 5),
                    "clip_acc_p95": round(float(np.percentile(w_df["clip_acc"], 95)), 5),
                    "clip_jerk_mean": round(float(w_df["clip_jerk"].mean()), 5),
                    "clip_jerk_std": round(float(w_df["clip_jerk"].std()), 5),
                    "clip_jerk_p95": round(float(np.percentile(w_df["clip_jerk"], 95)), 5),
                    "clip_peak_over_med_mean": round(float(w_df["clip_peak_over_med"].mean()), 5),
                    "clip_peak_over_med_p95": round(float(np.percentile(w_df["clip_peak_over_med"], 95)), 5),
                    "clip_max_over_med": round(float(w_df["clip_max_over_med"].mean()), 5),
                    "clip_zscore_vel_mean": round(float(w_df["clip_zscore_vel"].mean()), 5),
                    "clip_zscore_vel_std": round(float(w_df["clip_zscore_vel"].std()), 5),
                    "clip_zscore_dx_mean": round(float(w_df["clip_zscore_dx"].mean()), 5),
                    "clip_zscore_dy_mean": round(float(w_df["clip_zscore_dy"].mean()), 5),
                    "norm_med_dx_mean": round(float(w_df["norm_med_dx"].mean()), 5),
                    "norm_med_dy_mean": round(float(w_df["norm_med_dy"].mean()), 5),
                    "norm_mag_mean": round(float(w_df["norm_mag"].mean()), 5),
                    "norm_mag_std": round(float(w_df["norm_mag"].std()), 5),
                    "norm_mag_p95": round(float(np.percentile(w_df["norm_mag"], 95)), 5),
                    "nominal_ang_speed_mean": round(float(w_df["nominal_ang_speed_deg_s"].mean()), 4),
                    "nominal_ang_speed_median": round(float(w_df["nominal_ang_speed_deg_s"].median()), 4),
                    "nominal_ang_speed_p95": round(float(np.percentile(w_df["nominal_ang_speed_deg_s"], 95)), 4),
                    "reversal_rate_per_sec": round(float(w_df["clip_reversal_rate"].mean()), 4),
                }

                # Diagnostic head source metadata
                frac_det = round(float(np.mean(w_df["head_source"] == "detected")), 4)
                frac_est = round(float(np.mean(w_df["head_source"] == "estimated")), 4)
                frac_none = round(float(np.mean(w_df["head_source"] == "none")), 4)
                rec["head_source_detected_frac"] = frac_det
                rec["head_source_estimated_frac"] = frac_est
                rec["head_source_none_frac"] = frac_none

                # Missingness-aware target features
                present_mask = w_df["head_source"] != "none"
                presence_share = float(np.mean(present_mask))
                rec["target_presence_share"] = round(presence_share, 4)

                if presence_share > 0:
                    dists = w_df.loc[present_mask, "norm_target_dist"]
                    angs = w_df.loc[present_mask, "nominal_target_ang_deg"]
                    rec["target_dist_mean_present"] = round(float(dists.mean()), 5)
                    rec["target_dist_p95_present"] = round(float(np.percentile(dists, 95)), 5)
                    rec["nominal_target_ang_deg_mean"] = round(float(angs.mean()), 4)

                    valid_spds = w_df.loc[present_mask, "target_ang_speed_present"].dropna()
                    rec["target_ang_speed_present"] = round(float(valid_spds.mean()), 3) if len(valid_spds) > 0 else np.nan
                else:
                    rec["target_dist_mean_present"] = np.nan
                    rec["target_dist_p95_present"] = np.nan
                    rec["nominal_target_ang_deg_mean"] = np.nan
                    rec["target_ang_speed_present"] = np.nan

                rec["label"] = "cheat"
                rec["is_provisional"] = True

                window_records.append(rec)

        w_start += step_s

    if len(window_records) == 0:
        return pd.DataFrame()

    df_w = pd.DataFrame(window_records)

    # Even sampling cap to max 35 windows
    if len(df_w) > cap_max:
        # Divide into cap_max bins and sample evenly across the clip duration with fixed seed
        rng = np.random.default_rng(seed)
        bins = np.array_split(np.arange(len(df_w)), cap_max)
        indices = [int(rng.choice(b)) for b in bins]
        df_w = df_w.iloc[indices].reset_index(drop=True)

    return df_w


def main():
    print("=" * 85)
    print("Week 5 Step 3: Full Feature Extraction and Capped Window Dataset Assembly")
    print("=" * 85)

    with CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Initialize YOLO models
    print("\nLoading champion YOLO detector weights...")
    yolo_csgo = YOLO(str(CSGO_MODEL_PATH))
    yolo_val = YOLO(str(VAL_MODEL_PATH))
    print(f"  CS:GO Detector: {CSGO_MODEL_PATH.name}")
    print(f"  Valorant Detector: {VAL_MODEL_PATH.name}")

    summary_records = []
    all_2s_windows = []
    all_4s_windows = []
    cs2_2s_windows = []
    cs2_4s_windows = []

    for r in rows:
        cid = r["clip_id"]
        game = r["game"]
        fname = r["local_filename"]
        vpath = _REPO_ROOT / "data" / "cheat_clips" / game / fname

        sgroup = get_source_group(cid, fname)
        collapse_dups = bool(cid in COLLAPSE_DUPLICATES_CLIPS)
        kinematics_only = bool(cid in KINEMATICS_ONLY_CLIPS)

        is_cs2 = bool(cid == "cheat_csgo_04")
        effective_game = "cs2" if is_cs2 else game

        print(f"\nProcessing {cid} ({fname})...")
        print(f"  Game: {effective_game}, Group: {sgroup}, Collapse: {collapse_dups}, Kinematics Only: {kinematics_only}")

        # Choose detector
        yolo_mod = None
        if not kinematics_only:
            yolo_mod = yolo_csgo if effective_game in ["csgo", "cs2"] else yolo_val

        t0 = time.time()
        df_features = extract_clip_features_dedup(
            video_path=vpath,
            game=effective_game,
            clip_id=cid,
            collapse_dups=collapse_dups,
            kinematics_only=kinematics_only,
            yolo_model=yolo_mod,
        )

        elapsed = round(time.time() - t0, 2)
        print(f"  Extracted {len(df_features)} frames in {elapsed}s.")

        # Save features
        if is_cs2:
            out_feat_dir = FEATURES_DIR / "cs2_exploratory"
        else:
            out_feat_dir = FEATURES_DIR / game
        out_feat_dir.mkdir(parents=True, exist_ok=True)
        feat_path = out_feat_dir / f"{cid}_features.parquet"
        df_features.to_parquet(feat_path, index=False)

        # Assemble 2s windows
        df_w2 = assemble_cheat_windows(
            df_features, cid, sgroup, effective_game, window_s=2.0, step_s=1.0, cap_max=35, seed=42
        )
        # Assemble 4s windows
        df_w4 = assemble_cheat_windows(
            df_features, cid, sgroup, effective_game, window_s=4.0, step_s=2.0, cap_max=35, seed=42
        )

        n_w2 = len(df_w2)
        n_w4 = len(df_w4)
        print(f"  Windows: 2s = {n_w2}, 4s = {n_w4}")

        if is_cs2:
            if n_w2 > 0: cs2_2s_windows.append(df_w2)
            if n_w4 > 0: cs2_4s_windows.append(df_w4)
        else:
            if n_w2 > 0: all_2s_windows.append(df_w2)
            if n_w4 > 0: all_4s_windows.append(df_w4)

        summary_records.append({
            "clip_id": cid,
            "game": effective_game,
            "filename": fname,
            "source_group": sgroup,
            "frames_extracted": len(df_features),
            "kinematics_only": kinematics_only,
            "collapse_dups": collapse_dups,
            "windows_2s_count": n_w2,
            "windows_4s_count": n_w4,
            "processing_seconds": elapsed,
        })

    # Concatenate windows
    df_all_2s = pd.concat(all_2s_windows, ignore_index=True) if all_2s_windows else pd.DataFrame()
    df_all_4s = pd.concat(all_4s_windows, ignore_index=True) if all_4s_windows else pd.DataFrame()

    out_w2_path = WINDOWS_DIR / "windows_2s_cheat.parquet"
    out_w4_path = WINDOWS_DIR / "windows_4s_cheat.parquet"
    df_all_2s.to_parquet(out_w2_path, index=False)
    df_all_4s.to_parquet(out_w4_path, index=False)

    print("\n" + "=" * 85)
    print("CHEAT WINDOW DATASET ASSEMBLY COMPLETE:")
    print(f"2s Cheat Windows (excl. CS2): {len(df_all_2s)} rows -> {out_w2_path}")
    print(f"4s Cheat Windows (excl. CS2): {len(df_all_4s)} rows -> {out_w4_path}")

    # Save CS2 exploratory windows
    if cs2_2s_windows:
        df_cs2_2s = pd.concat(cs2_2s_windows, ignore_index=True)
        cs2_w2_path = WINDOWS_DIR / "cs2_exploratory" / "windows_2s_cs2.parquet"
        cs2_w2_path.parent.mkdir(parents=True, exist_ok=True)
        df_cs2_2s.to_parquet(cs2_w2_path, index=False)
        print(f"2s CS2 Exploratory Windows: {len(df_cs2_2s)} rows -> {cs2_w2_path}")

    if cs2_4s_windows:
        df_cs2_4s = pd.concat(cs2_4s_windows, ignore_index=True)
        cs2_w4_path = WINDOWS_DIR / "cs2_exploratory" / "windows_4s_cs2.parquet"
        cs2_w4_path.parent.mkdir(parents=True, exist_ok=True)
        df_cs2_4s.to_parquet(cs2_w4_path, index=False)
        print(f"4s CS2 Exploratory Windows: {len(df_cs2_4s)} rows -> {cs2_w4_path}")

    # Write summary report
    summary_path = LOGS_DIR / "cheat_dataset_processing_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "total_clips_processed": len(summary_records),
            "total_2s_windows": len(df_all_2s),
            "total_4s_windows": len(df_all_4s),
            "clips": summary_records,
        }, f, indent=2)
    print(f"Summary written to: {summary_path}")
    print("=" * 85)


if __name__ == "__main__":
    main()

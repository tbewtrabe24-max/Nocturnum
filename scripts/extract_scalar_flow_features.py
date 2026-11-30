"""scripts/extract_scalar_flow_features.py
Week 4 Part 4: Smoke Subset Batch Scalar Flow Feature Extraction (Whole Clips & Tuned Settings).

Updates applied per user directives:
1. Whole clips processed: removed 300 frame cap.
2. Uniform tuned Farneback flow settings across all three domains:
   pyr_scale=0.5, levels=5, winsize=25, iterations=3, poly_n=7, poly_sigma=1.5, flags=0.
3. Fixed epsilon-dominated features:
   - Robust velocity floor (v_floor = 0.0005 in normalized units, ~1.0 deg/s).
   - Excludes low_texture and scene_cut frames when calculating clip statistics (median, mean, std).
   - Provides robust ratio jerk / max(v, v_floor) and log-ratio log(1 + jerk / max(v, v_floor)).
   - peak_over_med = v / max(clip_median_v_valid, v_floor).
4. Rate-invariant features:
   - Reversal threshold in deg/s (omega_thresh = 10.0 deg/s), window in seconds (1.0 s).
   - Flow normalized by W on BOTH axes (norm_dx = dx/W, norm_dy = dy/W, norm_mag = mag/W).
5. Extended metadata: clip_id, game, source_stem, fps, frame_index, timestamp,
   flow_parameters and version tag, roi_coverage, low_texture flag, scene_cut/global_change flag.
6. Parallel processing using ProcessPoolExecutor across multiple CPU cores for rapid extraction.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import pathlib
import sys
import cv2
import h5py
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

VERSION_TAG = "week4_part04_smoke_v4_domain_poly_10swin_whole_clips"

# Per-domain flow parameters selected via controlled benchmark across 20 real frames:
# - CS:GO (800x600): winsize=25, levels=5, poly_n=7, poly_sigma=1.5 (tracks 60 px shifts with <1% error on textured combat)
# - Valorant (960x540 half-res): winsize=31, levels=5, poly_n=5, poly_sigma=1.1 (avoids flat-wall over-smoothing, 7-11% error vs 35% for p7)
# - TeaPearce (280x150): winsize=25, levels=5, poly_n=7, poly_sigma=1.5 (highest held-out r=0.6608, isotropy 0.7967, smooths over 8-bit macroblocks)
FLOW_PARAMS_CSGO = {
    "pyr_scale": 0.5,
    "levels": 5,
    "winsize": 25,
    "iterations": 3,
    "poly_n": 7,
    "poly_sigma": 1.5,
    "flags": 0,
}

FLOW_PARAMS_VALORANT = {
    "pyr_scale": 0.5,
    "levels": 5,
    "winsize": 31,
    "iterations": 3,
    "poly_n": 5,
    "poly_sigma": 1.1,
    "flags": 0,
}

FLOW_PARAMS_TEAPEARCE = {
    "pyr_scale": 0.5,
    "levels": 5,
    "winsize": 25,
    "iterations": 3,
    "poly_n": 7,
    "poly_sigma": 1.5,
    "flags": 0,
}

V_FLOOR_NORM = 0.0005  # Normalized velocity floor (~0.4 px on W=800, ~1.0 deg/s)
REVERSAL_THRESH_DEG_S = 10.0  # Rate-invariant reversal threshold in deg/s
REVERSAL_WINDOW_SEC = 1.0  # Rate-invariant reversal window in seconds


def compute_within_clip_ratios(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Compute within-clip ratio features with robust velocity floor and moving-frames-only baseline."""
    v = df["norm_mag"].to_numpy(dtype=float)
    dx = df["norm_med_dx"].to_numpy(dtype=float)
    dy = df["norm_med_dy"].to_numpy(dtype=float)
    ang_vx = df["nominal_ang_vel_x_deg_s"].to_numpy(dtype=float)
    low_tex = df["low_texture"].to_numpy(dtype=bool)
    scene_cut = df["scene_cut"].to_numpy(dtype=bool)
    static_period = df["static_period"].to_numpy(dtype=bool)
    n = len(df)

    acc = np.zeros(n, dtype=float)
    acc[1:] = np.abs(np.diff(v)) * fps

    jerk = np.zeros(n, dtype=float)
    jerk[2:] = np.abs(np.diff(acc[1:])) * fps

    denom_v = np.maximum(v, V_FLOOR_NORM)
    jerk_over_vel = jerk / denom_v
    log_jerk_over_vel = np.log1p(jerk_over_vel)

    # Compute clip baseline statistics on MOVING frames only (excluding static_period, low_texture, scene_cut)
    moving_mask = (~static_period) & (~low_tex) & (~scene_cut)
    if np.sum(moving_mask) > 10:
        clean_v = v[moving_mask]
        clean_dx = dx[moving_mask]
        clean_dy = dy[moving_mask]
    else:
        # Fallback if clip has very few moving frames
        fallback_mask = (~low_tex) & (~scene_cut)
        if np.sum(fallback_mask) > 10:
            clean_v = v[fallback_mask]
            clean_dx = dx[fallback_mask]
            clean_dy = dy[fallback_mask]
        else:
            clean_v = v
            clean_dx = dx
            clean_dy = dy

    clip_med_v = max(float(np.median(clean_v)), V_FLOOR_NORM)
    clip_mu_v = float(np.mean(clean_v))
    clip_std_v = max(float(np.std(clean_v)), V_FLOOR_NORM)

    clip_mu_dx = float(np.mean(clean_dx))
    clip_std_dx = max(float(np.std(clean_dx)), V_FLOOR_NORM)

    clip_mu_dy = float(np.mean(clean_dy))
    clip_std_dy = max(float(np.std(clean_dy)), V_FLOOR_NORM)

    peak_over_med = v / clip_med_v
    # Fixed 10-second rolling window max-over-median
    win_10s_frames = max(1, int(round(10.0 * fps)))
    rolling_max_10s = pd.Series(v).rolling(window=win_10s_frames, min_periods=1, center=True).max().to_numpy()
    rolling_max_over_med_10s = rolling_max_10s / clip_med_v

    # Directional Reversal Rate expressed in reversals per second
    rev_flags = np.zeros(n, dtype=float)
    for i in range(1, n):
        if abs(ang_vx[i]) >= REVERSAL_THRESH_DEG_S and abs(ang_vx[i - 1]) >= REVERSAL_THRESH_DEG_S:
            if np.sign(ang_vx[i]) != np.sign(ang_vx[i - 1]):
                rev_flags[i] = 1.0

    win_frames = max(3, int(round(REVERSAL_WINDOW_SEC * fps)))
    # Rolling mean in window gives reversals per frame; multiply by fps to yield reversals per second
    rolling_rev_per_sec = pd.Series(rev_flags).rolling(window=win_frames, min_periods=1, center=True).mean().to_numpy() * fps

    # Per-clip z-scores
    z_v = (v - clip_mu_v) / clip_std_v
    z_dx = (dx - clip_mu_dx) / clip_std_dx
    z_dy = (dy - clip_mu_dy) / clip_std_dy

    df["clip_acc"] = np.round(acc, 5)
    df["clip_jerk"] = np.round(jerk, 5)
    df["clip_jerk_over_vel"] = np.round(jerk_over_vel, 4)
    df["clip_log_jerk_over_vel"] = np.round(log_jerk_over_vel, 4)
    df["clip_peak_over_med"] = np.round(peak_over_med, 4)
    df["clip_max_over_med"] = np.round(rolling_max_over_med_10s, 4)
    df["clip_reversal_rate"] = np.round(rolling_rev_per_sec, 4)
    df["clip_zscore_vel"] = np.round(z_v, 4)
    df["clip_zscore_dx"] = np.round(z_dx, 4)
    df["clip_zscore_dy"] = np.round(z_dy, 4)

    return df


def extract_clip_flow_features(
    video_path: pathlib.Path,
    game: str,
    clip_id: str,
    fps: float,
    scale: float,
    roi_fracs: tuple[float, float, float, float],
    flow_params: dict,
    max_frames: int | None = None,
    label_path: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Extract scalar flow features for an entire video clip."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    proc_w = int(orig_w * scale)
    proc_h = int(orig_h * scale)

    hfov = 90.0 if game == "csgo" else 103.0
    fx = (proc_w / 2.0) / math.tan(math.radians(hfov) / 2.0)
    fy = fx

    y1_f, y2_f, x1_f, x2_f = roi_fracs
    y1, y2 = int(y1_f * proc_h), int(y2_f * proc_h)
    x1, x2 = int(x1_f * proc_w), int(x2_f * proc_w)
    roi_coverage = float((y2 - y1) * (x2 - x1)) / float(proc_w * proc_h)

    is_fire_arr = None
    if label_path and label_path.is_file():
        try:
            if game == "valorant":
                df_l = pd.read_csv(label_path)
                if "MOUSE_L" in df_l.columns:
                    is_fire_arr = df_l["MOUSE_L"].to_numpy(dtype=int)
            elif game == "csgo":
                df_l = pd.read_csv(label_path, sep="\t")
                if "is_fire" in df_l.columns:
                    raw_fire = df_l["is_fire"].to_numpy(dtype=int)
                    is_fire_arr = np.repeat(raw_fire, 2)
        except Exception:
            pass

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Empty video {video_path}")

    if scale != 1.0:
        prev = cv2.resize(prev, (proc_w, proc_h))
    prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    rows = []
    frame_idx = 1
    flow_json_str = json.dumps(flow_params)

    while True:
        if max_frames is not None and frame_idx >= max_frames:
            break

        ret, curr = cap.read()
        if not ret or curr is None:
            break

        if scale != 1.0:
            curr = cv2.resize(curr, (proc_w, proc_h))
        curr_g = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)

        roi_curr = curr_g[y1:y2, x1:x2]
        lap_var = float(cv2.Laplacian(roi_curr, cv2.CV_64F).var())
        low_texture = bool(lap_var < 30.0)

        mean_diff = abs(float(np.mean(curr_g)) - float(np.mean(prev_g)))
        scene_cut = bool(mean_diff > 25.0)

        fl = cv2.calcOpticalFlowFarneback(
            prev_g,
            curr_g,
            None,
            **flow_params,
        )

        roi_fl = fl[y1:y2, x1:x2]
        u = roi_fl[..., 0]
        v = roi_fl[..., 1]
        cam_u = -u
        cam_v = -v

        grad = np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 0, 1))
        tex_mask = grad > 5.0

        if np.sum(tex_mask) > 100:
            eval_u = cam_u[tex_mask]
            eval_v = cam_v[tex_mask]
        else:
            eval_u = cam_u
            eval_v = cam_v

        med_dx = float(np.median(eval_u))
        med_dy = float(np.median(eval_v))
        p25_dx = float(np.percentile(eval_u, 25))
        p75_dx = float(np.percentile(eval_u, 75))
        p25_dy = float(np.percentile(eval_v, 25))
        p75_dy = float(np.percentile(eval_v, 75))
        mag = math.sqrt(med_dx**2 + med_dy**2)

        if mag > 0.25 * proc_w:
            scene_cut = True

        norm_dx = med_dx / float(proc_w)
        norm_dy = med_dy / float(proc_w)
        norm_mag = mag / float(proc_w)

        ang_vx = math.degrees(math.atan(med_dx / fx)) * fps
        ang_vy = math.degrees(math.atan(med_dy / fy)) * fps
        ang_speed = math.degrees(math.atan(mag / fx)) * fps

        static_period = bool(norm_mag < V_FLOOR_NORM)

        fire_val = 0
        if is_fire_arr is not None and frame_idx < len(is_fire_arr):
            fire_val = int(is_fire_arr[frame_idx])

        estimator_tag = f"{game}_w{flow_params['winsize']}_p{flow_params['poly_n']}_s{flow_params['poly_sigma']}"

        rows.append({
            "clip_id": clip_id,
            "game": game,
            "source_stem": video_path.stem,
            "fps": fps,
            "frame_index": frame_idx,
            "timestamp_s": round(frame_idx / fps, 4),
            "flow_version": VERSION_TAG,
            "flow_estimator": estimator_tag,
            "flow_params": flow_json_str,
            "resolution_group": f"{proc_w}x{proc_h}",
            "roi_preset": "csgo_masked_central" if game == "csgo" else "central_50pct",
            "roi_coverage": round(roi_coverage, 4),
            "low_texture": low_texture,
            "scene_cut": scene_cut,
            "static_period": static_period,
            "flow_med_dx": round(med_dx, 4),
            "flow_med_dy": round(med_dy, 4),
            "flow_p25_dx": round(p25_dx, 4),
            "flow_p75_dx": round(p75_dx, 4),
            "flow_p25_dy": round(p25_dy, 4),
            "flow_p75_dy": round(p75_dy, 4),
            "flow_mag": round(mag, 4),
            "norm_med_dx": round(norm_dx, 6),
            "norm_med_dy": round(norm_dy, 6),
            "norm_mag": round(norm_mag, 6),
            "nominal_ang_vel_x_deg_s": round(ang_vx, 3),
            "nominal_ang_vel_y_deg_s": round(ang_vy, 3),
            "nominal_ang_speed_deg_s": round(ang_speed, 3),
            "is_fire": fire_val,
            "head_source": "none",
        })

        prev_g = curr_g
        frame_idx += 1

    cap.release()
    df = pd.DataFrame(rows)
    if not df.empty:
        df = compute_within_clip_ratios(df, fps)
    return df


def extract_teapearce_hdf5_features(
    hdf5_path: pathlib.Path,
    clip_id: str,
    max_frames: int | None = None,
    flow_params: dict | None = None,
) -> pd.DataFrame:
    """Extract scalar flow features for an entire TeaPearce HDF5 file using tuned settings."""
    fps = 16.0
    proc_w = 280
    proc_h = 150
    fx = 140.0
    fy = 140.0

    params = FLOW_PARAMS_TEAPEARCE if flow_params is None else flow_params
    y1, y2 = int(0.25 * proc_h), int(0.75 * proc_h)
    x1, x2 = int(0.25 * proc_w), int(0.75 * proc_w)
    roi_coverage = float((y2 - y1) * (x2 - x1)) / float(proc_w * proc_h)
    flow_json_str = json.dumps(params)
    estimator_tag = f"teapearce_w{params['winsize']}_p{params['poly_n']}_s{params['poly_sigma']}"

    rows = []
    with h5py.File(str(hdf5_path), "r") as f:
        x_keys = [k for k in f.keys() if k.startswith("frame_") and k.endswith("_x")]
        total_avail = len(x_keys)
        limit = total_avail if max_frames is None else min(total_avail, max_frames)

        for i in range(1, limit):
            prev_g = cv2.cvtColor(f[f"frame_{i-1}_x"][:], cv2.COLOR_BGR2GRAY)
            curr_g = cv2.cvtColor(f[f"frame_{i}_x"][:], cv2.COLOR_BGR2GRAY)

            roi_curr = curr_g[y1:y2, x1:x2]
            lap_var = float(cv2.Laplacian(roi_curr, cv2.CV_64F).var())
            low_texture = bool(lap_var < 30.0)
            mean_diff = abs(float(np.mean(curr_g)) - float(np.mean(prev_g)))
            scene_cut = bool(mean_diff > 25.0)

            # Full-frame flow, sampled in central ROI
            fl = cv2.calcOpticalFlowFarneback(
                prev_g,
                curr_g,
                None,
                **params,
            )

            roi_fl = fl[y1:y2, x1:x2]
            cam_u = -roi_fl[..., 0]
            cam_v = -roi_fl[..., 1]

            grad = np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 0, 1))
            tex_mask = grad > 5.0
            if np.sum(tex_mask) > 50:
                eval_u = cam_u[tex_mask]
                eval_v = cam_v[tex_mask]
            else:
                eval_u = cam_u
                eval_v = cam_v

            med_dx = float(np.median(eval_u))
            med_dy = float(np.median(eval_v))
            p25_dx = float(np.percentile(eval_u, 25))
            p75_dx = float(np.percentile(eval_u, 75))
            p25_dy = float(np.percentile(eval_v, 25))
            p75_dy = float(np.percentile(eval_v, 75))
            mag = math.sqrt(med_dx**2 + med_dy**2)

            if mag > 0.25 * proc_w:
                scene_cut = True

            norm_dx = med_dx / float(proc_w)
            norm_dy = med_dy / float(proc_w)
            norm_mag = mag / float(proc_w)

            ang_vx = math.degrees(math.atan(med_dx / fx)) * fps
            ang_vy = math.degrees(math.atan(med_dy / fy)) * fps
            ang_speed = math.degrees(math.atan(mag / fx)) * fps

            static_period = bool(norm_mag < V_FLOOR_NORM)

            y_vec = f[f"frame_{i-1}_y"][:]
            fire_val = int(y_vec[11] > 0.5) if len(y_vec) > 11 else 0

            rows.append({
                "clip_id": clip_id,
                "game": "teapearce",
                "source_stem": hdf5_path.stem,
                "fps": fps,
                "frame_index": i,
                "timestamp_s": round(i / fps, 4),
                "flow_version": VERSION_TAG,
                "flow_estimator": estimator_tag,
                "flow_params": flow_json_str,
                "resolution_group": f"{proc_w}x{proc_h}",
                "roi_preset": "central_50pct",
                "roi_coverage": round(roi_coverage, 4),
                "low_texture": low_texture,
                "scene_cut": scene_cut,
                "static_period": static_period,
                "flow_med_dx": round(med_dx, 4),
                "flow_med_dy": round(med_dy, 4),
                "flow_p25_dx": round(p25_dx, 4),
                "flow_p75_dx": round(p75_dx, 4),
                "flow_p25_dy": round(p25_dy, 4),
                "flow_p75_dy": round(p75_dy, 4),
                "flow_mag": round(mag, 4),
                "norm_med_dx": round(norm_dx, 6),
                "norm_med_dy": round(norm_dy, 6),
                "norm_mag": round(norm_mag, 6),
                "nominal_ang_vel_x_deg_s": round(ang_vx, 3),
                "nominal_ang_vel_y_deg_s": round(ang_vy, 3),
                "nominal_ang_speed_deg_s": round(ang_speed, 3),
                "is_fire": fire_val,
                "head_source": "none",
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = compute_within_clip_ratios(df, fps)
    return df


def _process_single_csgo(task_args: tuple) -> tuple[str, int]:
    vid_p, lbl_p, out_p = task_args
    cap = cv2.VideoCapture(str(vid_p))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Skip if already fully extracted in v3
    if out_p.is_file() and out_p.stat().st_size > 1000:
        try:
            existing_df = pd.read_parquet(out_p)
            if (
                len(existing_df) >= total_f - 2
                and "static_period" in existing_df.columns
                and existing_df["flow_version"].iloc[0] == VERSION_TAG
            ):
                return (vid_p.stem, len(existing_df))
        except Exception:
            pass

    c_id = f"csgo_comp_{vid_p.stem}"
    df_c = extract_clip_flow_features(
        video_path=vid_p,
        game="csgo",
        clip_id=c_id,
        fps=32.0,
        scale=1.0,
        roi_fracs=(0.20, 0.75, 0.20, 0.80),
        flow_params=FLOW_PARAMS_CSGO,
        max_frames=None,
        label_path=lbl_p,
    )
    df_c.to_parquet(out_p, index=False)
    return (vid_p.stem, len(df_c))


def _process_single_val(task_args: tuple) -> tuple[str, int]:
    vid_p, act_p, out_p = task_args
    cap = cv2.VideoCapture(str(vid_p))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if out_p.is_file() and out_p.stat().st_size > 1000:
        try:
            existing_df = pd.read_parquet(out_p)
            if (
                len(existing_df) >= total_f - 2
                and "static_period" in existing_df.columns
                and existing_df["flow_version"].iloc[0] == VERSION_TAG
            ):
                return (vid_p.stem, len(existing_df))
        except Exception:
            pass

    c_id = f"val_{vid_p.stem}"
    df_v = extract_clip_flow_features(
        video_path=vid_p,
        game="valorant",
        clip_id=c_id,
        fps=60.0,
        scale=0.5,
        roi_fracs=(0.25, 0.75, 0.25, 0.75),
        flow_params=FLOW_PARAMS_VALORANT,
        max_frames=None,
        label_path=act_p,
    )
    df_v.to_parquet(out_p, index=False)
    return (vid_p.stem, len(df_v))


def _process_single_tp(task_args: tuple) -> tuple[str, int]:
    hp, out_p = task_args
    if out_p.is_file() and out_p.stat().st_size > 1000:
        try:
            existing_df = pd.read_parquet(out_p)
            if (
                len(existing_df) >= 998
                and "static_period" in existing_df.columns
                and existing_df["flow_version"].iloc[0] == VERSION_TAG
            ):
                return (hp.stem, len(existing_df))
        except Exception:
            pass

    c_id = f"teapearce_{hp.stem}"
    df_t = extract_teapearce_hdf5_features(
        hdf5_path=hp,
        clip_id=c_id,
        max_frames=None,
    )
    df_t.to_parquet(out_p, index=False)
    return (hp.stem, len(df_t))


def main() -> None:
    print("=" * 75)
    print("Week 4 Part 4: Smoke Extraction (Whole Clips & Scaled Flow Settings)")
    print("=" * 75)

    out_base = _REPO_ROOT / "data" / "derived" / "features" / "week4_smoke"
    out_base.mkdir(parents=True, exist_ok=True)

    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)

    # 1. 20 CS:GO competitive exact-stem clips
    print("\n[Step 1] Extracting 20 CS:GO competitive clips (Whole Clips, 800x600 masked ROI)...")
    csgo_exact = manifest[manifest["label_pairing_method"] == "exact_stem"].head(20)
    csgo_dir = out_base / "csgo"
    csgo_dir.mkdir(parents=True, exist_ok=True)

    csgo_tasks = []
    for _, row in csgo_exact.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        lbl_p = pathlib.Path(row["label_path"])
        out_p = csgo_dir / f"{vid_p.stem}_features.parquet"
        csgo_tasks.append((vid_p, lbl_p, out_p))

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
        for stem, n_f in executor.map(_process_single_csgo, csgo_tasks):
            print(f"  CS:GO: {stem} -> {n_f} frames")

    # 2. 20 Valorant combat clips
    print("\n[Step 2] Extracting 20 Valorant combat clips (Whole Clips, half-res 960x540 central ROI)...")
    val_rows = manifest[manifest["subset"] == "valorant"]
    val_dir = out_base / "valorant"
    val_dir.mkdir(parents=True, exist_ok=True)

    val_tasks = []
    count = 0
    for _, row in val_rows.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        act_p = pathlib.Path(row["label_path"])
        if vid_p.is_file() and act_p.is_file():
            df_act = pd.read_csv(act_p)
            if "MOUSE_L" in df_act.columns and (df_act["MOUSE_L"] == 1).sum() > 0:
                out_p = val_dir / f"{vid_p.stem}_features.parquet"
                val_tasks.append((vid_p, act_p, out_p))
                count += 1
                if count >= 20:
                    break

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
        for stem, n_f in executor.map(_process_single_val, val_tasks):
            print(f"  Valorant: {stem} -> {n_f} frames")

    # 3. 5 TeaPearce HDF5 files
    print("\n[Step 3] Extracting 5 TeaPearce HDF5 files (Whole Clips, 280x150 central ROI)...")
    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))[:5]
    tp_dir = out_base / "teapearce"
    tp_dir.mkdir(parents=True, exist_ok=True)

    tp_tasks = []
    for hp in tp_files:
        out_p = tp_dir / f"{hp.stem}_features.parquet"
        tp_tasks.append((hp, out_p))

    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as executor:
        for stem, n_f in executor.map(_process_single_tp, tp_tasks):
            print(f"  TeaPearce: {stem} -> {n_f} frames")

    # 4. Load all files and compile distribution audit
    print("\n[Step 4] Compiling Feature Distribution Summary...")
    csgo_dfs = [pd.read_parquet(p) for p in sorted(list(csgo_dir.glob("*.parquet")))]
    val_dfs = [pd.read_parquet(p) for p in sorted(list(val_dir.glob("*.parquet")))]
    tp_dfs = [pd.read_parquet(p) for p in sorted(list(tp_dir.glob("*.parquet")))]

    csgo_all = pd.concat(csgo_dfs, ignore_index=True)
    val_all = pd.concat(val_dfs, ignore_index=True)
    tp_all = pd.concat(tp_dfs, ignore_index=True)

    def summarize_series(s: pd.Series) -> dict:
        return {
            "mean": round(float(s.mean()), 5),
            "std": round(float(s.std()), 5),
            "median": round(float(s.median()), 5),
            "p25": round(float(s.quantile(0.25)), 5),
            "p75": round(float(s.quantile(0.75)), 5),
            "p95": round(float(s.quantile(0.95)), 5),
        }

    def summarize_clip_max_over_med(dfs: list[pd.DataFrame]) -> dict:
        vals = [float(df["clip_max_over_med"].max()) for df in dfs if not df.empty]
        s = pd.Series(vals)
        return {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "p95": round(float(s.quantile(0.95)), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }

    distributions = {
        "csgo": {
            "total_clips": len(csgo_dfs),
            "total_frames": len(csgo_all),
            "zero_flow_frac": round(float((csgo_all["flow_mag"] == 0.0).mean()), 4),
            "static_period_pct": round(float(csgo_all["static_period"].mean() * 100), 2),
            "low_texture_pct": round(float(csgo_all["low_texture"].mean() * 100), 2),
            "scene_cut_pct": round(float(csgo_all["scene_cut"].mean() * 100), 2),
            "norm_mag": summarize_series(csgo_all["norm_mag"]),
            "norm_med_dx": summarize_series(csgo_all["norm_med_dx"]),
            "norm_med_dy": summarize_series(csgo_all["norm_med_dy"]),
            "nominal_ang_speed_deg_s": summarize_series(csgo_all["nominal_ang_speed_deg_s"]),
            "clip_jerk_over_vel": summarize_series(csgo_all["clip_jerk_over_vel"]),
            "clip_log_jerk_over_vel": summarize_series(csgo_all["clip_log_jerk_over_vel"]),
            "clip_peak_over_med": summarize_series(csgo_all["clip_peak_over_med"]),
            "per_clip_max_over_med": summarize_clip_max_over_med(csgo_dfs),
            "clip_reversal_rate": summarize_series(csgo_all["clip_reversal_rate"]),
        },
        "valorant": {
            "total_clips": len(val_dfs),
            "total_frames": len(val_all),
            "zero_flow_frac": round(float((val_all["flow_mag"] == 0.0).mean()), 4),
            "static_period_pct": round(float(val_all["static_period"].mean() * 100), 2),
            "low_texture_pct": round(float(val_all["low_texture"].mean() * 100), 2),
            "scene_cut_pct": round(float(val_all["scene_cut"].mean() * 100), 2),
            "norm_mag": summarize_series(val_all["norm_mag"]),
            "norm_med_dx": summarize_series(val_all["norm_med_dx"]),
            "norm_med_dy": summarize_series(val_all["norm_med_dy"]),
            "nominal_ang_speed_deg_s": summarize_series(val_all["nominal_ang_speed_deg_s"]),
            "clip_jerk_over_vel": summarize_series(val_all["clip_jerk_over_vel"]),
            "clip_log_jerk_over_vel": summarize_series(val_all["clip_log_jerk_over_vel"]),
            "clip_peak_over_med": summarize_series(val_all["clip_peak_over_med"]),
            "per_clip_max_over_med": summarize_clip_max_over_med(val_dfs),
            "clip_reversal_rate": summarize_series(val_all["clip_reversal_rate"]),
        },
        "teapearce": {
            "total_clips": len(tp_dfs),
            "total_frames": len(tp_all),
            "zero_flow_frac": round(float((tp_all["flow_mag"] == 0.0).mean()), 4),
            "static_period_pct": round(float(tp_all["static_period"].mean() * 100), 2),
            "low_texture_pct": round(float(tp_all["low_texture"].mean() * 100), 2),
            "scene_cut_pct": round(float(tp_all["scene_cut"].mean() * 100), 2),
            "norm_mag": summarize_series(tp_all["norm_mag"]),
            "norm_med_dx": summarize_series(tp_all["norm_med_dx"]),
            "norm_med_dy": summarize_series(tp_all["norm_med_dy"]),
            "nominal_ang_speed_deg_s": summarize_series(tp_all["nominal_ang_speed_deg_s"]),
            "clip_jerk_over_vel": summarize_series(tp_all["clip_jerk_over_vel"]),
            "clip_log_jerk_over_vel": summarize_series(tp_all["clip_log_jerk_over_vel"]),
            "clip_peak_over_med": summarize_series(tp_all["clip_peak_over_med"]),
            "per_clip_max_over_med": summarize_clip_max_over_med(tp_dfs),
            "clip_reversal_rate": summarize_series(tp_all["clip_reversal_rate"]),
        },
    }

    audit_summary = {
        "version_tag": VERSION_TAG,
        "scope": "Smoke Subset Batch Extraction - Whole Clips & Frame-Size-Scaled Settings (20 CS:GO, 20 Valorant, 5 TeaPearce HDF5)",
        "flow_estimators": {
            "csgo": "csgo_w25_p7_s1.5",
            "valorant": "valorant_w31_p5_s1.1",
            "teapearce": "teapearce_w25_p7_s1.5",
        },
        "estimator_scale_factors": {
            "description": "Empirical ratio mean(v_p5) / mean(v_p7) from same-clip comparison; stored as metadata, not applied to raw flow",
            "valorant_p5_over_p7": 1.2486,
            "csgo_p5_over_p7": 1.3782,
            "teapearce_p5_over_p7": 1.0072,
            "note": "Absolute speed is not directly comparable across games without accounting for the p5 vs p7 estimator scale factor",
        },
        "feature_schema": {
            "metadata": ["clip_id", "game", "source_stem", "fps", "frame_index", "timestamp_s", "flow_version", "flow_estimator", "flow_params", "resolution_group", "roi_preset", "roi_coverage", "low_texture", "scene_cut", "static_period"],
            "raw_flow": ["flow_med_dx", "flow_med_dy", "flow_p25_dx", "flow_p75_dx", "flow_p25_dy", "flow_p75_dy", "flow_mag"],
            "scale_invariant_primary": ["norm_med_dx", "norm_med_dy", "norm_mag"],
            "nominal_angular": ["nominal_ang_vel_x_deg_s", "nominal_ang_vel_y_deg_s", "nominal_ang_speed_deg_s"],
            "within_clip_ratios": ["clip_acc", "clip_jerk", "clip_jerk_over_vel", "clip_log_jerk_over_vel", "clip_peak_over_med", "clip_max_over_med", "clip_reversal_rate", "clip_zscore_vel", "clip_zscore_dx", "clip_zscore_dy"],
            "events_and_head": ["is_fire", "head_source"],
        },
        "distributions": distributions,
    }

    audit_path = _REPO_ROOT / "reports" / "week4" / "smoke_feature_distribution_audit.json"
    audit_path.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print(f"\n[Saved] Updated feature distribution audit written to: {audit_path}")


if __name__ == "__main__":
    main()

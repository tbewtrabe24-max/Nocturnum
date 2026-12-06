"""src/nocturnum/sequence_builder.py
Week 7 Part 1: Cadence-normalised per-window trajectory sequence builder.

Design guarantees:
- Strictly clean-only guard (`assert_no_cheat_path`) for Parts 0-3.
- Removes detected capture duplicates at ANY fraction while preserving near-static frames
  using the Step 4 stored-flow active-bracketed near-zero dip signature.
- Rescales angular velocities between unique frames by true elapsed frame-index time difference
  `dt_true = delta_frames / fps` (validated r = 0.999975 against direct unique-frame re-decode).
- Resamples onto a fixed uniform time grid (`30 Hz` primary, `16 Hz` lowest-common-rate ablation).
- Strictly 4 channels: `["ang_vel_x_deg_s", "ang_vel_y_deg_s", "ang_vel_mag_deg_s", "moving_mask"]`.
  Zero `fps`, `dt`, `delta_frames`, target-relative, or z-scored-per-clip channels.
- Deterministic output aligned 1-to-1 with existing `windows_2s.parquet` and `windows_4s.parquet`.
"""

from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

V_FLOOR_NORM = 0.0005
CAPTURE_DUP_FLOW_THRESH = 5e-5

SEQUENCE_CHANNELS: tuple[str, ...] = (
    "ang_vel_x_deg_s",
    "ang_vel_y_deg_s",
    "ang_vel_mag_deg_s",
    "moving_mask",
)

FORBIDDEN_SEQUENCE_CHANNELS: tuple[str, ...] = (
    "fps",
    "dt",
    "delta_frames",
    "container_fps",
    "effective_fps",
    "cadence",
    "clip_zscore_vel",
    "clip_zscore_dx",
    "clip_zscore_dy",
    "target_presence_share",
    "norm_target_dist",
    "nominal_target_ang_deg",
    "target_ang_speed_present",
)


def assert_no_cheat_path(path: pathlib.Path | str) -> None:
    s = str(path).lower().replace("\\", "/")
    for tok in ("cheat_clips", "windows_cheat", "features/cheat", "cs2_exploratory"):
        if tok in s:
            raise RuntimeError(f"CHEAT DATA GUARD TRIGGERED: forbidden path '{path}'")


def detect_capture_duplicates_stored_flow(norm_mag: np.ndarray) -> np.ndarray:
    """Detect capture-duplicate frames from stored per-frame optical flow magnitude.

    A frame is flagged as a capture duplicate if it is a 1-frame or 2-frame near-zero flow
    dip (`norm_mag < 5e-5`, i.e., < 0.04 px on W=800) immediately bracketed on BOTH sides
    by active camera motion (`norm_mag >= V_FLOOR_NORM = 0.0005`).
    Genuine near-static holds (contiguous static runs >= 3 frames or gradual decelerations)
    are NOT flagged and are preserved.
    """
    nm = np.asarray(norm_mag, dtype=float)
    n = len(nm)
    cap_dip = np.zeros(n, dtype=bool)
    if n >= 3:
        d1 = (
            (nm[1:-1] < CAPTURE_DUP_FLOW_THRESH)
            & (nm[:-2] >= V_FLOOR_NORM)
            & (nm[2:] >= V_FLOOR_NORM)
        )
        cap_dip[1:-1] |= d1
    if n >= 4:
        d2 = (
            (nm[1:-2] < CAPTURE_DUP_FLOW_THRESH)
            & (nm[2:-1] < CAPTURE_DUP_FLOW_THRESH)
            & (nm[:-3] >= V_FLOOR_NORM)
            & (nm[3:] >= V_FLOOR_NORM)
        )
        cap_dip[1:-2] |= d2
        cap_dip[2:-1] |= d2
    return cap_dip


def deduplicate_clip_stored_flow(df_clip: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove detected capture duplicates at any fraction and rescale angular velocities
    by true elapsed frame-index time difference `dt_true = delta_frames / fps`.

    Returns
    -------
    df_unique : pd.DataFrame
        Deduplicated per-frame DataFrame with columns:
        `timestamp_s`, `frame_index`, `ang_vel_x_true`, `ang_vel_y_true`, `ang_vel_mag_true`,
        `moving_mask`, plus rescaled `norm_mag_true`, `norm_med_dx_true`, `norm_med_dy_true`.
    stats : dict
        Clip-level metadata (`n_raw_frames`, `n_unique_frames`, `capture_dup_count`,
        `capture_dup_frac`, `container_fps`, `effective_unique_fps`).
    """
    n_raw = len(df_clip)
    fps = float(df_clip["fps"].iloc[0]) if "fps" in df_clip.columns else 32.0
    nm = df_clip["norm_mag"].to_numpy(dtype=float)

    cap_dip = detect_capture_duplicates_stored_flow(nm)
    keep_mask = ~cap_dip
    if int(np.sum(keep_mask)) < 2:
        keep_mask = np.ones(n_raw, dtype=bool)
        cap_dip = np.zeros(n_raw, dtype=bool)

    df_u = df_clip.loc[keep_mask].copy().reset_index(drop=True)
    f_idx = df_u["frame_index"].to_numpy(dtype=float)
    d_frames = np.ones(len(df_u), dtype=float)
    if len(df_u) > 1:
        d_frames[1:] = np.maximum(np.diff(f_idx), 1.0)

    vx_true = df_u["nominal_ang_vel_x_deg_s"].to_numpy(dtype=float) / d_frames
    vy_true = df_u["nominal_ang_vel_y_deg_s"].to_numpy(dtype=float) / d_frames
    vmag_true = np.hypot(vx_true, vy_true)

    low_tex = (
        df_u["low_texture"].to_numpy(dtype=bool)
        if "low_texture" in df_u.columns
        else np.zeros(len(df_u), dtype=bool)
    )
    scene_cut = (
        df_u["scene_cut"].to_numpy(dtype=bool)
        if "scene_cut" in df_u.columns
        else np.zeros(len(df_u), dtype=bool)
    )
    static_p = (
        df_u["static_period"].to_numpy(dtype=bool)
        if "static_period" in df_u.columns
        else (df_u["norm_mag"].to_numpy(dtype=float) < V_FLOOR_NORM)
    )
    moving_mask = (~static_p) & (~low_tex) & (~scene_cut)

    df_u["delta_frames_true"] = d_frames
    df_u["dt_true"] = d_frames / fps
    df_u["ang_vel_x_true"] = vx_true
    df_u["ang_vel_y_true"] = vy_true
    df_u["ang_vel_mag_true"] = vmag_true
    df_u["moving_mask"] = moving_mask.astype(np.float32)

    cap_cnt = int(np.sum(cap_dip))
    cap_frac = float(cap_cnt / max(n_raw, 1))
    stats = {
        "n_raw_frames": int(n_raw),
        "n_unique_frames": int(len(df_u)),
        "capture_dup_count": cap_cnt,
        "capture_dup_frac": round(cap_frac, 4),
        "container_fps": round(fps, 2),
        "effective_unique_fps": round(fps * (1.0 - cap_frac), 2),
    }
    return df_u, stats


def resample_window_to_fixed_grid(
    df_unique: pd.DataFrame,
    window_start_s: float,
    window_duration_s: float,
    target_hz: float = 30.0,
) -> np.ndarray:
    """Resample a deduplicated clip's angular velocity and moving mask onto a fixed
    uniform time grid of length `T = int(round(window_duration_s * target_hz))`.

    Returns float32 array of shape `(T, 4)` with channels:
    `[ang_vel_x_deg_s, ang_vel_y_deg_s, ang_vel_mag_deg_s, moving_mask]`.
    """
    n_steps = int(round(window_duration_s * target_hz))
    # Mid-bin timestamps inside [window_start_s, window_start_s + window_duration_s]
    t_grid = window_start_s + (np.arange(n_steps, dtype=np.float64) + 0.5) / float(target_hz)

    t_u = df_unique["timestamp_s"].to_numpy(dtype=np.float64)
    vx_u = df_unique["ang_vel_x_true"].to_numpy(dtype=np.float64)
    vy_u = df_unique["ang_vel_y_true"].to_numpy(dtype=np.float64)
    m_u = df_unique["moving_mask"].to_numpy(dtype=np.float64)

    # Zero out any scene_cut spikes before interpolation so cut artifacts never bleed into grid
    if "scene_cut" in df_unique.columns:
        sc = df_unique["scene_cut"].to_numpy(dtype=bool)
        if np.any(sc):
            vx_u = np.where(sc, 0.0, vx_u)
            vy_u = np.where(sc, 0.0, vy_u)

    vx_g = np.interp(t_grid, t_u, vx_u)
    vy_g = np.interp(t_grid, t_u, vy_u)
    vmag_g = np.hypot(vx_g, vy_g)
    m_g = (np.interp(t_grid, t_u, m_u) >= 0.5).astype(np.float64)

    seq = np.stack([vx_g, vy_g, vmag_g, m_g], axis=-1).astype(np.float32)
    return seq

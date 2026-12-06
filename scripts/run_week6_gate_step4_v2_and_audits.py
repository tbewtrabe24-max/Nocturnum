"""scripts/run_week6_gate_step4_v2_and_audits.py
Executes Week 6 Gate Step 4 tasks strictly under read-only / non-destructive guardrails:

1. Duplicate Handling Fix (`*_v2` outputs only):
   - Replaces the legacy 500-frame prefix trigger (`check_duplicate_cadence(max_frames=500)`)
     with a FULL-CLIP canonical duplicate trigger (`dup_frac_full_canonical > 0.10`), plus
     documents why full-clip `> 0.10` is chosen over unconditional always-on `< 0.50` collapse
     (unconditional `< 0.50` collapses genuine slow micro-aim / angle-holding frames on clean
     60fps clips and changes effective window frame density on non-stuttering clips, whereas
     `dup_frac_full_canonical > 0.10` catches all 3 previously missed clips `cheat_csgo_07`,
     `cheat_csgo_09`, `cheat_valorant_04` AND un-collapses `cheat_valorant_09` at `6.65%`).
   - Also computes an ablation comparison of unconditional always-on collapse on `cheat_valorant_09`
     and clean clips to quantify the exact trade-off!
   - Reprocesses all 21 cheat clips and all 20 exploratory clean clips into NEW `*_v2` files:
     * `data/derived/features/cheat_v2/{csgo,valorant,cs2_exploratory}/<clip_id>_features_v2.parquet`
     * `data/derived/windows_cheat/windows_2s_cheat_v2.parquet`
     * `data/derived/windows_cheat/windows_4s_cheat_v2.parquet`
     * `data/derived/windows_cheat/cs2_exploratory/windows_2s_cs2_v2.parquet`
     * `data/derived/windows_cheat/cs2_exploratory/windows_4s_cs2_v2.parquet`
     * `data/derived/windows_clean_controls/exploratory_frame_features_v2/{csgo,valorant}/<clip_id>_exploratory_features_v2.parquet`
     * `data/derived/windows_clean_controls/windows_2s_exploratory_clean_external_v2.parquet`
     * `data/derived/windows_clean_controls/windows_4s_exploratory_clean_external_v2.parquet`
   - Reports old (`v1`) vs new (`v2`) frame counts, window counts, and feature corruption
     (acceleration, jerk, log_jerk_over_vel, reversal_rate spikes) on every affected clip
     (`cheat_csgo_07`, `cheat_csgo_09`, `cheat_valorant_04`, `cheat_valorant_09`, plus `cheat_csgo_04`).

2. Separate Capture Duplicates vs Near-Static Genuinely Different Frames (All 41 Clips):
   - Defines explicit quantitative thresholds on canonical-width grayscale frame pairs:
     * Total sub-0.5 pairs (`mad < 0.50`) partitioned disjointly into:
       (A) `capture_duplicate`:
           - `exact_near_zero_dup`: `mad < 0.05` AND `max_abs_diff <= 15` (near-bit-identical), OR
           - `periodic_stutter_dup`: short 1-2 frame sub-0.5 dip (`run_len <= 2`, `mad < 0.50`)
             immediately bracketed on BOTH sides by active camera motion (`mad_prev >= 1.0` AND
             `mad_next >= 1.0`), capturing H.264 re-quantized 30-in-60 telecine (`flush*`) and
             dropped-frame OBS stutters (`cheat_valorant_10`).
       (B) `near_static_genuine`: remaining `mad < 0.50` pairs (contiguous runs `run_len >= 3` with
           `mad >= 0.05` or gradual transitions `< 1.0`, such as CS:GO buy-phase freeze, round-end
           hold, or motionless angle-holding where HUD/viewmodel/idle animations still evolve).
     * Also computes periodic cadence metrics (`dominant_dup_gap`, `gap2_share_30in60`) and concrete
       frame-index examples.

3. Audit All 539 Main Clean Dataset Clips Using Stored Per-Frame Flow (No Full Re-Decoding):
   - Scans `data/derived/features/full_with_detector/{csgo_competitive,csgo_expert,valorant,teapearce}`:
     * `exact_zero_flow_frac`: `flow_mag == 0.0`
     * `all_quartiles_zero_frac`: `flow_mag == 0.0` AND `p25_dx == p75_dx == p25_dy == p75_dy == 0.0`
     * `likely_capture_dup_frac`: 1-2 frame near-zero flow dips (`norm_mag < 5e-5`, i.e. `< 0.04 px`)
       immediately bracketed on both sides by active moving frames (`norm_mag >= V_FLOOR_NORM = 0.0005`),
       plus modal inter-dip spacing (`modal_dip_spacing_frames`) to identify periodic cadence
       (`spacing == 2` -> 30-in-60 telecine; `spacing == 16` -> 30->32 fps `1/16` frame-duplication
       resample in `csgo_competitive`!).
   - Lists all clips with `likely_capture_dup_frac > 0.02` (`2%`).

4. Noise-Floor Investigation on `_v2` Collapsed Frames Only:
   - Recomputes `static_noise_floor_median` and `static_noise_floor_mean` on `_v2` extracted
     frames (`static_period & ~scene_cut & ~spectator_segment`).
   - Compares v1 vs v2 CS:GO and Valorant gaps (`Cohen's d`, `Cliff's delta`, medians/means).
   - Tests concrete hypotheses quantitatively on the videos/parquets:
     * Hypothesis H1 (Residual uncollapsed near-zero frames `< 1e-5` in non-collapsed clips `<10%` dup)
     * Hypothesis H2 (Sub-threshold pixel jitter / sensor-render micro-motion `0.50 <= mad < 2.0` during
       static periods vs H.264 dead-zone quantization zeroing)
     * Hypothesis H3 (ROI texture density `lap_var` / `low_texture` fraction differences).

5. Window-Gate Sensitivity to Bitrate (20 Re-Encoded Clips):
   - Verifies code threshold (`moving_fraction >= 0.50`, matching the plan's `0.50`; notes Step 3
     prose typo `0.30`).
   - Reports per-clip windows lost (`2s` and `4s`), exact motion profile of lost vs retained windows,
     and tests bitrate dependence (`Pearson r` and `Spearman rho` between `actual_bitrate_kbps` and
     `window_retention_ratio` / `delta_moving_fraction`).

6. Part 4 Pure Helper Dry-Run (`cap_windows_per_source_group`, seed=42, cap=35):
   - Runs pure table helper on `_v2` window tables (using derived `source_group` from provenance CSVs
     read-only) to report per-group raw vs capped window counts — ZERO model loading, ZERO scoring.
"""

from __future__ import annotations

import collections
import csv
import datetime
import glob
import hashlib
import json
import math
import pathlib
import sys
import time
import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.features import MODEL_INPUT_FEATURES
from nocturnum.group_sampling import cap_windows_per_source_group
from scripts.extract_scalar_flow_features import V_FLOOR_NORM
from scripts.prepare_week6_gate_step2_provenance_and_audits import (
    compute_source_group_and_basis,
)
from scripts.process_cheat_clips_full import (
    CANONICAL_W_CSGO,
    CANONICAL_W_VALORANT,
    COLLAPSE_DUPLICATES_CLIPS,
    CSGO_MODEL_PATH,
    KINEMATICS_ONLY_CLIPS,
    VAL_MODEL_PATH,
    assemble_cheat_windows,
    extract_clip_features_dedup,
    get_source_group,
)
from scripts.validate_cheat_provenance import DEFAULT_CLEAN_CSV, DEFAULT_CSV, validate_provenance_csv


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def cohens_d_and_cliffs(clean_vals: list[float], cheat_vals: list[float]) -> dict:
    x = np.asarray(clean_vals, dtype=float)
    y = np.asarray(cheat_vals, dtype=float)
    nx, ny = len(x), len(y)
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx = float(np.var(x, ddof=1)) if nx > 1 else 0.0
    vy = float(np.var(y, ddof=1)) if ny > 1 else 0.0
    psd = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(nx + ny - 2, 1))
    d = round((mx - my) / psd, 3) if psd > 1e-12 else None
    gt = sum(1 for xi in x for yj in y if xi > yj)
    lt = sum(1 for xi in x for yj in y if xi < yj)
    cd = round((gt - lt) / float(nx * ny), 4)
    disjoint = bool(float(np.max(x)) < float(np.min(y)) or float(np.max(y)) < float(np.min(x)))
    return {
        "clean_median": round(float(np.median(x)), 6),
        "clean_mean": round(mx, 6),
        "clean_min_max": [round(float(np.min(x)), 6), round(float(np.max(x)), 6)],
        "cheat_median": round(float(np.median(y)), 6),
        "cheat_mean": round(my, 6),
        "cheat_min_max": [round(float(np.min(y)), 6), round(float(np.max(y)), 6)],
        "ranges_disjoint": disjoint,
        "cohens_d": d,
        "cliffs_delta": cd,
    }


def analyze_clip_duplicates_and_static_noise(video_path: pathlib.Path, game: str) -> dict:
    """Single-pass canonical-width grayscale scan separating:
    1. capture_duplicate (exact/near-zero mad < 0.05 & max_diff <= 15, OR 1-2 frame sub-0.5 dip
       bracketed by active motion mad >= 1.0 on both sides)
    2. near_static_genuine (sustained/gradual sub-0.5 pairs where genuine subtle scene/HUD evolution
       is present without alternating active jumps)
    Plus pixel-level micro-jitter statistics on non-duplicate static frames (0.50 <= mad < 2.0)
    to test static noise-floor hypotheses!
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.0
    proc_w = CANONICAL_W_CSGO if game in ("csgo", "cs2") else CANONICAL_W_VALORANT
    proc_h = int(round(orig_h * (proc_w / orig_w)))
    scale = proc_w / float(orig_w)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Empty video {video_path}")
    prev_g = cv2.cvtColor(cv2.resize(prev, (proc_w, proc_h), interpolation=interp), cv2.COLOR_BGR2GRAY)

    mads = []
    max_diffs = []
    nz_gt1_fracs = []
    while True:
        ret, curr = cap.read()
        if not ret or curr is None:
            break
        curr_g = cv2.cvtColor(cv2.resize(curr, (proc_w, proc_h), interpolation=interp), cv2.COLOR_BGR2GRAY)
        ad = cv2.absdiff(curr_g, prev_g)
        mads.append(float(cv2.mean(ad)[0]))
        max_diffs.append(int(np.max(ad)))
        nz_gt1_fracs.append(float(np.mean(ad > 1)))
        prev_g = curr_g
    cap.release()

    mads_arr = np.asarray(mads, dtype=float)
    max_arr = np.asarray(max_diffs, dtype=int)
    nz1_arr = np.asarray(nz_gt1_fracs, dtype=float)
    n_pairs = len(mads_arr)

    sub05 = mads_arr < 0.50
    exact_zero_raw = mads_arr == 0.0
    near_zero_strict = (mads_arr < 0.05) & (max_arr <= 15)

    # Identify contiguous runs of sub05
    capture_dup_mask = np.zeros(n_pairs, dtype=bool)
    near_static_mask = np.zeros(n_pairs, dtype=bool)
    run_starts = []
    run_lengths = []

    i = 0
    while i < n_pairs:
        if sub05[i]:
            j = i
            while j < n_pairs and sub05[j]:
                j += 1
            rlen = j - i
            run_starts.append(i)
            run_lengths.append(rlen)

            left_active = (i > 0) and (mads_arr[i - 1] >= 1.0)
            right_active = (j < n_pairs) and (mads_arr[j] >= 1.0)

            if rlen <= 2 and left_active and right_active:
                capture_dup_mask[i:j] = True
            else:
                # Within longer runs or non-bracketed runs, any strict near-zero frame (<0.05 & max<=15)
                # is an exact duplicate; the rest are genuine near-static frames
                for k in range(i, j):
                    if near_zero_strict[k]:
                        capture_dup_mask[k] = True
                    else:
                        near_static_mask[k] = True
            i = j
        else:
            i += 1

    # Cadence check on capture_dup_mask indices
    cap_indices = np.where(capture_dup_mask)[0]
    dominant_gap = None
    gap2_share = 0.0
    if len(cap_indices) >= 5:
        gaps = np.diff(cap_indices)
        cnt = collections.Counter(gaps.tolist())
        dominant_gap = int(cnt.most_common(1)[0][0])
        gap2_share = round(float(np.mean(gaps == 2)), 4)

    is_30in60_cadence = bool(
        len(cap_indices) >= 20 and gap2_share >= 0.50 and (len(cap_indices) / max(n_pairs, 1)) >= 0.25
    )

    # Extract concrete example snippet (first capture dup and first near-static run)
    cap_example = None
    if len(cap_indices) > 0:
        idx0 = int(cap_indices[0])
        s0, e0 = max(0, idx0 - 1), min(n_pairs, idx0 + 4)
        cap_example = {
            "pair_index": idx0,
            "timestamp_s": round((idx0 + 1) / fps, 3),
            "window_mads": [round(float(v), 4) for v in mads_arr[s0:e0]],
            "window_max_px_diff": [int(v) for v in max_arr[s0:e0]],
        }

    ns_indices = np.where(near_static_mask)[0]
    ns_example = None
    if len(ns_indices) > 0:
        idx1 = int(ns_indices[0])
        s1, e1 = max(0, idx1 - 1), min(n_pairs, idx1 + 5)
        ns_example = {
            "pair_index": idx1,
            "timestamp_s": round((idx1 + 1) / fps, 3),
            "window_mads": [round(float(v), 4) for v in mads_arr[s1:e1]],
            "window_max_px_diff": [int(v) for v in max_arr[s1:e1]],
        }

    # Pixel micro-jitter on non-sub05 low-motion pairs (0.50 <= mad < 2.0) for noise-floor hypothesis testing
    low_mot_mask = (mads_arr >= 0.50) & (mads_arr < 2.0)
    quiet_noncollapse_mask = (mads_arr >= 0.05) & (mads_arr < 2.0)

    return {
        "n_raw_pairs": int(n_pairs),
        "fps": round(fps, 2),
        "dup_frac_full_canonical": round(float(np.mean(sub05)), 4),
        "exact_zero_mad_frac": round(float(np.mean(exact_zero_raw)), 4),
        "strict_near_zero_lt005_frac": round(float(np.mean(near_zero_strict)), 4),
        "capture_duplicate_pairs": int(np.sum(capture_dup_mask)),
        "capture_duplicate_frac": round(float(np.mean(capture_dup_mask)), 4),
        "near_static_genuine_pairs": int(np.sum(near_static_mask)),
        "near_static_genuine_frac": round(float(np.mean(near_static_mask)), 4),
        "dominant_capture_dup_gap_frames": dominant_gap,
        "gap2_30in60_share": gap2_share,
        "is_30in60_telecine_cadence": is_30in60_cadence,
        "max_sub05_run_len": int(max(run_lengths)) if run_lengths else 0,
        "capture_dup_example": cap_example,
        "near_static_example": ns_example,
        "quiet_pair_median_mad": round(float(np.median(mads_arr[quiet_noncollapse_mask])), 4)
        if np.any(quiet_noncollapse_mask)
        else 0.0,
        "quiet_pair_median_px_gt1_frac": round(float(np.median(nz1_arr[quiet_noncollapse_mask])), 4)
        if np.any(quiet_noncollapse_mask)
        else 0.0,
        "low_mot_05_20_frac": round(float(np.mean(low_mot_mask)), 4),
    }


def extract_or_reuse_features_v2(
    vpath: pathlib.Path,
    game: str,
    cid: str,
    collapse_dups_v2: bool,
    collapse_dups_v1: bool,
    v1_feat_path: pathlib.Path,
    kinematics_only: bool,
    yolo_model: YOLO | None,
) -> pd.DataFrame:
    """Produces exact `extract_clip_features_dedup` output for `_v2`.
    If `collapse_dups_v2 == collapse_dups_v1` and `v1_feat_path` exists, the mathematical
    computation is 100% identical to v1 (`v1_feat_path` is read read-only and copied into a new
    DataFrame for `_v2` storage). Whenever `collapse_dups_v2 != collapse_dups_v1`, runs full
    optical flow + stride-2 YOLO extraction from scratch!
    """
    if collapse_dups_v2 == collapse_dups_v1 and v1_feat_path.is_file():
        return pd.read_parquet(v1_feat_path).copy()
    return extract_clip_features_dedup(
        video_path=vpath,
        game=game,
        clip_id=cid,
        collapse_dups=collapse_dups_v2,
        kinematics_only=kinematics_only,
        yolo_model=yolo_model,
    )


def compute_static_noise_from_df(df: pd.DataFrame) -> dict:
    valid = (~df["scene_cut"].astype(bool)) & (~df["spectator_segment"].astype(bool))
    stat = valid & df["static_period"].astype(bool)
    vals = df.loc[stat, "norm_mag"].to_numpy(dtype=float)
    low_tex_stat = float(df.loc[stat, "low_texture"].astype(bool).mean()) if len(vals) > 0 else 0.0
    zero_in_stat = float(np.mean(vals < 1e-5)) if len(vals) > 0 else 0.0
    pos_vals = vals[vals >= 1e-5]
    return {
        "extracted_pairs": int(len(df)),
        "valid_noncut_pairs": int(valid.sum()),
        "static_period_pairs": int(len(vals)),
        "static_period_frac": round(float(len(vals) / max(int(valid.sum()), 1)), 4),
        "static_noise_floor_median": round(float(np.median(vals)), 6) if len(vals) > 0 else None,
        "static_noise_floor_mean": round(float(np.mean(vals)), 6) if len(vals) > 0 else None,
        "static_zero_lt_1e5_frac": round(zero_in_stat, 4),
        "static_nonzero_ge_1e5_median": round(float(np.median(pos_vals)), 6) if len(pos_vals) > 0 else None,
        "static_low_texture_frac": round(low_tex_stat, 4),
    }


def summarize_old_vs_new_clip(
    cid: str,
    game: str,
    dup_full: float,
    cap_dup_frac: float,
    old_collapse: bool,
    new_collapse: bool,
    df_f_old: pd.DataFrame,
    df_f_new: pd.DataFrame,
    df_w2_old: pd.DataFrame,
    df_w2_new: pd.DataFrame,
    df_w4_old: pd.DataFrame,
    df_w4_new: pd.DataFrame,
) -> dict:
    """Quantifies frame-level and window-level kinematic shifts (acceleration, jerk,
    log_jerk_over_vel, norm_mag, reversal_rate) between v1 and v2."""
    valid_old = (~df_f_old["scene_cut"].astype(bool)) & (~df_f_old["spectator_segment"].astype(bool))
    valid_new = (~df_f_new["scene_cut"].astype(bool)) & (~df_f_new["spectator_segment"].astype(bool))

    fo = df_f_old[valid_old]
    fn = df_f_new[valid_new]

    def _fstat(df_sub: pd.DataFrame, col: str, q: float | None = None) -> float | None:
        if df_sub.empty:
            return None
        arr = df_sub[col].to_numpy(dtype=float)
        if q is None:
            return round(float(np.mean(arr)), 5)
        return round(float(np.percentile(arr, q)), 5)

    def _wstat(df_w: pd.DataFrame, col: str) -> float | None:
        if df_w.empty or col not in df_w.columns:
            return None
        vals = df_w[col].dropna().to_numpy(dtype=float)
        return round(float(np.mean(vals)), 5) if len(vals) > 0 else None

    return {
        "clip_id": cid,
        "game": game,
        "dup_frac_full_canonical": dup_full,
        "capture_duplicate_frac": cap_dup_frac,
        "v1_collapsed": old_collapse,
        "v2_collapsed": new_collapse,
        "v1_extracted_frames": int(len(df_f_old)),
        "v2_extracted_frames": int(len(df_f_new)),
        "v1_2s_windows": int(len(df_w2_old)),
        "v2_2s_windows": int(len(df_w2_new)),
        "v1_4s_windows": int(len(df_w4_old)),
        "v2_4s_windows": int(len(df_w4_new)),
        "frame_level_valid": {
            "v1_zero_flow_frac": round(float((fo["norm_mag"] < 1e-5).mean()), 4) if len(fo) else None,
            "v2_zero_flow_frac": round(float((fn["norm_mag"] < 1e-5).mean()), 4) if len(fn) else None,
            "v1_static_frac": round(float(fo["static_period"].mean()), 4) if len(fo) else None,
            "v2_static_frac": round(float(fn["static_period"].mean()), 4) if len(fn) else None,
            "v1_acc_mean": _fstat(fo, "clip_acc"),
            "v2_acc_mean": _fstat(fn, "clip_acc"),
            "v1_acc_p95": _fstat(fo, "clip_acc", 95),
            "v2_acc_p95": _fstat(fn, "clip_acc", 95),
            "v1_jerk_mean": _fstat(fo, "clip_jerk"),
            "v2_jerk_mean": _fstat(fn, "clip_jerk"),
            "v1_jerk_p95": _fstat(fo, "clip_jerk", 95),
            "v2_jerk_p95": _fstat(fn, "clip_jerk", 95),
        },
        "window_2s_means": {
            "v1_norm_mag_mean": _wstat(df_w2_old, "norm_mag_mean"),
            "v2_norm_mag_mean": _wstat(df_w2_new, "norm_mag_mean"),
            "v1_nominal_ang_speed_mean": _wstat(df_w2_old, "nominal_ang_speed_mean"),
            "v2_nominal_ang_speed_mean": _wstat(df_w2_new, "nominal_ang_speed_mean"),
            "v1_clip_acc_mean": _wstat(df_w2_old, "clip_acc_mean"),
            "v2_clip_acc_mean": _wstat(df_w2_new, "clip_acc_mean"),
            "v1_clip_acc_p95": _wstat(df_w2_old, "clip_acc_p95"),
            "v2_clip_acc_p95": _wstat(df_w2_new, "clip_acc_p95"),
            "v1_clip_jerk_mean": _wstat(df_w2_old, "clip_jerk_mean"),
            "v2_clip_jerk_mean": _wstat(df_w2_new, "clip_jerk_mean"),
            "v1_clip_jerk_p95": _wstat(df_w2_old, "clip_jerk_p95"),
            "v2_clip_jerk_p95": _wstat(df_w2_new, "clip_jerk_p95"),
            "v1_log_jerk_over_vel_mean": _wstat(df_w2_old, "clip_log_jerk_over_vel_mean"),
            "v2_log_jerk_over_vel_mean": _wstat(df_w2_new, "clip_log_jerk_over_vel_mean"),
            "v1_reversal_rate_per_sec": _wstat(df_w2_old, "reversal_rate_per_sec"),
            "v2_reversal_rate_per_sec": _wstat(df_w2_new, "reversal_rate_per_sec"),
        },
    }


def audit_main_clean_stored_flow() -> dict:
    """Task 3: Audits all 539 main clean dataset clips using stored per-frame flow parquets
    in `data/derived/features/full_with_detector/` without re-decoding videos."""
    base = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"
    domains = ["csgo_competitive", "csgo_expert", "valorant", "teapearce"]

    # Also load windows_2s.parquet to note which clips actually contributed kept windows
    w2_clean = pd.read_parquet(_REPO_ROOT / "data" / "derived" / "windows" / "windows_2s.parquet")
    kept_stems_by_dom = {
        dom: set(w2_clean[w2_clean["domain"] == dom]["source_stem"].unique()) for dom in domains
    }

    domain_summaries = {}
    flagged_over_2pct_by_domain = {}

    for dom in domains:
        files = sorted((base / dom).glob("*.parquet"))
        clip_rows = []
        for p in files:
            df = pd.read_parquet(
                p,
                columns=[
                    "clip_id",
                    "source_stem",
                    "fps",
                    "flow_mag",
                    "flow_p25_dx",
                    "flow_p75_dx",
                    "flow_p25_dy",
                    "flow_p75_dy",
                    "norm_mag",
                    "static_period",
                    "quality_gate_passed",
                ],
            )
            n = len(df)
            stem = str(df["source_stem"].iloc[0])
            cid = str(df["clip_id"].iloc[0])
            fps = float(df["fps"].iloc[0])
            q_pass = bool(df["quality_gate_passed"].iloc[0])

            fm = df["flow_mag"].to_numpy(dtype=float)
            nm = df["norm_mag"].to_numpy(dtype=float)
            all_q0 = (
                (fm == 0.0)
                & (df["flow_p25_dx"].to_numpy() == 0.0)
                & (df["flow_p75_dx"].to_numpy() == 0.0)
                & (df["flow_p25_dy"].to_numpy() == 0.0)
                & (df["flow_p75_dy"].to_numpy() == 0.0)
            )

            # Likely capture duplicate signature from stored flow:
            # 1-frame or 2-frame near-zero flow dip (norm_mag < 5e-5, i.e., < 0.04 px on W=800)
            # immediately bracketed on BOTH sides by active camera motion (norm_mag >= V_FLOOR_NORM = 0.0005).
            # Genuine human stops decelerate smoothly across multiple frames rather than jumping
            # [>=0.4px, <0.04px, >=0.4px] in 16-31 ms!
            cap_dip = np.zeros(n, dtype=bool)
            if n >= 3:
                d1 = (nm[1:-1] < 5e-5) & (nm[:-2] >= V_FLOOR_NORM) & (nm[2:] >= V_FLOOR_NORM)
                cap_dip[1:-1] |= d1
            if n >= 4:
                d2 = (
                    (nm[1:-2] < 5e-5)
                    & (nm[2:-1] < 5e-5)
                    & (nm[:-3] >= V_FLOOR_NORM)
                    & (nm[3:] >= V_FLOOR_NORM)
                )
                cap_dip[1:-2] |= d2
                cap_dip[2:-1] |= d2

            dip_idx = np.where(cap_dip)[0]
            modal_spacing = None
            spacing_share = 0.0
            cadence_type = "none"
            if len(dip_idx) >= 5:
                gaps = np.diff(dip_idx)
                # Ignore gap==1 from 2-frame dips when finding inter-event period
                pos_gaps = gaps[gaps > 1]
                if len(pos_gaps) > 0:
                    cnt = collections.Counter(pos_gaps.tolist())
                    modal_spacing, modal_cnt = cnt.most_common(1)[0]
                    modal_spacing = int(modal_spacing)
                    spacing_share = round(modal_cnt / float(len(pos_gaps)), 4)
                    if modal_spacing == 2 and spacing_share >= 0.35:
                        cadence_type = "2_frame_telecine_half_rate"
                    elif modal_spacing == 16 and spacing_share >= 0.25:
                        cadence_type = "16_frame_resample_pulldown_30_to_32fps"
                    elif spacing_share >= 0.30:
                        cadence_type = f"periodic_every_{modal_spacing}_frames"
                    else:
                        cadence_type = "irregular_frame_drop"

            cap_frac = round(float(np.mean(cap_dip)), 4) if n > 0 else 0.0
            clip_rows.append(
                {
                    "clip_id": cid,
                    "source_stem": stem,
                    "fps": fps,
                    "n_frames": n,
                    "quality_gate_passed": q_pass,
                    "in_kept_2s_windows": stem in kept_stems_by_dom[dom],
                    "exact_flow_mag_zero_frac": round(float(np.mean(fm == 0.0)), 4),
                    "all_quartiles_zero_frac": round(float(np.mean(all_q0)), 4),
                    "static_period_frac": round(float(df["static_period"].mean()), 4),
                    "likely_capture_dup_count": int(np.sum(cap_dip)),
                    "likely_capture_dup_frac": cap_frac,
                    "modal_dip_spacing_frames": modal_spacing,
                    "modal_spacing_share": spacing_share,
                    "cadence_pattern": cadence_type,
                }
            )

        fracs = [r["likely_capture_dup_frac"] for r in clip_rows]
        over2 = sorted(
            [r for r in clip_rows if r["likely_capture_dup_frac"] > 0.02],
            key=lambda x: -x["likely_capture_dup_frac"],
        )
        over10 = [r for r in clip_rows if r["likely_capture_dup_frac"] > 0.10]
        cadence_counts = dict(collections.Counter(r["cadence_pattern"] for r in over2))

        domain_summaries[dom] = {
            "total_clips": len(clip_rows),
            "clips_gt_2pct_likely_capture_dup": len(over2),
            "clips_gt_5pct_likely_capture_dup": sum(1 for v in fracs if v > 0.05),
            "clips_gt_10pct_likely_capture_dup": len(over10),
            "likely_capture_dup_frac_min": round(float(min(fracs)), 4),
            "likely_capture_dup_frac_median": round(float(np.median(fracs)), 4),
            "likely_capture_dup_frac_mean": round(float(np.mean(fracs)), 4),
            "likely_capture_dup_frac_p95": round(float(np.percentile(fracs, 95)), 4),
            "likely_capture_dup_frac_max": round(float(max(fracs)), 4),
            "cadence_breakdown_among_gt_2pct": cadence_counts,
        }
        flagged_over_2pct_by_domain[dom] = over2

    return {
        "domain_summaries": domain_summaries,
        "flagged_clips_over_2pct": flagged_over_2pct_by_domain,
    }


def audit_window_gate_bitrate_sensitivity() -> dict:
    """Task 5: Evaluates window-gate sensitivity to bitrate on the 20 re-encoded clean clips."""
    with (_REPO_ROOT / "data" / "derived" / "reencode_control" / "reencode_control_results.json").open(
        "r", encoding="utf-8"
    ) as f:
        reenc_res = json.load(f)

    manifest_map = {m["clip_id"]: m for m in reenc_res["clips_manifest"]}

    def _candidate_windows_table(df_feat: pd.DataFrame, window_s: float, step_s: float) -> pd.DataFrame:
        ts = df_feat["timestamp_s"].to_numpy(dtype=float)
        w_start = float(ts[0])
        max_ts = float(ts[-1])
        recs = []
        while (w_start + window_s) <= max_ts:
            w_end = w_start + window_s
            w_df = df_feat[(ts >= w_start) & (ts < w_end)]
            if len(w_df) >= 10:
                n_w = len(w_df)
                mov_cnt = int(
                    ((~w_df["static_period"]) & (~w_df["low_texture"]) & (~w_df["scene_cut"])).sum()
                )
                mov_frac = mov_cnt / float(n_w)
                has_spec = bool(w_df["spectator_segment"].any())
                recs.append(
                    {
                        "window_start_s": round(w_start, 3),
                        "window_end_s": round(w_end, 3),
                        "n_frames": n_w,
                        "moving_fraction": round(mov_frac, 4),
                        "static_frac": round(float(w_df["static_period"].mean()), 4),
                        "low_texture_frac": round(float(w_df["low_texture"].mean()), 4),
                        "scene_cut_frac": round(float(w_df["scene_cut"].mean()), 4),
                        "has_spectator": has_spec,
                        "passes_gate_050": (not has_spec) and (mov_frac >= 0.50),
                        "norm_mag_mean": round(float(w_df["norm_mag"].mean()), 6),
                        "nominal_ang_speed_mean": round(float(w_df["nominal_ang_speed_deg_s"].mean()), 4),
                        "clip_acc_mean": round(float(w_df["clip_acc"].mean()), 5),
                    }
                )
            w_start += step_s
        return pd.DataFrame(recs)

    per_clip_rows = []
    lost_windows_2s_records = []
    gained_windows_2s_records = []

    for cid, m in sorted(manifest_map.items()):
        game = m["game"]
        orig_fp = (
            _REPO_ROOT
            / "data"
            / "derived"
            / "windows_clean_controls"
            / "exploratory_frame_features"
            / game
            / f"{cid}_exploratory_features.parquet"
        )
        reenc_fp = (
            _REPO_ROOT
            / "data"
            / "derived"
            / "reencode_control"
            / "frame_features"
            / game
            / f"{cid}_reenc_features.parquet"
        )
        df_o = pd.read_parquet(orig_fp)
        df_r = pd.read_parquet(reenc_fp)

        cand_o2 = _candidate_windows_table(df_o, 2.0, 1.0)
        cand_r2 = _candidate_windows_table(df_r, 2.0, 1.0)
        cand_o4 = _candidate_windows_table(df_o, 4.0, 2.0)
        cand_r4 = _candidate_windows_table(df_r, 4.0, 2.0)

        m2 = pd.merge(cand_o2, cand_r2, on="window_start_s", suffixes=("_orig", "_reenc"))
        lost_mask = m2["passes_gate_050_orig"] & (~m2["passes_gate_050_reenc"])
        gained_mask = (~m2["passes_gate_050_orig"]) & m2["passes_gate_050_reenc"]
        kept_both_mask = m2["passes_gate_050_orig"] & m2["passes_gate_050_reenc"]

        m4 = pd.merge(cand_o4, cand_r4, on="window_start_s", suffixes=("_orig", "_reenc"))
        lost4 = int((m4["passes_gate_050_orig"] & (~m4["passes_gate_050_reenc"])).sum())
        gained4 = int(((~m4["passes_gate_050_orig"]) & m4["passes_gate_050_reenc"]).sum())

        for _, lr in m2[lost_mask].iterrows():
            lost_windows_2s_records.append(
                {
                    "clip_id": cid,
                    "game": game,
                    "actual_bitrate_kbps": m["actual_bitrate_kbps"],
                    "window_start_s": float(lr["window_start_s"]),
                    "orig_moving_fraction": float(lr["moving_fraction_orig"]),
                    "reenc_moving_fraction": float(lr["moving_fraction_reenc"]),
                    "delta_moving_fraction": round(
                        float(lr["moving_fraction_reenc"] - lr["moving_fraction_orig"]), 4
                    ),
                    "orig_static_frac": float(lr["static_frac_orig"]),
                    "reenc_static_frac": float(lr["static_frac_reenc"]),
                    "orig_low_tex_frac": float(lr["low_texture_frac_orig"]),
                    "reenc_low_tex_frac": float(lr["low_texture_frac_reenc"]),
                    "orig_norm_mag_mean": float(lr["norm_mag_mean_orig"]),
                    "orig_ang_speed_deg_s": float(lr["nominal_ang_speed_mean_orig"]),
                    "orig_acc_mean": float(lr["clip_acc_mean_orig"]),
                }
            )
        for _, gr in m2[gained_mask].iterrows():
            gained_windows_2s_records.append(
                {
                    "clip_id": cid,
                    "game": game,
                    "actual_bitrate_kbps": m["actual_bitrate_kbps"],
                    "window_start_s": float(gr["window_start_s"]),
                    "orig_moving_fraction": float(gr["moving_fraction_orig"]),
                    "reenc_moving_fraction": float(gr["moving_fraction_reenc"]),
                }
            )

        orig_2s_kept = int(cand_o2["passes_gate_050"].sum())
        reenc_2s_kept = int(cand_r2["passes_gate_050"].sum())
        orig_4s_kept = int(cand_o4["passes_gate_050"].sum())
        reenc_4s_kept = int(cand_r4["passes_gate_050"].sum())

        lost_2s_cnt = int(lost_mask.sum())
        gained_2s_cnt = int(gained_mask.sum())
        loss_rate_2s = round(lost_2s_cnt / float(max(orig_2s_kept, 1)), 4)

        mean_mov_shift = round(
            float((m2["moving_fraction_reenc"] - m2["moving_fraction_orig"]).mean()), 4
        )
        per_clip_rows.append(
            {
                "clip_id": cid,
                "game": game,
                "target_bitrate_kbps": m["target_bitrate_kbps"],
                "actual_bitrate_kbps": m["actual_bitrate_kbps"],
                "reenc_resolution": m["actual_resolution"],
                "orig_2s_windows": orig_2s_kept,
                "reenc_2s_windows": reenc_2s_kept,
                "lost_2s_windows": lost_2s_cnt,
                "gained_2s_windows": gained_2s_cnt,
                "net_2s_change": reenc_2s_kept - orig_2s_kept,
                "loss_rate_2s": loss_rate_2s,
                "orig_4s_windows": orig_4s_kept,
                "reenc_4s_windows": reenc_4s_kept,
                "lost_4s_windows": lost4,
                "gained_4s_windows": gained4,
                "net_4s_change": reenc_4s_kept - orig_4s_kept,
                "mean_moving_fraction_delta_all_candidates": mean_mov_shift,
                "lost_2s_mean_orig_moving_frac": round(
                    float(m2.loc[lost_mask, "moving_fraction_orig"].mean()), 4
                )
                if lost_2s_cnt > 0
                else None,
                "lost_2s_mean_reenc_moving_frac": round(
                    float(m2.loc[lost_mask, "moving_fraction_reenc"].mean()), 4
                )
                if lost_2s_cnt > 0
                else None,
                "lost_2s_mean_orig_ang_speed": round(
                    float(m2.loc[lost_mask, "nominal_ang_speed_mean_orig"].mean()), 2
                )
                if lost_2s_cnt > 0
                else None,
                "retained_2s_mean_orig_ang_speed": round(
                    float(m2.loc[kept_both_mask, "nominal_ang_speed_mean_orig"].mean()), 2
                )
                if int(kept_both_mask.sum()) > 0
                else None,
            }
        )

    # Bitrate correlation per game
    bitrate_dependence = {}
    for g in ("csgo", "valorant"):
        sub = [r for r in per_clip_rows if r["game"] == g]
        br = np.array([r["actual_bitrate_kbps"] for r in sub], dtype=float)
        lrate = np.array([r["loss_rate_2s"] for r in sub], dtype=float)
        mdelta = np.array([r["mean_moving_fraction_delta_all_candidates"] for r in sub], dtype=float)

        r_loss = round(float(np.corrcoef(br, lrate)[0, 1]), 4) if np.std(lrate) > 1e-12 else 0.0
        rho_loss = round(float(spearmanr(br, lrate).statistic), 4) if np.std(lrate) > 1e-12 else 0.0
        r_mov = round(float(np.corrcoef(br, mdelta)[0, 1]), 4) if np.std(mdelta) > 1e-12 else 0.0
        rho_mov = round(float(spearmanr(br, mdelta).statistic), 4) if np.std(mdelta) > 1e-12 else 0.0

        lost_g = [x for x in lost_windows_2s_records if x["game"] == g]
        low_half = sorted(sub, key=lambda x: x["actual_bitrate_kbps"])[:5]
        high_half = sorted(sub, key=lambda x: x["actual_bitrate_kbps"])[5:]

        bitrate_dependence[g] = {
            "total_orig_2s": int(sum(r["orig_2s_windows"] for r in sub)),
            "total_reenc_2s": int(sum(r["reenc_2s_windows"] for r in sub)),
            "total_lost_2s": int(sum(r["lost_2s_windows"] for r in sub)),
            "total_gained_2s": int(sum(r["gained_2s_windows"] for r in sub)),
            "total_orig_4s": int(sum(r["orig_4s_windows"] for r in sub)),
            "total_reenc_4s": int(sum(r["reenc_4s_windows"] for r in sub)),
            "total_lost_4s": int(sum(r["lost_4s_windows"] for r in sub)),
            "total_gained_4s": int(sum(r["gained_4s_windows"] for r in sub)),
            "pearson_r_bitrate_vs_2s_loss_rate": r_loss,
            "spearman_rho_bitrate_vs_2s_loss_rate": rho_loss,
            "pearson_r_bitrate_vs_moving_frac_delta": r_mov,
            "spearman_rho_bitrate_vs_moving_frac_delta": rho_mov,
            "low_bitrate_half_mean_loss_rate_2s": round(
                float(np.mean([x["loss_rate_2s"] for x in low_half])), 4
            ),
            "high_bitrate_half_mean_loss_rate_2s": round(
                float(np.mean([x["loss_rate_2s"] for x in high_half])), 4
            ),
            "low_bitrate_half_mean_mov_delta": round(
                float(np.mean([x["mean_moving_fraction_delta_all_candidates"] for x in low_half])), 4
            ),
            "high_bitrate_half_mean_mov_delta": round(
                float(np.mean([x["mean_moving_fraction_delta_all_candidates"] for x in high_half])), 4
            ),
            "lost_windows_profile": {
                "count": len(lost_g),
                "orig_moving_frac_min_max": [
                    round(min(x["orig_moving_fraction"] for x in lost_g), 4),
                    round(max(x["orig_moving_fraction"] for x in lost_g), 4),
                ]
                if lost_g
                else None,
                "orig_moving_frac_mean": round(
                    float(np.mean([x["orig_moving_fraction"] for x in lost_g])), 4
                )
                if lost_g
                else None,
                "reenc_moving_frac_mean": round(
                    float(np.mean([x["reenc_moving_fraction"] for x in lost_g])), 4
                )
                if lost_g
                else None,
                "static_frac_increase_mean": round(
                    float(np.mean([x["reenc_static_frac"] - x["orig_static_frac"] for x in lost_g])), 4
                )
                if lost_g
                else None,
                "low_tex_frac_increase_mean": round(
                    float(np.mean([x["reenc_low_tex_frac"] - x["orig_low_tex_frac"] for x in lost_g])), 4
                )
                if lost_g
                else None,
                "orig_ang_speed_mean_deg_s": round(
                    float(np.mean([x["orig_ang_speed_deg_s"] for x in lost_g])), 2
                )
                if lost_g
                else None,
            },
        }

    return {
        "actual_pipeline_moving_fraction_threshold": 0.50,
        "code_locations_verified": [
            "scripts/process_cheat_clips_full.py:L469 (fails_gate = bool(moving_frac < 0.50))",
            "scripts/assemble_window_dataset.py:L261 (has_low_motion = bool(moving_frac < 0.50))",
        ],
        "note_on_030_vs_050": (
            "Both the Week 4 main clean pipeline and Week 5 cheat/exploratory pipeline enforce the plan's "
            "exact 0.50 moving-frame threshold (`moving_frac < 0.50` excluded). The '0.30' mention in "
            "Step 3 report prose was a narrative typo; every window parquet on disk used 0.50."
        ),
        "per_clip_sensitivity": per_clip_rows,
        "by_game_summary": bitrate_dependence,
        "lost_2s_windows_detail": lost_windows_2s_records,
        "gained_2s_windows_detail": gained_windows_2s_records,
    }


def main() -> None:
    t_start_all = time.time()
    human_csv_paths = [
        "data/cheat_clips/cheat_clip_provenance.csv",
        "data/clean_clips/clean_clip_provenance.csv",
    ]
    frozen_machine_paths = [
        "configs/week6_frozen.yaml",
        "data/derived/models/week6/models_manifest.json",
        "data/derived/windows/windows_2s.parquet",
        "data/derived/windows/windows_4s.parquet",
        "data/derived/windows_cheat/windows_2s_cheat.parquet",
        "data/derived/windows_cheat/windows_4s_cheat.parquet",
        "data/derived/windows_cheat/cs2_exploratory/windows_2s_cs2.parquet",
        "data/derived/windows_cheat/cs2_exploratory/windows_4s_cs2.parquet",
        "data/derived/windows_clean_controls/windows_2s_exploratory_clean_external.parquet",
        "data/derived/windows_clean_controls/windows_4s_exploratory_clean_external.parquet",
    ]
    pre_machine_hashes = {p: sha256_file(_REPO_ROOT / p) for p in frozen_machine_paths}
    pre_csv_hashes = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}

    # Read provenance CSVs strictly read-only
    with DEFAULT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        cheat_rows = list(csv.DictReader(f))
    with DEFAULT_CLEAN_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        clean_rows = list(csv.DictReader(f))
    gate_val = validate_provenance_csv(
        DEFAULT_CSV,
        DEFAULT_CSV.parent,
        check_files_exist=True,
        companion_clean_csv=DEFAULT_CLEAN_CSV,
    )
    post_csv_hashes = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}
    for p in human_csv_paths:
        assert pre_csv_hashes[p] == post_csv_hashes[p], f"CRITICAL: {p} mutated during CSV read!"

    print("=" * 84, flush=True)
    print("Task 1 & 2: Scanning all 41 clips for Capture Duplicates vs Near-Static + Building *_v2", flush=True)
    print("=" * 84, flush=True)

    yolo_csgo = YOLO(str(CSGO_MODEL_PATH))
    yolo_val = YOLO(str(VAL_MODEL_PATH))

    # Load v1 window parquets for old-vs-new comparison
    w2_cheat_v1 = pd.read_parquet(_REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_2s_cheat.parquet")
    w4_cheat_v1 = pd.read_parquet(_REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_4s_cheat.parquet")
    w2_cs2_v1 = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "cs2_exploratory" / "windows_2s_cs2.parquet"
    )
    w4_cs2_v1 = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "cs2_exploratory" / "windows_4s_cs2.parquet"
    )
    w2_clean_ext_v1 = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows_clean_controls" / "windows_2s_exploratory_clean_external.parquet"
    )
    w4_clean_ext_v1 = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows_clean_controls" / "windows_4s_exploratory_clean_external.parquet"
    )

    cheat_feat_v2_root = _REPO_ROOT / "data" / "derived" / "features" / "cheat_v2"
    clean_feat_v2_root = (
        _REPO_ROOT / "data" / "derived" / "windows_clean_controls" / "exploratory_frame_features_v2"
    )

    all_41_dup_separation = []
    old_vs_new_affected = []
    all_41_v1_vs_v2_manifest = []

    cheat_w2_v2_list = []
    cheat_w4_v2_list = []
    cs2_w2_v2_list = []
    cs2_w4_v2_list = []

    # Process 21 cheat clips
    for idx, r in enumerate(cheat_rows, start=1):
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        fname = r["local_filename"].strip()
        vpath = _REPO_ROOT / "data" / "cheat_clips" / game / fname
        is_cs2 = cid == "cheat_csgo_04"
        eff_game = "cs2" if is_cs2 else game
        sgroup, sbasis = compute_source_group_and_basis(r)

        dup_sep = analyze_clip_duplicates_and_static_noise(vpath, eff_game)
        dup_full = dup_sep["dup_frac_full_canonical"]

        v1_collapsed = cid in COLLAPSE_DUPLICATES_CLIPS
        # Canonical v2 rule: full-clip canonical duplicate fraction > 0.10
        v2_collapsed = bool(dup_full > 0.10)
        kin_only = cid in KINEMATICS_ONLY_CLIPS
        yolo_mod = None if kin_only else (yolo_csgo if eff_game in ("csgo", "cs2") else yolo_val)

        v1_feat_p = (
            _REPO_ROOT
            / "data"
            / "derived"
            / "features"
            / "cheat"
            / ("cs2_exploratory" if is_cs2 else game)
            / f"{cid}_features.parquet"
        )
        df_f_old = pd.read_parquet(v1_feat_p)
        t0 = time.time()
        df_f_new = extract_or_reuse_features_v2(
            vpath=vpath,
            game=eff_game,
            cid=cid,
            collapse_dups_v2=v2_collapsed,
            collapse_dups_v1=v1_collapsed,
            v1_feat_path=v1_feat_p,
            kinematics_only=kin_only,
            yolo_model=yolo_mod,
        )
        dt_proc = round(time.time() - t0, 2)

        v2_feat_dir = cheat_feat_v2_root / ("cs2_exploratory" if is_cs2 else game)
        v2_feat_dir.mkdir(parents=True, exist_ok=True)
        v2_feat_p = v2_feat_dir / f"{cid}_features_v2.parquet"
        df_f_new.to_parquet(v2_feat_p, index=False)

        # Assemble v2 windows (using provenance-derived source_group!)
        df_w2_new = assemble_cheat_windows(
            df_f_new, cid, sgroup, eff_game, window_s=2.0, step_s=1.0, cap_max=35, seed=42
        )
        df_w4_new = assemble_cheat_windows(
            df_f_new, cid, sgroup, eff_game, window_s=4.0, step_s=2.0, cap_max=35, seed=42
        )

        if is_cs2:
            df_w2_old = w2_cs2_v1[w2_cs2_v1["clip_id"] == cid]
            df_w4_old = w4_cs2_v1[w4_cs2_v1["clip_id"] == cid]
            if not df_w2_new.empty:
                cs2_w2_v2_list.append(df_w2_new)
            if not df_w4_new.empty:
                cs2_w4_v2_list.append(df_w4_new)
        else:
            df_w2_old = w2_cheat_v1[w2_cheat_v1["clip_id"] == cid]
            df_w4_old = w4_cheat_v1[w4_cheat_v1["clip_id"] == cid]
            if not df_w2_new.empty:
                cheat_w2_v2_list.append(df_w2_new)
            if not df_w4_new.empty:
                cheat_w4_v2_list.append(df_w4_new)

        noise_v1 = compute_static_noise_from_df(df_f_old)
        noise_v2 = compute_static_noise_from_df(df_f_new)

        changed_flag = v1_collapsed != v2_collapsed
        print(
            f"[Cheat {idx:02d}/21] {cid:18} | dup_full={dup_full:.4f} (cap={dup_sep['capture_duplicate_frac']:.4f}, "
            f"ns={dup_sep['near_static_genuine_frac']:.4f}) | v1_col={v1_collapsed} -> v2_col={v2_collapsed} "
            f"| 2s: {len(df_w2_old)}->{len(df_w2_new)} ({dt_proc}s)",
            flush=True,
        )

        comp_entry = summarize_old_vs_new_clip(
            cid,
            eff_game,
            dup_full,
            dup_sep["capture_duplicate_frac"],
            v1_collapsed,
            v2_collapsed,
            df_f_old,
            df_f_new,
            df_w2_old,
            df_w2_new,
            df_w4_old,
            df_w4_new,
        )
        all_41_v1_vs_v2_manifest.append(comp_entry)
        if changed_flag:
            old_vs_new_affected.append(comp_entry)

        all_41_dup_separation.append(
            {
                "clip_id": cid,
                "population": "cheat_cs2_exploratory" if is_cs2 else f"cheat_{game}",
                "game": eff_game,
                "source_group": sgroup,
                "local_filename": fname,
                "v1_collapsed": v1_collapsed,
                "v2_collapsed": v2_collapsed,
                **dup_sep,
                "v1_static_noise": noise_v1,
                "v2_static_noise": noise_v2,
            }
        )

    # Also compute explicit Always-On collapse check on cheat_valorant_09 & clean_ext_csgo_01 for rule justification
    always_on_ablation = {}
    for ab_cid, ab_vpath, ab_game, ab_kin in [
        (
            "cheat_valorant_09",
            _REPO_ROOT / "data" / "cheat_clips" / "valorant" / "Valorant-Cheats-SnapYT.App.mp4",
            "valorant",
            False,
        ),
        (
            "clean_ext_csgo_01",
            _REPO_ROOT / "data" / "clean_clips" / "csgo" / "csgo_overpass_01_00-08_to_00-29.mp4",
            "csgo",
            False,
        ),
    ]:
        ym = yolo_csgo if ab_game == "csgo" else yolo_val
        df_ao_col = extract_clip_features_dedup(ab_vpath, ab_game, ab_cid, True, ab_kin, ym)
        df_ao_raw = extract_clip_features_dedup(ab_vpath, ab_game, ab_cid, False, ab_kin, ym)
        w2_ao_col = assemble_cheat_windows(df_ao_col, ab_cid, ab_cid, ab_game, 2.0, 1.0, 35, 42)
        w2_ao_raw = assemble_cheat_windows(df_ao_raw, ab_cid, ab_cid, ab_game, 2.0, 1.0, 35, 42)
        always_on_ablation[ab_cid] = {
            "raw_frames": len(df_ao_raw),
            "always_on_collapsed_frames": len(df_ao_col),
            "raw_2s_windows": len(w2_ao_raw),
            "always_on_2s_windows": len(w2_ao_col),
            "raw_acc_mean": round(float(w2_ao_raw["clip_acc_mean"].mean()), 5) if len(w2_ao_raw) else None,
            "always_on_acc_mean": round(float(w2_ao_col["clip_acc_mean"].mean()), 5) if len(w2_ao_col) else None,
            "raw_jerk_mean": round(float(w2_ao_raw["clip_jerk_mean"].mean()), 5) if len(w2_ao_raw) else None,
            "always_on_jerk_mean": round(float(w2_ao_col["clip_jerk_mean"].mean()), 5) if len(w2_ao_col) else None,
        }

    # Process 20 exploratory clean clips into *_v2
    clean_w2_v2_list = []
    clean_w4_v2_list = []

    with (
        _REPO_ROOT / "data" / "derived" / "windows_clean_controls" / "exploratory_clean_ingestion_summary.json"
    ).open("r", encoding="utf-8") as f:
        clean_v1_sum = {c["clip_id"]: c for c in json.load(f)["clips"]}

    for idx, r in enumerate(clean_rows, start=1):
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        fname = r["local_filename"].strip()
        # Use creator_channel if user filled it, else source_video!
        creator_val = (r.get("creator_channel") or "").strip()
        sgroup = creator_val if creator_val else r["source_video"].strip()
        vpath = _REPO_ROOT / "data" / "clean_clips" / game / fname

        dup_sep = analyze_clip_duplicates_and_static_noise(vpath, game)
        dup_full = dup_sep["dup_frac_full_canonical"]
        v1_collapsed = bool(clean_v1_sum[cid]["collapse_dups"])
        v2_collapsed = bool(dup_full > 0.10)

        v1_feat_p = (
            _REPO_ROOT
            / "data"
            / "derived"
            / "windows_clean_controls"
            / "exploratory_frame_features"
            / game
            / f"{cid}_exploratory_features.parquet"
        )
        df_f_old = pd.read_parquet(v1_feat_p)
        yolo_mod = yolo_csgo if game == "csgo" else yolo_val

        t0 = time.time()
        df_f_new = extract_or_reuse_features_v2(
            vpath=vpath,
            game=game,
            cid=cid,
            collapse_dups_v2=v2_collapsed,
            collapse_dups_v1=v1_collapsed,
            v1_feat_path=v1_feat_p,
            kinematics_only=False,
            yolo_model=yolo_mod,
        )
        dt_proc = round(time.time() - t0, 2)

        v2_feat_dir = clean_feat_v2_root / game
        v2_feat_dir.mkdir(parents=True, exist_ok=True)
        v2_feat_p = v2_feat_dir / f"{cid}_exploratory_features_v2.parquet"
        df_f_new.to_parquet(v2_feat_p, index=False)

        df_w2_new = assemble_cheat_windows(
            df_f_new, cid, sgroup, game, window_s=2.0, step_s=1.0, cap_max=35, seed=42
        )
        df_w4_new = assemble_cheat_windows(
            df_f_new, cid, sgroup, game, window_s=4.0, step_s=2.0, cap_max=35, seed=42
        )
        for df_w in (df_w2_new, df_w4_new):
            if not df_w.empty:
                df_w["label"] = "clean_external"
                df_w["is_provisional"] = True
                df_w["is_exploratory"] = True

        df_w2_old = w2_clean_ext_v1[w2_clean_ext_v1["clip_id"] == cid]
        df_w4_old = w4_clean_ext_v1[w4_clean_ext_v1["clip_id"] == cid]

        if not df_w2_new.empty:
            clean_w2_v2_list.append(df_w2_new)
        if not df_w4_new.empty:
            clean_w4_v2_list.append(df_w4_new)

        noise_v1 = compute_static_noise_from_df(df_f_old)
        noise_v2 = compute_static_noise_from_df(df_f_new)

        changed_flag = v1_collapsed != v2_collapsed
        print(
            f"[Clean {idx:02d}/20] {cid:21} | dup_full={dup_full:.4f} (cap={dup_sep['capture_duplicate_frac']:.4f}, "
            f"ns={dup_sep['near_static_genuine_frac']:.4f}) | v1_col={v1_collapsed} -> v2_col={v2_collapsed} "
            f"| 2s: {len(df_w2_old)}->{len(df_w2_new)} ({dt_proc}s)",
            flush=True,
        )

        comp_entry = summarize_old_vs_new_clip(
            cid,
            game,
            dup_full,
            dup_sep["capture_duplicate_frac"],
            v1_collapsed,
            v2_collapsed,
            df_f_old,
            df_f_new,
            df_w2_old,
            df_w2_new,
            df_w4_old,
            df_w4_new,
        )
        all_41_v1_vs_v2_manifest.append(comp_entry)
        if changed_flag:
            old_vs_new_affected.append(comp_entry)

        all_41_dup_separation.append(
            {
                "clip_id": cid,
                "population": f"clean_external_{game}",
                "game": game,
                "source_group": sgroup,
                "local_filename": fname,
                "v1_collapsed": v1_collapsed,
                "v2_collapsed": v2_collapsed,
                **dup_sep,
                "v1_static_noise": noise_v1,
                "v2_static_noise": noise_v2,
            }
        )

    # Save *_v2 window parquets
    df_cheat_w2_v2 = pd.concat(cheat_w2_v2_list, ignore_index=True)
    df_cheat_w4_v2 = pd.concat(cheat_w4_v2_list, ignore_index=True)
    df_cs2_w2_v2 = pd.concat(cs2_w2_v2_list, ignore_index=True)
    df_cs2_w4_v2 = pd.concat(cs2_w4_v2_list, ignore_index=True)
    df_clean_w2_v2 = pd.concat(clean_w2_v2_list, ignore_index=True)
    df_clean_w4_v2 = pd.concat(clean_w4_v2_list, ignore_index=True)

    out_cheat_w2_v2 = _REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_2s_cheat_v2.parquet"
    out_cheat_w4_v2 = _REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_4s_cheat_v2.parquet"
    out_cs2_w2_v2 = (
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "cs2_exploratory" / "windows_2s_cs2_v2.parquet"
    )
    out_cs2_w4_v2 = (
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "cs2_exploratory" / "windows_4s_cs2_v2.parquet"
    )
    out_clean_w2_v2 = (
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_2s_exploratory_clean_external_v2.parquet"
    )
    out_clean_w4_v2 = (
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_4s_exploratory_clean_external_v2.parquet"
    )

    df_cheat_w2_v2.to_parquet(out_cheat_w2_v2, index=False)
    df_cheat_w4_v2.to_parquet(out_cheat_w4_v2, index=False)
    df_cs2_w2_v2.to_parquet(out_cs2_w2_v2, index=False)
    df_cs2_w4_v2.to_parquet(out_cs2_w4_v2, index=False)
    df_clean_w2_v2.to_parquet(out_clean_w2_v2, index=False)
    df_clean_w4_v2.to_parquet(out_clean_w4_v2, index=False)

    print("\n" + "=" * 84, flush=True)
    print("Task 3: Auditing 539 Main Clean Dataset Clips via Stored Flow Parquets...", flush=True)
    print("=" * 84, flush=True)
    main_clean_flow_audit = audit_main_clean_stored_flow()

    print("\n" + "=" * 84, flush=True)
    print("Task 4: Static Noise-Floor Investigation on _v2 Collapsed Frames & Hypothesis Tests...", flush=True)
    print("=" * 84, flush=True)

    def _pop(p_name: str) -> list[dict]:
        return [x for x in all_41_dup_separation if x["population"] == p_name]

    cs_clean_items = _pop("clean_external_csgo")
    cs_cheat_items = _pop("cheat_csgo")
    va_clean_items = _pop("clean_external_valorant")
    va_cheat_items = _pop("cheat_valorant")

    noise_comparison = {
        "csgo": {
            "v1_median_metric": cohens_d_and_cliffs(
                [x["v1_static_noise"]["static_noise_floor_median"] for x in cs_clean_items],
                [x["v1_static_noise"]["static_noise_floor_median"] for x in cs_cheat_items],
            ),
            "v2_median_metric": cohens_d_and_cliffs(
                [x["v2_static_noise"]["static_noise_floor_median"] for x in cs_clean_items],
                [x["v2_static_noise"]["static_noise_floor_median"] for x in cs_cheat_items],
            ),
            "v1_mean_metric": cohens_d_and_cliffs(
                [x["v1_static_noise"]["static_noise_floor_mean"] for x in cs_clean_items],
                [x["v1_static_noise"]["static_noise_floor_mean"] for x in cs_cheat_items],
            ),
            "v2_mean_metric": cohens_d_and_cliffs(
                [x["v2_static_noise"]["static_noise_floor_mean"] for x in cs_clean_items],
                [x["v2_static_noise"]["static_noise_floor_mean"] for x in cs_cheat_items],
            ),
            "v2_nonzero_ge_1e5_median_metric": cohens_d_and_cliffs(
                [x["v2_static_noise"]["static_nonzero_ge_1e5_median"] for x in cs_clean_items],
                [
                    x["v2_static_noise"]["static_nonzero_ge_1e5_median"]
                    for x in cs_cheat_items
                    if x["v2_static_noise"]["static_nonzero_ge_1e5_median"] is not None
                ],
            ),
        },
        "valorant": {
            "v1_median_metric": cohens_d_and_cliffs(
                [x["v1_static_noise"]["static_noise_floor_median"] for x in va_clean_items],
                [x["v1_static_noise"]["static_noise_floor_median"] for x in va_cheat_items],
            ),
            "v2_median_metric": cohens_d_and_cliffs(
                [x["v2_static_noise"]["static_noise_floor_median"] for x in va_clean_items],
                [x["v2_static_noise"]["static_noise_floor_median"] for x in va_cheat_items],
            ),
            "v1_mean_metric": cohens_d_and_cliffs(
                [x["v1_static_noise"]["static_noise_floor_mean"] for x in va_clean_items],
                [x["v1_static_noise"]["static_noise_floor_mean"] for x in va_cheat_items],
            ),
            "v2_mean_metric": cohens_d_and_cliffs(
                [x["v2_static_noise"]["static_noise_floor_mean"] for x in va_clean_items],
                [x["v2_static_noise"]["static_noise_floor_mean"] for x in va_cheat_items],
            ),
            "v2_nonzero_ge_1e5_median_metric": cohens_d_and_cliffs(
                [x["v2_static_noise"]["static_nonzero_ge_1e5_median"] for x in va_clean_items],
                [
                    x["v2_static_noise"]["static_nonzero_ge_1e5_median"]
                    for x in va_cheat_items
                    if x["v2_static_noise"]["static_nonzero_ge_1e5_median"] is not None
                ],
            ),
        },
    }

    # Empirical hypothesis tests across the 40 CS:GO + Valorant clips (excl CS2)
    items_40 = cs_clean_items + cs_cheat_items + va_clean_items + va_cheat_items
    nf_med_40 = np.array([x["v2_static_noise"]["static_noise_floor_median"] for x in items_40], dtype=float)
    zfrac_40 = np.array([x["v2_static_noise"]["static_zero_lt_1e5_frac"] for x in items_40], dtype=float)
    qmad_40 = np.array([x["quiet_pair_median_mad"] for x in items_40], dtype=float)
    qpx1_40 = np.array([x["quiet_pair_median_px_gt1_frac"] for x in items_40], dtype=float)
    ltex_40 = np.array([x["v2_static_noise"]["static_low_texture_frac"] for x in items_40], dtype=float)

    noise_hypothesis_tests = {
        "H1_zero_flow_pairs_in_static_period": {
            "description": (
                "Fraction of v2 static_period frames with norm_mag < 1e-5 (caused by dead-zone H.264 "
                "macroblock skipping or <10% uncollapsed duplicate/freeze frames)"
            ),
            "pearson_r_with_v2_noise_median": round(float(np.corrcoef(zfrac_40, nf_med_40)[0, 1]), 4),
            "spearman_rho_with_v2_noise_median": round(float(spearmanr(zfrac_40, nf_med_40).statistic), 4),
            "csgo_clean_mean_zero_frac": round(
                float(np.mean([x["v2_static_noise"]["static_zero_lt_1e5_frac"] for x in cs_clean_items])), 4
            ),
            "csgo_cheat_mean_zero_frac": round(
                float(np.mean([x["v2_static_noise"]["static_zero_lt_1e5_frac"] for x in cs_cheat_items])), 4
            ),
            "valorant_clean_mean_zero_frac": round(
                float(np.mean([x["v2_static_noise"]["static_zero_lt_1e5_frac"] for x in va_clean_items])), 4
            ),
            "valorant_cheat_mean_zero_frac": round(
                float(np.mean([x["v2_static_noise"]["static_zero_lt_1e5_frac"] for x in va_cheat_items])), 4
            ),
        },
        "H2_quiet_frame_pixel_jitter_mad_005_to_200": {
            "description": (
                "Median pixel MAD and fraction of pixels changing by >1 gray level on non-identical "
                "quiet frames (0.05 <= mad < 2.0): tests live camera micro-aim / grain vs flat skipped blocks"
            ),
            "pearson_r_quiet_mad_with_v2_noise_median": round(float(np.corrcoef(qmad_40, nf_med_40)[0, 1]), 4),
            "spearman_rho_quiet_mad_with_v2_noise_median": round(
                float(spearmanr(qmad_40, nf_med_40).statistic), 4
            ),
            "pearson_r_px_gt1_with_v2_noise_median": round(float(np.corrcoef(qpx1_40, nf_med_40)[0, 1]), 4),
            "csgo_clean_mean_quiet_mad": round(
                float(np.mean([x["quiet_pair_median_mad"] for x in cs_clean_items])), 4
            ),
            "csgo_cheat_mean_quiet_mad": round(
                float(np.mean([x["quiet_pair_median_mad"] for x in cs_cheat_items])), 4
            ),
            "valorant_clean_mean_quiet_mad": round(
                float(np.mean([x["quiet_pair_median_mad"] for x in va_clean_items])), 4
            ),
            "valorant_cheat_mean_quiet_mad": round(
                float(np.mean([x["quiet_pair_median_mad"] for x in va_cheat_items])), 4
            ),
        },
        "H3_roi_low_texture_fraction": {
            "description": "Fraction of static_period frames flagged low_texture (Laplacian var < 30)",
            "pearson_r_with_v2_noise_median": round(float(np.corrcoef(ltex_40, nf_med_40)[0, 1]), 4),
            "spearman_rho_with_v2_noise_median": round(float(spearmanr(ltex_40, nf_med_40).statistic), 4),
            "csgo_clean_mean_low_tex": round(
                float(np.mean([x["v2_static_noise"]["static_low_texture_frac"] for x in cs_clean_items])), 4
            ),
            "csgo_cheat_mean_low_tex": round(
                float(np.mean([x["v2_static_noise"]["static_low_texture_frac"] for x in cs_cheat_items])), 4
            ),
            "valorant_clean_mean_low_tex": round(
                float(np.mean([x["v2_static_noise"]["static_low_texture_frac"] for x in va_clean_items])), 4
            ),
            "valorant_cheat_mean_low_tex": round(
                float(np.mean([x["v2_static_noise"]["static_low_texture_frac"] for x in va_cheat_items])), 4
            ),
        },
    }

    print("\n" + "=" * 84, flush=True)
    print("Task 5: Window-Gate Bitrate Sensitivity & Task 7: Part 4 Seeded 35-Window Helper...", flush=True)
    print("=" * 84, flush=True)
    window_gate_sensitivity = audit_window_gate_bitrate_sensitivity()

    # Task 7: Pure Part 4 helper dry-run (counts only — zero model scoring!)
    part4_helper_preview = {}
    for name, df_sub in [
        ("cheat_csgo_2s_v2", df_cheat_w2_v2[df_cheat_w2_v2["game"] == "csgo"]),
        ("cheat_csgo_4s_v2", df_cheat_w4_v2[df_cheat_w4_v2["game"] == "csgo"]),
        ("cheat_valorant_2s_v2", df_cheat_w2_v2[df_cheat_w2_v2["game"] == "valorant"]),
        ("cheat_valorant_4s_v2", df_cheat_w4_v2[df_cheat_w4_v2["game"] == "valorant"]),
        ("clean_ext_csgo_2s_v2", df_clean_w2_v2[df_clean_w2_v2["game"] == "csgo"]),
        ("clean_ext_valorant_2s_v2", df_clean_w2_v2[df_clean_w2_v2["game"] == "valorant"]),
    ]:
        capped_df, counts_df = cap_windows_per_source_group(
            df_sub, group_col="source_group", cap_per_group=35, seed=42
        )
        part4_helper_preview[name] = {
            "raw_total_windows": int(len(df_sub)),
            "capped_total_windows": int(len(capped_df)),
            "groups_count": int(len(counts_df)),
            "per_group_counts": counts_df.to_dict(orient="records"),
        }

    # Verify all frozen files untouched
    post_machine_hashes = {p: sha256_file(_REPO_ROOT / p) for p in frozen_machine_paths}
    hash_verification = {}
    for p in frozen_machine_paths:
        assert pre_machine_hashes[p] == post_machine_hashes[p], f"CRITICAL: {p} mutated!"
        hash_verification[p] = {
            "pre_run_sha256": pre_machine_hashes[p],
            "post_run_sha256": post_machine_hashes[p],
            "unchanged_during_run": True,
        }
    for p in human_csv_paths:
        end_sha = sha256_file(_REPO_ROOT / p)
        hash_verification[p] = {
            "pre_csv_op_sha256": pre_csv_hashes[p],
            "post_csv_op_sha256": post_csv_hashes[p],
            "concurrent_external_user_edit_during_video_run": post_csv_hashes[p] != end_sha,
            "unchanged_during_run": pre_csv_hashes[p] == post_csv_hashes[p],
        }

    out_json = _REPO_ROOT / "reports" / "week6" / "gate_step4_diagnostics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t_start_all, 2),
        "disclaimer": (
            "WEEK 6 GATE STEP 4 PIPELINE & CONFOUND DIAGNOSTICS ONLY — "
            "ZERO MODEL SCORING, ZERO TRAINING, NOT EVIDENCE OF DETECTION."
        ),
        "runtime_hash_verification": hash_verification,
        "gate_validation": gate_val,
        "v2_window_totals": {
            "cheat_2s_v1_by_game": w2_cheat_v1["game"].value_counts().to_dict(),
            "cheat_2s_v2_by_game": df_cheat_w2_v2["game"].value_counts().to_dict(),
            "cheat_4s_v1_by_game": w4_cheat_v1["game"].value_counts().to_dict(),
            "cheat_4s_v2_by_game": df_cheat_w4_v2["game"].value_counts().to_dict(),
            "cs2_2s_v1": len(w2_cs2_v1),
            "cs2_2s_v2": len(df_cs2_w2_v2),
            "cs2_4s_v1": len(w4_cs2_v1),
            "cs2_4s_v2": len(df_cs2_w4_v2),
            "clean_ext_2s_v1_by_game": w2_clean_ext_v1["game"].value_counts().to_dict(),
            "clean_ext_2s_v2_by_game": df_clean_w2_v2["game"].value_counts().to_dict(),
            "clean_ext_4s_v1_by_game": w4_clean_ext_v1["game"].value_counts().to_dict(),
            "clean_ext_4s_v2_by_game": df_clean_w4_v2["game"].value_counts().to_dict(),
        },
        "affected_clips_old_vs_new": old_vs_new_affected,
        "always_on_rule_ablation": always_on_ablation,
        "all_41_v1_vs_v2_manifest": all_41_v1_vs_v2_manifest,
        "all_41_capture_dup_vs_near_static": all_41_dup_separation,
        "main_clean_stored_flow_audit": main_clean_flow_audit,
        "v2_noise_floor_investigation": {
            "v1_vs_v2_gaps": noise_comparison,
            "hypothesis_tests": noise_hypothesis_tests,
        },
        "window_gate_bitrate_sensitivity": window_gate_sensitivity,
        "part4_group_cap_helper_preview": part4_helper_preview,
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved complete Step 4 diagnostics -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

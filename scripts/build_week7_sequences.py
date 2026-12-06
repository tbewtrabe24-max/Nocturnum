"""scripts/build_week7_sequences.py
Week 7 Part 1: Build cadence-normalised per-window sequences aligned 1-to-1 with
`data/derived/windows/windows_2s.parquet` (12,042 rows) and `windows_4s.parquet` (5,774 rows).

Outputs written strictly under `data/derived/sequences/` and `reports/week7/`:
- `data/derived/sequences/sequences_2s_30hz.npz` + `meta_2s_30hz.parquet`  (shape: [12042, 60, 4])
- `data/derived/sequences/sequences_4s_30hz.npz` + `meta_4s_30hz.parquet`  (shape: [5774, 120, 4])
- `data/derived/sequences/sequences_2s_16hz.npz` + `meta_2s_16hz.parquet`  (shape: [12042, 32, 4])
- `data/derived/sequences/csgo_expert_dedup_windows_2s.parquet` (corrected-input 20-feature tabular
  diagnostic for frozen Week 6 models on deduplicated `csgo_expert` frames, aligned to the 330 windows)
- `reports/week7/sequence_build_report.json`

Strictly clean-only: never reads any cheat parquet or cheat clip.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.sequence_builder import (
    FORBIDDEN_SEQUENCE_CHANNELS,
    SEQUENCE_CHANNELS,
    V_FLOOR_NORM,
    assert_no_cheat_path,
    deduplicate_clip_stored_flow,
    resample_window_to_fixed_grid,
)
from scripts.extract_scalar_flow_features import REVERSAL_THRESH_DEG_S

FEATURES_BASE = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"
WINDOWS_BASE = _REPO_ROOT / "data" / "derived" / "windows"
OUT_SEQ_DIR = _REPO_ROOT / "data" / "derived" / "sequences"
OUT_REPORT_DIR = _REPO_ROOT / "reports" / "week7"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_dedup_tabular_features_for_clip(df_u: pd.DataFrame) -> pd.DataFrame:
    """Recompute the 20 kinematic tabular features on deduplicated frames using true `dt_true`
    (for the Part 3 corrected-input `csgo_expert` diagnostic on frozen Week 6 models)."""
    df = df_u.copy()
    n = len(df)
    # Rescale per-frame norm_mag / norm_med_dx / norm_med_dy by 1/delta_frames to keep
    # per-container-tick rate parity? Wait: in Week 4/5, `norm_mag` is per-step displacement / W,
    # whereas `clip_acc`, `clip_jerk`, and `nominal_ang_speed_deg_s` divide by `dt_true`!
    # In Week 5 `process_cheat_clips_full.py`: `norm_mag = mag / W` (between unique frames),
    # `acc[1:] = abs(diff(v)) / dts[1:]`, `jerk[2:] = abs(diff(acc[1:])) / dts[2:]`.
    # Wait: for 16-in-32 telecine (`dt_true = 2/32 = 1/16`), `mag` between unique frames IS the
    # displacement over `1/16s` (2x larger than a 1/32s displacement!), while `ang_speed = atan(mag/fx) / dt_true`
    # is invariant! Dividing `v` by `delta_frames` normalizes displacement to per-32Hz-tick scale
    # so `norm_mag` matches 32Hz `csgo_competitive` scale too! Let's normalize `v_rate = norm_mag / delta_frames`
    # (equivalent to `norm_mag / (dt_true * 32.0)`) so both `norm_mag` and `nominal_ang_speed` reflect
    # true physical speed without 2x half-rate step inflation!
    d_fr = df["delta_frames_true"].to_numpy(dtype=float)
    dts = df["dt_true"].to_numpy(dtype=float)
    v = df["norm_mag"].to_numpy(dtype=float) / d_fr
    dx = df["norm_med_dx"].to_numpy(dtype=float) / d_fr
    dy = df["norm_med_dy"].to_numpy(dtype=float) / d_fr
    ang_vx = df["ang_vel_x_true"].to_numpy(dtype=float)
    ang_spd = df["ang_vel_mag_true"].to_numpy(dtype=float)

    acc = np.zeros(n, dtype=float)
    if n > 1:
        acc[1:] = np.abs(np.diff(v)) / np.maximum(dts[1:], 1e-4)
    jerk = np.zeros(n, dtype=float)
    if n > 2:
        jerk[2:] = np.abs(np.diff(acc[1:])) / np.maximum(dts[2:], 1e-4)

    denom_v = np.maximum(v, V_FLOOR_NORM)
    log_jov = np.log1p(jerk / denom_v)

    static_p = v < V_FLOOR_NORM
    low_tex = df["low_texture"].to_numpy(dtype=bool)
    scene_cut = df["scene_cut"].to_numpy(dtype=bool)
    moving = (~static_p) & (~low_tex) & (~scene_cut)
    clean_v = v[moving] if int(np.sum(moving)) > 10 else v
    clip_med_v = max(float(np.median(clean_v)), V_FLOOR_NORM)

    peak_om = v / clip_med_v
    med_dt = float(np.median(dts)) if n > 0 else (1.0 / 32.0)
    win_10s = max(3, int(round(10.0 / max(med_dt, 1e-4))))
    max_om_10s = pd.Series(v).rolling(window=win_10s, min_periods=1, center=True).max().to_numpy() / clip_med_v

    df["norm_mag_dedup"] = v
    df["norm_med_dx_dedup"] = dx
    df["norm_med_dy_dedup"] = dy
    df["nominal_ang_speed_dedup"] = ang_spd
    df["clip_acc_dedup"] = acc
    df["clip_jerk_dedup"] = jerk
    df["clip_log_jerk_over_vel_dedup"] = log_jov
    df["clip_peak_over_med_dedup"] = peak_om
    df["clip_max_over_med_dedup"] = max_om_10s
    return df


def assemble_dedup_expert_2s_windows(
    w2_expert: pd.DataFrame,
    dedup_clips_map: dict[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    """Recompute the 20 tabular features on the exact 330 `csgo_expert` 2s windows
    after capture-duplicate removal (corrected-input diagnostic for frozen Week 6 models)."""
    out_rows = []
    for _, wrow in w2_expert.iterrows():
        stem = str(wrow["source_stem"])
        df_u = dedup_clips_map[("csgo_expert", stem)]
        df_d = build_dedup_tabular_features_for_clip(df_u)
        ts = df_d["timestamp_s"].to_numpy(dtype=float)
        ws = float(wrow["window_start_s"])
        we = float(wrow["window_end_s"])
        sl = df_d[(ts >= ws) & (ts <= we)]
        if len(sl) < 2:
            # Fallback nearest frames if window boundary fell tight
            idx_c = np.argsort(np.abs(ts - 0.5 * (ws + we)))[:4]
            sl = df_d.iloc[sorted(idx_c)]

        dx_s = sl["norm_med_dx_dedup"].to_numpy(dtype=float)
        sign_chg = int(np.sum((dx_s[:-1] * dx_s[1:]) < 0)) if len(dx_s) > 1 else 0
        rev_rate = round(sign_chg / float(wrow["window_duration_s"]), 3)

        rec = dict(wrow)
        rec["n_frames_dedup"] = int(len(sl))
        rec["clip_log_jerk_over_vel_mean"] = round(float(sl["clip_log_jerk_over_vel_dedup"].mean()), 5)
        rec["clip_log_jerk_over_vel_std"] = round(float(sl["clip_log_jerk_over_vel_dedup"].std(ddof=0)), 5)
        rec["clip_acc_mean"] = round(float(sl["clip_acc_dedup"].mean()), 5)
        rec["clip_acc_std"] = round(float(sl["clip_acc_dedup"].std(ddof=0)), 5)
        rec["clip_acc_p95"] = round(float(np.percentile(sl["clip_acc_dedup"], 95)), 5)
        rec["clip_jerk_mean"] = round(float(sl["clip_jerk_dedup"].mean()), 5)
        rec["clip_jerk_std"] = round(float(sl["clip_jerk_dedup"].std(ddof=0)), 5)
        rec["clip_jerk_p95"] = round(float(np.percentile(sl["clip_jerk_dedup"], 95)), 5)
        rec["clip_peak_over_med_mean"] = round(float(sl["clip_peak_over_med_dedup"].mean()), 5)
        rec["clip_peak_over_med_p95"] = round(float(np.percentile(sl["clip_peak_over_med_dedup"], 95)), 5)
        rec["clip_max_over_med"] = round(float(sl["clip_max_over_med_dedup"].mean()), 5)
        rec["norm_med_dx_mean"] = round(float(sl["norm_med_dx_dedup"].mean()), 6)
        rec["norm_med_dy_mean"] = round(float(sl["norm_med_dy_dedup"].mean()), 6)
        rec["norm_mag_mean"] = round(float(sl["norm_mag_dedup"].mean()), 6)
        rec["norm_mag_std"] = round(float(sl["norm_mag_dedup"].std(ddof=0)), 6)
        rec["norm_mag_p95"] = round(float(np.percentile(sl["norm_mag_dedup"], 95)), 6)
        rec["nominal_ang_speed_mean"] = round(float(sl["nominal_ang_speed_dedup"].mean()), 4)
        rec["nominal_ang_speed_median"] = round(float(sl["nominal_ang_speed_dedup"].median()), 4)
        rec["nominal_ang_speed_p95"] = round(float(np.percentile(sl["nominal_ang_speed_dedup"], 95)), 4)
        rec["reversal_rate_per_sec"] = rev_rate
        out_rows.append(rec)
    return pd.DataFrame(out_rows)


def main() -> None:
    t0 = time.time()
    frozen_paths = [
        "configs/week6_frozen.yaml",
        "data/derived/models/week6/models_manifest.json",
        "data/derived/windows/windows_2s.parquet",
        "data/derived/windows/windows_4s.parquet",
    ]
    pre_hashes = {p: sha256_file(_REPO_ROOT / p) for p in frozen_paths}

    w2_path = WINDOWS_BASE / "windows_2s.parquet"
    w4_path = WINDOWS_BASE / "windows_4s.parquet"
    assert_no_cheat_path(w2_path)
    assert_no_cheat_path(w4_path)

    df_w2 = pd.read_parquet(w2_path)
    df_w4 = pd.read_parquet(w4_path)

    # Assign deterministic window_id matching row index + clip_id + window_start_s
    df_w2["window_id"] = [
        f"w2_{i:05d}_{r.clip_id}_{r.window_start_s:.3f}" for i, r in df_w2.iterrows()
    ]
    df_w4["window_id"] = [
        f"w4_{i:05d}_{r.clip_id}_{r.window_start_s:.3f}" for i, r in df_w4.iterrows()
    ]

    # Collect all unique (domain, source_stem) pairs needed across 2s and 4s
    needed_clips = sorted(
        set(zip(df_w2["domain"], df_w2["source_stem"]))
        | set(zip(df_w4["domain"], df_w4["source_stem"]))
    )
    print(f"Loading & deduplicating {len(needed_clips)} clean clips from stored per-frame flow...", flush=True)

    dedup_clips: dict[tuple[str, str], pd.DataFrame] = {}
    clip_stats_list: list[dict] = []
    clip_stats_map: dict[tuple[str, str], dict] = {}

    for dom, stem in needed_clips:
        fp = FEATURES_BASE / dom / f"{stem}_features.parquet"
        assert_no_cheat_path(fp)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing stored flow parquet: {fp}")
        df_c = pd.read_parquet(
            fp,
            columns=[
                "clip_id",
                "source_stem",
                "fps",
                "frame_index",
                "timestamp_s",
                "norm_med_dx",
                "norm_med_dy",
                "norm_mag",
                "nominal_ang_vel_x_deg_s",
                "nominal_ang_vel_y_deg_s",
                "nominal_ang_speed_deg_s",
                "static_period",
                "low_texture",
                "scene_cut",
            ],
        )
        df_u, st = deduplicate_clip_stored_flow(df_c)
        dedup_clips[(dom, stem)] = df_u
        st_full = {"domain": dom, "source_stem": stem, **st}
        clip_stats_list.append(st_full)
        clip_stats_map[(dom, stem)] = st_full

    OUT_SEQ_DIR.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    def _build_and_save(
        df_win: pd.DataFrame,
        window_s: float,
        target_hz: float,
        tag: str,
    ) -> dict:
        n_w = len(df_win)
        t_len = int(round(window_s * target_hz))
        X = np.zeros((n_w, t_len, len(SEQUENCE_CHANNELS)), dtype=np.float32)

        cap_dup_fracs = np.zeros(n_w, dtype=np.float32)
        eff_fps_arr = np.zeros(n_w, dtype=np.float32)

        for i, row in enumerate(df_win.itertuples(index=False)):
            key = (row.domain, row.source_stem)
            df_u = dedup_clips[key]
            X[i] = resample_window_to_fixed_grid(
                df_u,
                window_start_s=float(row.window_start_s),
                window_duration_s=float(window_s),
                target_hz=target_hz,
            )
            st = clip_stats_map[key]
            cap_dup_fracs[i] = st["capture_dup_frac"]
            eff_fps_arr[i] = st["effective_unique_fps"]

        assert np.isfinite(X).all(), f"Non-finite values in {tag}!"

        meta_cols = [
            "window_id",
            "clip_id",
            "source_stem",
            "domain",
            "game",
            "window_duration_s",
            "window_start_s",
            "window_end_s",
            "n_frames",
            "moving_fraction",
            "default_split",
            "lomo_fold1",
            "lomo_fold2",
            "lomo_fold3",
            "match_id",
            "round_id",
            "player_id",
        ]
        meta = df_win[meta_cols].copy().reset_index(drop=True)
        meta["row_index"] = np.arange(n_w, dtype=np.int64)
        meta["capture_dup_frac"] = cap_dup_fracs
        meta["pulldown_present"] = (cap_dup_fracs > 0.02).astype(int)
        meta["effective_unique_fps"] = eff_fps_arr

        npz_path = OUT_SEQ_DIR / f"sequences_{tag}.npz"
        meta_path = OUT_SEQ_DIR / f"meta_{tag}.parquet"
        np.savez_compressed(
            npz_path,
            X=X,
            channels=np.array(SEQUENCE_CHANNELS),
            target_hz=np.array([target_hz], dtype=np.float32),
            window_duration_s=np.array([window_s], dtype=np.float32),
        )
        meta.to_parquet(meta_path, index=False)
        print(
            f"Saved {tag}: X.shape={X.shape} -> {npz_path.name} ({npz_path.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
        return {
            "tag": tag,
            "npz_path": str(npz_path),
            "meta_path": str(meta_path),
            "shape": list(X.shape),
            "target_hz": target_hz,
            "window_duration_s": window_s,
            "channels": list(SEQUENCE_CHANNELS),
            "n_windows": int(n_w),
            "by_domain": meta["domain"].value_counts().to_dict(),
            "npz_sha256": sha256_file(npz_path),
        }

    art_2s_30 = _build_and_save(df_w2, 2.0, 30.0, "2s_30hz")
    art_4s_30 = _build_and_save(df_w4, 4.0, 30.0, "4s_30hz")
    art_2s_16 = _build_and_save(df_w2, 2.0, 16.0, "2s_16hz")

    # Build corrected-input deduplicated csgo_expert 2s tabular windows for frozen Week 6 diagnostic
    w2_exp = df_w2[df_w2["domain"] == "csgo_expert"].reset_index(drop=True)
    df_exp_dedup = assemble_dedup_expert_2s_windows(w2_exp, dedup_clips)
    exp_dedup_path = OUT_SEQ_DIR / "csgo_expert_dedup_windows_2s.parquet"
    df_exp_dedup.to_parquet(exp_dedup_path, index=False)
    print(f"Saved deduplicated csgo_expert 2s diagnostic windows ({len(df_exp_dedup)} rows) -> {exp_dedup_path.name}", flush=True)

    # Summarize effective unique-frame rates per clean domain
    df_st = pd.DataFrame(clip_stats_list)
    dom_rate_summary = {}
    for dom, grp in df_st.groupby("domain"):
        dom_rate_summary[str(dom)] = {
            "n_clips_in_windows": int(len(grp)),
            "container_fps": float(grp["container_fps"].iloc[0]),
            "capture_dup_frac_median": round(float(grp["capture_dup_frac"].median()), 4),
            "capture_dup_frac_mean": round(float(grp["capture_dup_frac"].mean()), 4),
            "capture_dup_frac_max": round(float(grp["capture_dup_frac"].max()), 4),
            "effective_unique_fps_median": round(float(grp["effective_unique_fps"].median()), 2),
            "effective_unique_fps_mean": round(float(grp["effective_unique_fps"].mean()), 2),
            "effective_unique_fps_min": round(float(grp["effective_unique_fps"].min()), 2),
            "effective_unique_fps_max": round(float(grp["effective_unique_fps"].max()), 2),
        }

    # Verify frozen files unchanged
    post_hashes = {p: sha256_file(_REPO_ROOT / p) for p in frozen_paths}
    hash_check = {}
    for p in frozen_paths:
        assert pre_hashes[p] == post_hashes[p], f"CRITICAL: {p} mutated!"
        hash_check[p] = {"sha256": pre_hashes[p], "unchanged": True}

    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "channels": list(SEQUENCE_CHANNELS),
        "forbidden_channels_excluded": list(FORBIDDEN_SEQUENCE_CHANNELS),
        "dedup_rule": "Remove stored-flow active-bracketed capture duplicates at ANY fraction; keep near-static frames; rescale angular velocity by true delta_frames / fps.",
        "redecode_used": False,
        "redecode_justification": "Validated r_x=0.999975, r_y=0.999471 (MAE=0.030 deg/s) between stored_flow/delta_frames and direct unique-frame re-decode on expert_1654766145.",
        "artifacts": {
            "2s_30hz": art_2s_30,
            "4s_30hz": art_4s_30,
            "2s_16hz": art_2s_16,
            "csgo_expert_dedup_windows_2s": {
                "path": str(exp_dedup_path),
                "rows": int(len(df_exp_dedup)),
            },
        },
        "effective_unique_fps_by_clean_domain": dom_rate_summary,
        "frozen_file_hash_check": hash_check,
    }
    rep_path = OUT_REPORT_DIR / "sequence_build_report.json"
    with rep_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved sequence build report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()

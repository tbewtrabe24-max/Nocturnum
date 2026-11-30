"""scripts/audit_feature_shift_p7_vs_p5.py
Audit feature shift between poly_n=7 (estimator 1) and poly_n=5 (estimator 2) on the same clips.

Compares:
- Velocity (norm_mag)
- Acceleration & Jerk
- clip_jerk_over_vel & clip_log_jerk_over_vel
- clip_peak_over_med & clip_max_over_med (10s rolling window)
- clip_reversal_rate (reversals/sec)
"""

from __future__ import annotations

import json
import pathlib
import sys
import cv2
import h5py
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from scripts.extract_scalar_flow_features import (
    extract_clip_flow_features,
    extract_teapearce_hdf5_features,
)


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    std_x = float(np.std(x))
    std_y = float(np.std(y))
    if std_x < 1e-9 or std_y < 1e-9:
        return 1.0 if np.allclose(x, y) else 0.0
    val = np.corrcoef(x, y)[0, 1]
    return float(val) if not np.isnan(val) else 0.0


def run_shift_audit() -> dict:
    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    manifest = pd.read_csv(manifest_p)

    # 2 CS:GO clips, 2 Valorant clips, 2 TeaPearce clips (first 600 frames each)
    csgo_clips = manifest[manifest["label_pairing_method"] == "exact_stem"].head(2)
    val_clips = manifest[manifest["subset"] == "valorant"].head(2)
    tp_files = sorted(list((_REPO_ROOT / "dataset_aim_expert").glob("*.hdf5")))[:2]

    params_p7 = {"pyr_scale": 0.5, "levels": 5, "winsize": 25, "iterations": 3, "poly_n": 7, "poly_sigma": 1.5, "flags": 0}
    params_p5 = {"pyr_scale": 0.5, "levels": 5, "winsize": 25, "iterations": 3, "poly_n": 5, "poly_sigma": 1.1, "flags": 0}

    # 1. CS:GO
    csgo_shifts = []
    for _, row in csgo_clips.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        df_p7 = extract_clip_flow_features(vid_p, "csgo", vid_p.stem, 32.0, 1.0, (0.20, 0.75, 0.20, 0.80), params_p7, max_frames=600)
        df_p5 = extract_clip_flow_features(vid_p, "csgo", vid_p.stem, 32.0, 1.0, (0.20, 0.75, 0.20, 0.80), params_p5, max_frames=600)

        corr_v = safe_corr(df_p7["norm_mag"].to_numpy(), df_p5["norm_mag"].to_numpy())
        corr_j = safe_corr(df_p7["clip_log_jerk_over_vel"].to_numpy(), df_p5["clip_log_jerk_over_vel"].to_numpy())
        corr_rev = safe_corr(df_p7["clip_reversal_rate"].to_numpy(), df_p5["clip_reversal_rate"].to_numpy())
        corr_max_med = safe_corr(df_p7["clip_max_over_med"].to_numpy(), df_p5["clip_max_over_med"].to_numpy())

        mean_v_p7 = float(df_p7["norm_mag"].mean())
        mean_v_p5 = float(df_p5["norm_mag"].mean())
        pct_shift_v = (mean_v_p5 - mean_v_p7) / mean_v_p7 * 100 if mean_v_p7 > 0 else 0.0

        csgo_shifts.append({
            "clip_id": vid_p.stem,
            "corr_velocity": round(corr_v, 4),
            "corr_log_jerk_over_vel": round(corr_j, 4),
            "corr_reversal_rate": round(corr_rev, 4),
            "corr_max_over_med_10s": round(corr_max_med, 4),
            "mean_v_p7": round(mean_v_p7, 6),
            "mean_v_p5": round(mean_v_p5, 6),
            "pct_shift_velocity": round(pct_shift_v, 2),
        })

    # 2. Valorant
    val_shifts = []
    for _, row in val_clips.iterrows():
        vid_p = pathlib.Path(row["video_path"])
        df_p7 = extract_clip_flow_features(vid_p, "valorant", vid_p.stem, 60.0, 0.5, (0.25, 0.75, 0.25, 0.75), params_p7, max_frames=600)
        df_p5 = extract_clip_flow_features(vid_p, "valorant", vid_p.stem, 60.0, 0.5, (0.25, 0.75, 0.25, 0.75), params_p5, max_frames=600)

        corr_v = safe_corr(df_p7["norm_mag"].to_numpy(), df_p5["norm_mag"].to_numpy())
        corr_j = safe_corr(df_p7["clip_log_jerk_over_vel"].to_numpy(), df_p5["clip_log_jerk_over_vel"].to_numpy())
        corr_rev = safe_corr(df_p7["clip_reversal_rate"].to_numpy(), df_p5["clip_reversal_rate"].to_numpy())
        corr_max_med = safe_corr(df_p7["clip_max_over_med"].to_numpy(), df_p5["clip_max_over_med"].to_numpy())

        mean_v_p7 = float(df_p7["norm_mag"].mean())
        mean_v_p5 = float(df_p5["norm_mag"].mean())
        pct_shift_v = (mean_v_p5 - mean_v_p7) / mean_v_p7 * 100 if mean_v_p7 > 0 else 0.0

        val_shifts.append({
            "clip_id": vid_p.stem,
            "corr_velocity": round(corr_v, 4),
            "corr_log_jerk_over_vel": round(corr_j, 4),
            "corr_reversal_rate": round(corr_rev, 4),
            "corr_max_over_med_10s": round(corr_max_med, 4),
            "mean_v_p7": round(mean_v_p7, 6),
            "mean_v_p5": round(mean_v_p5, 6),
            "pct_shift_velocity": round(pct_shift_v, 2),
        })

    # 3. TeaPearce
    tp_shifts = []
    for hp in tp_files:
        df_p7 = extract_teapearce_hdf5_features(hp, hp.stem, max_frames=600, flow_params=params_p7)
        df_p5 = extract_teapearce_hdf5_features(hp, hp.stem, max_frames=600, flow_params=params_p5)

        corr_v = safe_corr(df_p7["norm_mag"].to_numpy(), df_p5["norm_mag"].to_numpy())
        corr_j = safe_corr(df_p7["clip_log_jerk_over_vel"].to_numpy(), df_p5["clip_log_jerk_over_vel"].to_numpy())
        corr_rev = safe_corr(df_p7["clip_reversal_rate"].to_numpy(), df_p5["clip_reversal_rate"].to_numpy())
        corr_max_med = safe_corr(df_p7["clip_max_over_med"].to_numpy(), df_p5["clip_max_over_med"].to_numpy())

        mean_v_p7 = float(df_p7["norm_mag"].mean())
        mean_v_p5 = float(df_p5["norm_mag"].mean())
        pct_shift_v = (mean_v_p5 - mean_v_p7) / mean_v_p7 * 100 if mean_v_p7 > 0 else 0.0

        tp_shifts.append({
            "clip_id": hp.stem,
            "corr_velocity": round(corr_v, 4),
            "corr_log_jerk_over_vel": round(corr_j, 4),
            "corr_reversal_rate": round(corr_rev, 4),
            "corr_max_over_med_10s": round(corr_max_med, 4),
            "mean_v_p7": round(mean_v_p7, 6),
            "mean_v_p5": round(mean_v_p5, 6),
            "pct_shift_velocity": round(pct_shift_v, 2),
        })

    return {
        "csgo": csgo_shifts,
        "valorant": val_shifts,
        "teapearce": tp_shifts,
    }


def main() -> None:
    print("Running feature shift audit between poly_n=7 and poly_n=5 on identical clips...")
    res = run_shift_audit()
    out_p = _REPO_ROOT / "reports" / "week4" / "estimator_poly_n_feature_shift_audit.json"
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Feature shift audit saved to: {out_p}")

    for dom, items in res.items():
        print(f"\n--- {dom.upper()} ---")
        for it in items:
            print(f"  {it['clip_id'][:30]}: r_vel={it['corr_velocity']}, r_jerk={it['corr_log_jerk_over_vel']}, r_rev={it['corr_reversal_rate']}, r_max10s={it['corr_max_over_med_10s']}, mean_v shift={it['pct_shift_velocity']}%")


if __name__ == "__main__":
    main()

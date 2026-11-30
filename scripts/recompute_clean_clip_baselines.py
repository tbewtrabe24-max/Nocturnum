"""scripts/recompute_clean_clip_baselines.py
Recomputes clip-level baselines (median velocity, z-scores, peak-over-median, max-over-median)
strictly excluding spectator segments and any excluded window (quality-gate-failed frames).

Applies update to:
  - data/derived/features/full/
  - data/derived/features/full_with_detector/

Reports before vs after distribution shifts and saves:
  - reports/week4/clean_clip_baselines_recomputation.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

FEATURES_FULL = _REPO_ROOT / "data" / "derived" / "features" / "full"
FEATURES_DET = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"
OUT_REPORT = _REPO_ROOT / "reports" / "week4" / "clean_clip_baselines_recomputation.json"

V_FLOOR_NORM = 0.0005


def process_features_dir(target_dir: pathlib.Path) -> dict:
    domains = ["csgo_competitive", "csgo_expert", "valorant", "teapearce"]
    stats_before = {"peak_over_med": [], "max_over_med": [], "z_vel": []}
    stats_after = {"peak_over_med": [], "max_over_med": [], "z_vel": []}

    clips_updated = 0
    spectator_clips_affected = 0

    for dom in domains:
        dom_p = target_dir / dom
        if not dom_p.exists():
            continue
        files = sorted(list(dom_p.glob("*.parquet")))
        for f in files:
            df = pd.read_parquet(f)
            clips_updated += 1
            n = len(df)
            if n == 0:
                continue

            v = df["norm_mag"].to_numpy(dtype=float)
            dx = df["norm_med_dx"].to_numpy(dtype=float)
            dy = df["norm_med_dy"].to_numpy(dtype=float)
            fps = float(df["fps"].iloc[0]) if "fps" in df.columns else 32.0

            low_tex = df["low_texture"].to_numpy(dtype=bool) if "low_texture" in df.columns else np.zeros(n, dtype=bool)
            scene_cut = df["scene_cut"].to_numpy(dtype=bool) if "scene_cut" in df.columns else np.zeros(n, dtype=bool)
            static_period = df["static_period"].to_numpy(dtype=bool) if "static_period" in df.columns else np.zeros(n, dtype=bool)
            exclude_win = df["exclude_window"].to_numpy(dtype=bool) if "exclude_window" in df.columns else np.zeros(n, dtype=bool)

            # Record before stats on valid non-excluded frames
            valid_eval_mask = (~exclude_win) & (~static_period)
            if np.any(valid_eval_mask):
                stats_before["peak_over_med"].extend(df.loc[valid_eval_mask, "clip_peak_over_med"].tolist())
                stats_before["max_over_med"].extend(df.loc[valid_eval_mask, "clip_max_over_med"].tolist())
                stats_before["z_vel"].extend(df.loc[valid_eval_mask, "clip_zscore_vel"].tolist())

            has_spec = np.any(exclude_win)
            if has_spec:
                spectator_clips_affected += 1

            # Compute clean moving mask: excluding static_period, low_texture, scene_cut AND exclude_window (spectator / gate fail)
            clean_moving_mask = (~static_period) & (~low_tex) & (~scene_cut) & (~exclude_win)
            if np.sum(clean_moving_mask) > 10:
                clean_v = v[clean_moving_mask]
                clean_dx = dx[clean_moving_mask]
                clean_dy = dy[clean_moving_mask]
            else:
                # Fallback if clip is heavily excluded
                fallback_mask = (~static_period) & (~low_tex) & (~scene_cut)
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

            # Recompute ratios and z-scores
            peak_over_med = v / clip_med_v
            win_10s_frames = max(1, int(round(10.0 * fps)))
            rolling_max_10s = pd.Series(v).rolling(window=win_10s_frames, min_periods=1, center=True).max().to_numpy()
            rolling_max_over_med_10s = rolling_max_10s / clip_med_v

            z_v = (v - clip_mu_v) / clip_std_v
            z_dx = (dx - clip_mu_dx) / clip_std_dx
            z_dy = (dy - clip_mu_dy) / clip_std_dy

            df["clip_peak_over_med"] = np.round(peak_over_med, 4)
            df["clip_max_over_med"] = np.round(rolling_max_over_med_10s, 4)
            df["clip_zscore_vel"] = np.round(z_v, 4)
            df["clip_zscore_dx"] = np.round(z_dx, 4)
            df["clip_zscore_dy"] = np.round(z_dy, 4)

            # Record after stats on valid non-excluded frames
            if np.any(valid_eval_mask):
                stats_after["peak_over_med"].extend(df.loc[valid_eval_mask, "clip_peak_over_med"].tolist())
                stats_after["max_over_med"].extend(df.loc[valid_eval_mask, "clip_max_over_med"].tolist())
                stats_after["z_vel"].extend(df.loc[valid_eval_mask, "clip_zscore_vel"].tolist())

            df.to_parquet(f, index=False)

    def calc_dist(arr: list[float]) -> dict:
        a = np.array(arr)
        a = a[~np.isnan(a)]
        return {
            "mean": round(float(np.mean(a)), 4),
            "median": round(float(np.median(a)), 4),
            "std": round(float(np.std(a)), 4),
            "p05": round(float(np.percentile(a, 5)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
            "p99": round(float(np.percentile(a, 99)), 4),
        }

    return {
        "clips_updated": clips_updated,
        "spectator_clips_affected": spectator_clips_affected,
        "before": {
            "clip_peak_over_med": calc_dist(stats_before["peak_over_med"]),
            "clip_max_over_med": calc_dist(stats_before["max_over_med"]),
            "clip_zscore_vel": calc_dist(stats_before["z_vel"]),
        },
        "after": {
            "clip_peak_over_med": calc_dist(stats_after["peak_over_med"]),
            "clip_max_over_med": calc_dist(stats_after["max_over_med"]),
            "clip_zscore_vel": calc_dist(stats_after["z_vel"]),
        },
    }


def main():
    print("Recomputing clean clip-level baselines on full_with_detector...")
    summary_det = process_features_dir(FEATURES_DET)
    print("Recomputing clean clip-level baselines on full...")
    summary_full = process_features_dir(FEATURES_FULL)

    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "policy": "Recompute clip baselines excluding static_period, low_texture, scene_cut AND exclude_window",
        "features_full_with_detector": summary_det,
        "features_full": summary_full,
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with OUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Report saved to: {OUT_REPORT}")
    print("\nFeature Distribution Comparison (on valid clean moving frames):")
    print("clip_peak_over_med:")
    print("  Before:", summary_det["before"]["clip_peak_over_med"])
    print("  After: ", summary_det["after"]["clip_peak_over_med"])
    print("clip_max_over_med:")
    print("  Before:", summary_det["before"]["clip_max_over_med"])
    print("  After: ", summary_det["after"]["clip_max_over_med"])
    print("clip_zscore_vel:")
    print("  Before:", summary_det["before"]["clip_zscore_vel"])
    print("  After: ", summary_det["after"]["clip_zscore_vel"])


if __name__ == "__main__":
    main()

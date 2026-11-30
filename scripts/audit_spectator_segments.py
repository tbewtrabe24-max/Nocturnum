"""scripts/audit_spectator_segments.py
Detect segment-level spectator clusters:
  - At least 5 scene cuts within a 10s sliding window
  - Brightness/content step pattern (mean_diff > 25.0 from scene_cut detector)
  - Identifies affected clips and duration in seconds
  - Adds `spectator_segment` (bool) and `exclude_window` (bool) to Parquet files
"""

from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

FEATURES_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full"
OUT_REPORT = _REPO_ROOT / "reports" / "week4" / "spectator_segments_audit.json"

WINDOW_SECONDS = 10.0
MIN_CUTS_IN_WINDOW = 5
BUFFER_SECONDS = 0.5


def find_spectator_clusters(timestamps: np.ndarray, cut_mask: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    n = len(timestamps)
    spectator_mask = np.zeros(n, dtype=bool)
    cut_indices = np.where(cut_mask)[0]

    if len(cut_indices) < MIN_CUTS_IN_WINDOW:
        return spectator_mask, []

    cut_ts = timestamps[cut_indices]
    raw_clusters = []

    for i in range(len(cut_ts)):
        t_start = cut_ts[i]
        t_end = t_start + WINDOW_SECONDS
        in_win = np.where((cut_ts >= t_start) & (cut_ts <= t_end))[0]
        if len(in_win) >= MIN_CUTS_IN_WINDOW:
            raw_clusters.append((cut_ts[in_win[0]], cut_ts[in_win[-1]]))

    if not raw_clusters:
        return spectator_mask, []

    # Merge overlapping cluster intervals
    raw_clusters.sort()
    merged = []
    c_start, c_end = raw_clusters[0]
    for s, e in raw_clusters[1:]:
        if s <= c_end + 1.0:
            c_end = max(c_end, e)
        else:
            merged.append((c_start, c_end))
            c_start, c_end = s, e
    merged.append((c_start, c_end))

    # Apply buffer and create boolean mask
    buffered_intervals = []
    for s, e in merged:
        b_s = max(timestamps[0], s - BUFFER_SECONDS)
        b_e = min(timestamps[-1], e + BUFFER_SECONDS)
        buffered_intervals.append((round(b_s, 3), round(b_e, 3)))
        spectator_mask |= (timestamps >= b_s) & (timestamps <= b_e)

    return spectator_mask, buffered_intervals


def run_spectator_audit(apply_to_parquets: bool = True) -> dict:
    files = sorted(list(FEATURES_DIR.rglob("*.parquet")))
    print("=" * 85)
    print("Auditing Segment-Level Spectator Flags across All 539 Parquet Files")
    print(f"  Condition: >= {MIN_CUTS_IN_WINDOW} scene cuts within {WINDOW_SECONDS}s window (mean_diff > 25.0 step)")
    print("=" * 85)

    affected_clips = []
    total_spectator_seconds = 0.0
    total_spectator_frames = 0
    total_dataset_frames = 0

    for i, p in enumerate(files, 1):
        df = pd.read_parquet(p)
        total_dataset_frames += len(df)
        if "scene_cut" not in df.columns or "timestamp_s" not in df.columns:
            continue

        timestamps = df["timestamp_s"].to_numpy()
        cut_mask = df["scene_cut"].to_numpy(dtype=bool)

        spec_mask, intervals = find_spectator_clusters(timestamps, cut_mask)

        # Mark spectator_segment and exclude_window
        df["spectator_segment"] = spec_mask
        # exclude_window is True if frame is in spectator_segment OR fails quality gate
        df["exclude_window"] = spec_mask | (~df["quality_gate_passed"] if "quality_gate_passed" in df.columns else False)

        if apply_to_parquets:
            df.to_parquet(p, index=False)

        n_spec_frames = int(np.sum(spec_mask))
        if n_spec_frames > 0:
            clip_dur = float(timestamps[-1] - timestamps[0])
            fps = float(df["fps"].iloc[0]) if "fps" in df.columns else 32.0
            spec_dur = round(n_spec_frames / fps, 2)
            total_spectator_seconds += spec_dur
            total_spectator_frames += n_spec_frames

            affected_clips.append({
                "clip_id": str(df["clip_id"].iloc[0]),
                "domain": p.parent.name,
                "file_name": p.name,
                "total_frames": len(df),
                "total_seconds": round(clip_dur, 2),
                "scene_cuts_total": int(np.sum(cut_mask)),
                "spectator_frames": n_spec_frames,
                "spectator_seconds": spec_dur,
                "spectator_share_pct": round(n_spec_frames / len(df) * 100.0, 2),
                "cluster_intervals_s": intervals,
            })

    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "criteria": {
            "min_scene_cuts_in_window": MIN_CUTS_IN_WINDOW,
            "sliding_window_seconds": WINDOW_SECONDS,
            "buffer_seconds": BUFFER_SECONDS,
            "brightness_step_metric": "scene_cut (mean_diff > 25.0)",
        },
        "total_clips_audited": len(files),
        "clips_affected_count": len(affected_clips),
        "total_spectator_seconds": round(total_spectator_seconds, 2),
        "total_spectator_frames": total_spectator_frames,
        "total_dataset_frames": total_dataset_frames,
        "spectator_frame_share_pct": round(total_spectator_frames / max(total_dataset_frames, 1) * 100.0, 4),
        "affected_clips": affected_clips,
    }

    with OUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 85)
    print("SPECTATOR AUDIT COMPLETE")
    print(f"  Clips Affected:         {len(affected_clips)} / {len(files)}")
    print(f"  Total Spectator Time:   {report['total_spectator_seconds']} seconds ({round(report['total_spectator_seconds']/60, 2)} minutes)")
    print(f"  Total Spectator Frames: {total_spectator_frames:,} ({report['spectator_frame_share_pct']}% of dataset)")
    print(f"  Artifact:               {OUT_REPORT}")
    print("=" * 85)

    if affected_clips:
        print("\nAffected Clips:")
        for ac in affected_clips:
            print(f"  - [{ac['domain']}] {ac['clip_id']}: {ac['spectator_seconds']}s ({ac['spectator_share_pct']}%) in {len(ac['cluster_intervals_s'])} cluster(s)")

    return report


if __name__ == "__main__":
    run_spectator_audit(apply_to_parquets=True)

"""scripts/extend_spectator_segments.py
Week 4: Extend spectator_segment from first cluster onset to end of clip.

Rules:
  - Spectator cluster: >= 5 scene cuts in a 10s sliding window (mean_diff > 25.0).
  - Extension: from the earliest cluster onset (minus 0.5s buffer) to clip end.
  - Window exclusion rule: exclude_window = spectator_segment | (~quality_gate_passed).
  - Confirms exclude_window covers 100% of frames in the 9 gate-flagged clips.
  - Updates both data/derived/features/full/ and data/derived/features/full_with_detector/.
  - Saves reports/week4/extended_spectator_audit.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

DIR_FULL = _REPO_ROOT / "data" / "derived" / "features" / "full"
DIR_FULL_DET = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"
OUT_REPORT = _REPO_ROOT / "reports" / "week4" / "extended_spectator_audit.json"

WINDOW_SECONDS = 10.0
MIN_CUTS_IN_WINDOW = 5
BUFFER_SECONDS = 0.5


def compute_extended_spectator_mask(
    timestamps: np.ndarray,
    cut_mask: np.ndarray,
) -> tuple[np.ndarray, float | None]:
    n = len(timestamps)
    mask = np.zeros(n, dtype=bool)
    cut_indices = np.where(cut_mask)[0]

    if len(cut_indices) < MIN_CUTS_IN_WINDOW:
        return mask, None

    cut_ts = timestamps[cut_indices]
    first_onset = None

    for i in range(len(cut_ts)):
        t_start = cut_ts[i]
        t_end = t_start + WINDOW_SECONDS
        in_win = np.where((cut_ts >= t_start) & (cut_ts <= t_end))[0]
        if len(in_win) >= MIN_CUTS_IN_WINDOW:
            onset = max(timestamps[0], cut_ts[in_win[0]] - BUFFER_SECONDS)
            if first_onset is None or onset < first_onset:
                first_onset = onset

    if first_onset is not None:
        mask = timestamps >= first_onset
        return mask, float(first_onset)

    return mask, None


def run_extended_spectator_audit():
    print("=" * 85)
    print("Extending Spectator Segments (First Onset to Clip End) & Updating exclude_window")
    print("=" * 85)

    files_full = sorted(list(DIR_FULL.rglob("*.parquet")))
    files_det = sorted(list(DIR_FULL_DET.rglob("*.parquet")))

    print(f"Auditing {len(files_full)} files in full/ and {len(files_det)} files in full_with_detector/...")

    affected_clips = []
    total_spectator_seconds = 0.0
    total_spectator_frames = 0
    total_exclude_seconds = 0.0
    total_exclude_frames = 0
    total_dataset_frames = 0

    gate_flagged_confirmed = []

    # Process all clips and apply to both directories
    for i, p_full in enumerate(files_full, 1):
        df = pd.read_parquet(p_full)
        total_dataset_frames += len(df)
        clip_id = str(df["clip_id"].iloc[0])
        domain = p_full.parent.name
        fps = float(df["fps"].iloc[0]) if "fps" in df.columns else 32.0

        timestamps = df["timestamp_s"].to_numpy()
        cut_mask = df["scene_cut"].to_numpy(dtype=bool) if "scene_cut" in df.columns else np.zeros(len(df), dtype=bool)

        spec_mask, first_onset = compute_extended_spectator_mask(timestamps, cut_mask)
        gate_passed = bool(df["quality_gate_passed"].iloc[0]) if "quality_gate_passed" in df.columns else True

        # exclude_window is True if frame in spectator_segment OR clip failed quality gate
        if not gate_passed:
            exclude_mask = np.ones(len(df), dtype=bool)
        else:
            exclude_mask = spec_mask.copy()

        # Update in-memory df
        df["spectator_segment"] = spec_mask
        df["exclude_window"] = exclude_mask
        df.to_parquet(p_full, index=False)

        # Update detector directory as well
        p_det = DIR_FULL_DET / domain / p_full.name
        if p_det.is_file():
            df_det = pd.read_parquet(p_det)
            df_det["spectator_segment"] = spec_mask[:len(df_det)]
            df_det["exclude_window"] = exclude_mask[:len(df_det)]
            df_det.to_parquet(p_det, index=False)

        # Verification of quality gate exclusion
        if not gate_passed:
            gate_flagged_confirmed.append({
                "clip_id": clip_id,
                "domain": domain,
                "file_name": p_full.name,
                "frames": len(df),
                "exclude_window_all_true": bool(np.all(exclude_mask)),
            })

        n_spec_fr = int(np.sum(spec_mask))
        n_excl_fr = int(np.sum(exclude_mask))

        if n_spec_fr > 0:
            spec_dur = round(n_spec_fr / fps, 2)
            total_spectator_seconds += spec_dur
            total_spectator_frames += n_spec_fr

            affected_clips.append({
                "clip_id": clip_id,
                "domain": domain,
                "file_name": p_full.name,
                "total_frames": len(df),
                "total_seconds": round(float(timestamps[-1] - timestamps[0]), 2),
                "first_onset_s": round(first_onset, 2) if first_onset is not None else None,
                "spectator_frames": n_spec_fr,
                "spectator_seconds": spec_dur,
                "spectator_share_pct": round(n_spec_fr / len(df) * 100.0, 2),
                "quality_gate_passed": gate_passed,
            })

        if n_excl_fr > 0:
            total_exclude_seconds += round(n_excl_fr / fps, 2)
            total_exclude_frames += n_excl_fr

    all_gate_flagged_covered = (
        len(gate_flagged_confirmed) == 9
        and all(c["exclude_window_all_true"] for c in gate_flagged_confirmed)
    )

    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "policy": "extend_first_onset_to_clip_end",
        "criteria": {
            "min_cuts_in_10s_window": MIN_CUTS_IN_WINDOW,
            "brightness_step_metric": "scene_cut (mean_diff > 25.0)",
            "buffer_seconds": BUFFER_SECONDS,
            "exclusion_definition": "exclude_window = spectator_segment | (~quality_gate_passed)",
        },
        "total_clips_audited": len(files_full),
        "total_dataset_frames": total_dataset_frames,
        "spectator_segment_summary": {
            "clips_affected": len(affected_clips),
            "total_spectator_seconds": round(total_spectator_seconds, 2),
            "total_spectator_minutes": round(total_spectator_seconds / 60.0, 2),
            "total_spectator_frames": total_spectator_frames,
            "spectator_frame_share_pct": round(total_spectator_frames / max(total_dataset_frames, 1) * 100.0, 4),
        },
        "window_exclusion_summary": {
            "clips_with_any_exclusion": len(set([c["clip_id"] for c in affected_clips] + [c["clip_id"] for c in gate_flagged_confirmed])),
            "total_exclude_seconds": round(total_exclude_seconds, 2),
            "total_exclude_minutes": round(total_exclude_seconds / 60.0, 2),
            "total_exclude_frames": total_exclude_frames,
            "exclude_frame_share_pct": round(total_exclude_frames / max(total_dataset_frames, 1) * 100.0, 4),
        },
        "quality_gate_exclusion_verification": {
            "total_gate_flagged_clips": len(gate_flagged_confirmed),
            "all_9_clips_covered": all_gate_flagged_covered,
            "confirmed_clips": gate_flagged_confirmed,
        },
        "affected_clips": affected_clips,
    }

    with OUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 85)
    print("EXTENDED SPECTATOR & EXCLUSION AUDIT COMPLETE")
    print(f"  Clips with Spectator Onset: {len(affected_clips)} / {len(files_full)}")
    print(f"  Total Spectator Time:       {report['spectator_segment_summary']['total_spectator_seconds']}s ({report['spectator_segment_summary']['total_spectator_minutes']} min)")
    print(f"  Total Spectator Frames:     {total_spectator_frames:,} ({report['spectator_segment_summary']['spectator_frame_share_pct']}% of dataset)")
    print(f"  Total Exclude Frames:       {total_exclude_frames:,} ({report['window_exclusion_summary']['exclude_frame_share_pct']}% of dataset)")
    print(f"  9 Gate-Flagged Clips 100% Covered: {all_gate_flagged_covered}")
    print(f"  Artifact Saved:             {OUT_REPORT}")
    print("=" * 85)

    return report


if __name__ == "__main__":
    run_extended_spectator_audit()

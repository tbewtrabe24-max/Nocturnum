"""scripts/apply_quality_gate.py
Week 4: Apply Clip-Level Quality Gate.

Criteria:
  - Minimum moving seconds >= 3.0s
  - Maximum low_texture share <= 15.0%
  - Maximum static share <= 80.0%

Rule: Flag only, never delete.
Adds `quality_gate` (str) and `quality_gate_passed` (bool) to all 539 Parquet files.
Saves summary to reports/week4/quality_gate_summary.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

FEATURES_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full"
OUT_SUMMARY = _REPO_ROOT / "reports" / "week4" / "quality_gate_summary.json"

# Quality Gate Thresholds
MIN_MOVING_SECONDS = 3.0
MAX_LOW_TEXTURE_PCT = 15.0
MAX_STATIC_SHARE_PCT = 80.0


def evaluate_and_apply_quality_gate():
    print("=" * 85)
    print("Applying Clip-Level Quality Gate across All 539 Parquet Files")
    print(f"  Criteria: moving_seconds >= {MIN_MOVING_SECONDS}s, low_texture <= {MAX_LOW_TEXTURE_PCT}%, static_share <= {MAX_STATIC_SHARE_PCT}%")
    print("  Policy: Flag only, never delete")
    print("=" * 85)

    files = sorted(list(FEATURES_DIR.rglob("*.parquet")))
    print(f"Found {len(files)} Parquet files to audit and annotate.\n")

    summary_records = []
    total_passed = 0
    total_flagged = 0

    for i, p in enumerate(files, 1):
        df = pd.read_parquet(p)
        tot_frames = len(df)
        fps = float(df["fps"].iloc[0]) if "fps" in df.columns else (32.0 if "csgo" in str(p) else (60.0 if "val" in str(p) else 16.0))
        tot_sec = tot_frames / max(fps, 1.0)

        static_pct = float(df["static_period"].mean() * 100.0) if "static_period" in df.columns else 0.0
        lt_pct = float(df["low_texture"].mean() * 100.0) if "low_texture" in df.columns else 0.0
        sc_pct = float(df["scene_cut"].mean() * 100.0) if "scene_cut" in df.columns else 0.0
        moving_sec = tot_sec * (1.0 - static_pct / 100.0)

        reasons = []
        if moving_sec < MIN_MOVING_SECONDS:
            reasons.append(f"moving_sec={moving_sec:.2f}s < {MIN_MOVING_SECONDS}s")
        if lt_pct > MAX_LOW_TEXTURE_PCT:
            reasons.append(f"low_texture={lt_pct:.1f}% > {MAX_LOW_TEXTURE_PCT}%")
        if static_pct > MAX_STATIC_SHARE_PCT:
            reasons.append(f"static_share={static_pct:.1f}% > {MAX_STATIC_SHARE_PCT}%")

        passed = (len(reasons) == 0)
        gate_status = "PASS" if passed else "FAIL: " + "; ".join(reasons)

        # Annotate columns (flag only, never delete)
        df["quality_gate"] = gate_status
        df["quality_gate_passed"] = passed

        # Re-save parquet in-place
        df.to_parquet(p, index=False)

        if passed:
            total_passed += 1
        else:
            total_flagged += 1

        clip_id = str(df["clip_id"].iloc[0]) if "clip_id" in df.columns else p.stem
        domain = p.parent.name
        summary_records.append({
            "clip_id": clip_id,
            "domain": domain,
            "file_name": p.name,
            "total_frames": tot_frames,
            "fps": fps,
            "total_seconds": round(tot_sec, 2),
            "moving_seconds": round(moving_sec, 2),
            "low_texture_pct": round(lt_pct, 2),
            "scene_cut_pct": round(sc_pct, 2),
            "static_period_pct": round(static_pct, 2),
            "quality_gate_passed": passed,
            "quality_gate": gate_status,
            "reasons": reasons,
        })

        if i % 100 == 0 or i == len(files):
            print(f"  Annotated {i}/{len(files)} files... (Passed: {total_passed}, Flagged: {total_flagged})")

    flagged_clips = [r for r in summary_records if not r["quality_gate_passed"]]

    summary_by_domain = {}
    for dom in ["valorant", "teapearce", "csgo_expert", "csgo_competitive"]:
        d_recs = [r for r in summary_records if r["domain"] == dom]
        p_recs = [r for r in d_recs if r["quality_gate_passed"]]
        f_recs = [r for r in d_recs if not r["quality_gate_passed"]]
        summary_by_domain[dom] = {
            "total_clips": len(d_recs),
            "passed": len(p_recs),
            "flagged": len(f_recs),
            "pass_rate_pct": round(len(p_recs) / max(len(d_recs), 1) * 100.0, 2),
        }

    output_data = {
        "policy": "flag_only_never_delete",
        "thresholds": {
            "min_moving_seconds": MIN_MOVING_SECONDS,
            "max_low_texture_pct": MAX_LOW_TEXTURE_PCT,
            "max_static_share_pct": MAX_STATIC_SHARE_PCT,
        },
        "total_clips": len(summary_records),
        "total_passed": total_passed,
        "total_flagged": total_flagged,
        "overall_pass_rate_pct": round(total_passed / len(summary_records) * 100.0, 2),
        "summary_by_domain": summary_by_domain,
        "flagged_clips_count": len(flagged_clips),
        "flagged_clips": flagged_clips,
    }

    with OUT_SUMMARY.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print("\n" + "=" * 85)
    print("QUALITY GATE COMPLETE")
    print(f"  Total Files Annotated: {len(summary_records)} (0 rows/files deleted)")
    print(f"  Passed Quality Gate:   {total_passed} ({output_data['overall_pass_rate_pct']}%)")
    print(f"  Flagged Quality Gate:  {total_flagged} ({round(total_flagged/len(summary_records)*100, 2)}%)")
    print(f"  Summary Artifact:      {OUT_SUMMARY}")
    print("=" * 85)
    if flagged_clips:
        print("\nFlagged Clips Details:")
        for fc in flagged_clips:
            print(f"  - [{fc['domain']}] {fc['clip_id']}: {fc['quality_gate']}")

    return output_data


if __name__ == "__main__":
    evaluate_and_apply_quality_gate()

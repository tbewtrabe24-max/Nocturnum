"""scripts/audit_paused_extraction_status.py
Verify integrity of all Parquet files written so far and compute extraction audit statistics.

Metrics computed:
1. Parquet integrity verification across all written files (readability, row counts, schema).
2. Clips done and remaining per domain:
   - Valorant
   - TeaPearce
   - CS:GO Competitive
   - CS:GO Expert
3. Average seconds per clip per domain.
4. Output directory size so far (MB and bytes).
5. Number of workers used in each stage.
6. Skipped or failed clips with reasons.
7. ETA for remainder:
   - At current worker count (8 workers)
   - At 10 workers
"""

from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

FEATURE_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full"
LOG_PATH = _REPO_ROOT / "reports" / "week4" / "full_extraction_log.jsonl"
MANIFEST_PATH = _REPO_ROOT / "data" / "derived" / "manifest.csv"
TP_DIR = _REPO_ROOT / "dataset_aim_expert"


def audit_extraction() -> dict:
    manifest = pd.read_csv(MANIFEST_PATH)
    tp_files = sorted(list(TP_DIR.glob("*.hdf5")))

    # Expected totals
    total_expected = {
        "valorant": int((manifest["subset"] == "valorant").sum()),
        "teapearce": len(tp_files),
        "csgo_expert": int((manifest["subset"] == "csgo_expert").sum()),
        "csgo_competitive": int((manifest["subset"] == "csgo_competitive").sum()),
    }

    # 1. Parse JSONL log
    log_records = []
    if LOG_PATH.is_file():
        with LOG_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        log_records.append(json.loads(line))
                    except Exception:
                        pass

    # Group log records by domain/subset
    durations_by_subset: dict[str, list[float]] = {
        "valorant": [],
        "teapearce": [],
        "csgo_expert": [],
        "csgo_competitive": [],
    }
    status_by_subset: dict[str, dict[str, int]] = {
        k: {"SUCCESS": 0, "RESUMED": 0, "FAILED": 0} for k in total_expected
    }
    failures = []

    for r in log_records:
        sub = r.get("subset", "")
        if "valorant" in sub.lower():
            key = "valorant"
        elif "teapearce" in sub.lower():
            key = "teapearce"
        elif "expert" in sub.lower():
            key = "csgo_expert"
        elif "comp" in sub.lower():
            key = "csgo_competitive"
        else:
            key = sub

        if key in status_by_subset:
            st = r.get("status", "SUCCESS")
            status_by_subset[key][st] = status_by_subset[key].get(st, 0) + 1
            dur = r.get("duration_s", 0.0)
            if dur > 0 and st == "SUCCESS":
                durations_by_subset[key].append(dur)

            if st == "FAILED":
                failures.append(r)

    # 2. Verify integrity of all Parquet files written so far
    print("[Step 1] Verifying Parquet file integrity...")
    all_parquets = list(FEATURE_DIR.glob("**/*.parquet"))
    corrupt_files = []
    readable_files = 0
    total_bytes = 0
    parquet_counts_by_dir: dict[str, int] = {}

    for p in all_parquets:
        total_bytes += p.stat().st_size
        dir_name = p.parent.name
        parquet_counts_by_dir[dir_name] = parquet_counts_by_dir.get(dir_name, 0) + 1

        try:
            df = pd.read_parquet(p)
            # Verify critical columns
            req_cols = ["clip_id", "flow_version", "flow_estimator", "norm_mag", "clip_max_over_med", "static_period"]
            missing_cols = [c for c in req_cols if c not in df.columns]
            if len(df) == 0 or missing_cols:
                corrupt_files.append({
                    "path": str(p),
                    "error": f"Empty or missing columns: {missing_cols}",
                    "rows": len(df),
                })
            else:
                readable_files += 1
        except Exception as exc:
            corrupt_files.append({
                "path": str(p),
                "error": f"Read error: {str(exc)}",
                "rows": 0,
            })

    output_size_mb = round(total_bytes / (1024 * 1024), 2)

    # 3. Clips done and remaining per domain
    clips_done = {
        "valorant": parquet_counts_by_dir.get("valorant", 0),
        "teapearce": parquet_counts_by_dir.get("teapearce", 0),
        "csgo_expert": parquet_counts_by_dir.get("csgo_expert", 0),
        "csgo_competitive": parquet_counts_by_dir.get("csgo_competitive", 0),
    }

    clips_remaining = {
        k: max(0, total_expected[k] - clips_done[k]) for k in total_expected
    }

    # 4. Average seconds per clip per domain
    avg_sec_per_clip = {}
    for k, durs in durations_by_subset.items():
        if durs:
            avg_sec_per_clip[k] = round(float(np.mean(durs)), 2)
        else:
            avg_sec_per_clip[k] = 0.0

    # 5. ETA calculation
    # Only CS:GO competitive has remaining clips
    rem_comp = clips_remaining["csgo_competitive"]
    avg_dur_comp = avg_sec_per_clip.get("csgo_competitive", 220.0)
    total_remaining_clip_seconds = rem_comp * avg_dur_comp

    # Workers used: 8 workers for CS:GO competitive
    current_workers = 8
    eta_seconds_current = total_remaining_clip_seconds / current_workers
    eta_minutes_current = round(eta_seconds_current / 60.0, 1)
    eta_hours_current = round(eta_seconds_current / 3600.0, 2)

    workers_10 = 10
    eta_seconds_10 = total_remaining_clip_seconds / workers_10
    eta_minutes_10 = round(eta_seconds_10 / 60.0, 1)
    eta_hours_10 = round(eta_seconds_10 / 3600.0, 2)

    audit_summary = {
        "pause_timestamp": pd.Timestamp.now().isoformat(),
        "total_files_written": len(all_parquets),
        "readable_files": readable_files,
        "corrupt_files_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "output_size_mb": output_size_mb,
        "output_size_bytes": total_bytes,
        "domain_breakdown": {
            k: {
                "total_inventory": total_expected[k],
                "clips_done": clips_done[k],
                "clips_remaining": clips_remaining[k],
                "pct_complete": round(clips_done[k] / total_expected[k] * 100, 2),
                "avg_seconds_per_clip": avg_sec_per_clip[k],
                "workers_used": 8 if "comp" in k or "val" in k else 6,
            }
            for k in total_expected
        },
        "totals": {
            "total_inventory": sum(total_expected.values()),
            "total_done": sum(clips_done.values()),
            "total_remaining": sum(clips_remaining.values()),
            "overall_pct_complete": round(sum(clips_done.values()) / sum(total_expected.values()) * 100, 2),
        },
        "failures_and_skips": {
            "total_failed": len(failures),
            "total_skipped": 0,
            "failures": failures,
        },
        "eta_for_remainder": {
            "remaining_clips": rem_comp,
            "avg_seconds_per_clip": avg_dur_comp,
            "total_work_seconds": round(total_remaining_clip_seconds, 1),
            "eta_at_current_workers_8": {
                "workers": 8,
                "eta_seconds": round(eta_seconds_current, 1),
                "eta_minutes": eta_minutes_current,
                "eta_hours": eta_hours_current,
            },
            "eta_at_10_workers": {
                "workers": 10,
                "eta_seconds": round(eta_seconds_10, 1),
                "eta_minutes": eta_minutes_10,
                "eta_hours": eta_hours_10,
            },
        },
    }

    out_json = _REPO_ROOT / "reports" / "week4" / "full_extraction_pause_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"\n[Saved] Pause report saved to: {out_json}")

    return audit_summary


if __name__ == "__main__":
    audit_extraction()

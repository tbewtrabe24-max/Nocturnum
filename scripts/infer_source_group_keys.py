"""scripts/infer_source_group_keys.py
Infer source-group keys for train/val/test splits:
  - CS:GO: Match ID and Match+Round ID from filenames
  - Valorant: Recording sessions from filenames and epoch timestamps
  - TeaPearce: Independent HDF5 files
Identifies ambiguous clips or edge cases.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import re
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

MANIFEST_PATH = _REPO_ROOT / "data" / "derived" / "manifest.csv"
OUT_REPORT = _REPO_ROOT / "reports" / "week4" / "source_group_inference_report.json"


def infer_csgo_groups(manifest: pd.DataFrame) -> dict:
    csgo_rows = manifest[manifest["subset"].isin(["csgo_competitive", "csgo_expert"])]
    records = []
    ambiguous = []

    # Regex for standard competitive clip name:
    # {match_prefix}_{map}_round{round_num}_{side}_tick_{tick_start}_{tick_end}_player_{steam_id}
    # Example: g151-c-20220402212855368210429_de_dust2_round21_ct_tick_233350_238390_player_76561198398574836
    pattern = re.compile(r"^(?P<match>g\d+-[a-z]-\d+_[a-z0-9_]+)_(?P<round>round\d+)_(?P<side>[a-z]+)_tick_(?P<t1>\d+)_(?P<t2>\d+)_player_(?P<player>\d+)")

    for _, r in csgo_rows.iterrows():
        stem = pathlib.Path(r["video_path"]).stem
        m = pattern.match(stem)
        if m:
            match_id = m.group("match")
            round_id = f"{match_id}_{m.group('round')}"
            records.append({
                "clip_id": stem,
                "subset": r["subset"],
                "match_id": match_id,
                "round_id": round_id,
                "player_id": m.group("player"),
                "is_ambiguous": False,
            })
        else:
            # Check if it's expert or unlabeled or alternative naming
            # For expert: e.g. cs_labels_expert_1654766145 or similar
            # For unlabeled: check pattern
            match_guess = stem.split("_tick_")[0] if "_tick_" in stem else stem
            round_guess = stem.split("_ct_")[0].split("_t_")[0] if ("_ct_" in stem or "_t_" in stem) else stem
            ambiguous.append({
                "clip_id": stem,
                "subset": r["subset"],
                "stem": stem,
                "reason": "Does not strictly match canonical g151 match-round-player regex",
                "match_id_inferred": match_guess,
                "round_id_inferred": round_guess,
            })
            records.append({
                "clip_id": stem,
                "subset": r["subset"],
                "match_id": match_guess,
                "round_id": round_guess,
                "player_id": "unknown",
                "is_ambiguous": True,
            })

    df = pd.DataFrame(records)
    match_counts = df["match_id"].value_counts().to_dict()
    round_counts = df["round_id"].value_counts().to_dict()

    return {
        "total_clips": len(df),
        "unique_match_ids": len(match_counts),
        "unique_round_ids": len(round_counts),
        "match_counts": match_counts,
        "round_counts_summary": {
            "min_clips_per_round": int(df["round_id"].value_counts().min()),
            "max_clips_per_round": int(df["round_id"].value_counts().max()),
            "median_clips_per_round": float(df["round_id"].value_counts().median()),
        },
        "ambiguous_count": len(ambiguous),
        "ambiguous_clips": ambiguous,
    }


def infer_valorant_groups(manifest: pd.DataFrame) -> dict:
    val_rows = manifest[manifest["subset"] == "valorant"]
    records = []
    ambiguous = []

    # Pattern: clip_{idx}_{timestamp_ms}
    val_pattern = re.compile(r"^clip_(?P<idx>\d+)_(?P<ts>\d+)$")

    for _, r in val_rows.iterrows():
        stem = pathlib.Path(r["video_path"]).stem
        m = val_pattern.match(stem)
        if m:
            ts_ms = int(m.group("ts"))
            ts_sec = ts_ms / 1000.0
            dt = datetime.datetime.fromtimestamp(ts_sec, datetime.timezone.utc)
            records.append({
                "clip_id": stem,
                "clip_num": int(m.group("idx")),
                "timestamp_ms": ts_ms,
                "timestamp_sec": ts_sec,
                "datetime_utc": dt.isoformat(),
                "is_ambiguous": False,
            })
        else:
            ambiguous.append({
                "clip_id": stem,
                "reason": "Does not match clip_{idx}_{timestamp_ms} format",
            })
            records.append({
                "clip_id": stem,
                "clip_num": -1,
                "timestamp_ms": 0,
                "timestamp_sec": 0.0,
                "datetime_utc": "",
                "is_ambiguous": True,
            })

    df = pd.DataFrame([r for r in records if not r["is_ambiguous"]])
    df = df.sort_values("timestamp_sec").reset_index(drop=True)

    # Session clustering: compute time delta between consecutive sorted clips.
    # If gap > 45 minutes (2700s), new recording session.
    session_gap_threshold_s = 2700.0  # 45 minutes
    session_ids = []
    current_sess_id = 1
    prev_ts = None

    for _, row in df.iterrows():
        ts = row["timestamp_sec"]
        if prev_ts is not None and (ts - prev_ts) > session_gap_threshold_s:
            current_sess_id += 1
        session_ids.append(f"val_session_{current_sess_id:02d}")
        prev_ts = ts

    df["session_id"] = session_ids

    # Compute session summaries
    session_summary = {}
    for sess_id, grp in df.groupby("session_id"):
        start_dt = grp["datetime_utc"].iloc[0]
        end_dt = grp["datetime_utc"].iloc[-1]
        span_min = round((grp["timestamp_sec"].iloc[-1] - grp["timestamp_sec"].iloc[0]) / 60.0, 1)
        session_summary[sess_id] = {
            "clip_count": len(grp),
            "start_time_utc": start_dt,
            "end_time_utc": end_dt,
            "session_span_minutes": span_min,
            "clip_numbers": sorted(grp["clip_num"].tolist()),
        }

    return {
        "total_clips": len(val_rows),
        "parsed_clips": len(df),
        "ambiguous_count": len(ambiguous),
        "ambiguous_clips": ambiguous,
        "session_gap_threshold_minutes": session_gap_threshold_s / 60.0,
        "unique_sessions_count": len(session_summary),
        "session_summary": session_summary,
    }


def infer_teapearce_groups() -> dict:
    tp_dir = _REPO_ROOT / "dataset_aim_expert"
    tp_files = sorted(list(tp_dir.glob("*.hdf5")))
    groups = {f.stem: 1 for f in tp_files}
    return {
        "total_files": len(tp_files),
        "unique_groups": len(groups),
        "group_key_type": "file_stem",
        "ambiguous_count": 0,
        "ambiguous_clips": [],
    }


def main():
    manifest = pd.read_csv(MANIFEST_PATH)
    print("=" * 85)
    print("Inferring Source-Group Keys for Splits")
    print("=" * 85)

    csgo_groups = infer_csgo_groups(manifest)
    print(f"\nCS:GO Grouping (368 clips):")
    print(f"  Unique Match IDs: {csgo_groups['unique_match_ids']}")
    print(f"  Unique Round IDs: {csgo_groups['unique_round_ids']}")
    print(f"  Ambiguous Clips:  {csgo_groups['ambiguous_count']}")

    val_groups = infer_valorant_groups(manifest)
    print(f"\nValorant Grouping (126 clips):")
    print(f"  Unique Sessions:  {val_groups['unique_sessions_count']} (using 45-min gap threshold)")
    print(f"  Ambiguous Clips:  {val_groups['ambiguous_count']}")

    tp_groups = infer_teapearce_groups()
    print(f"\nTeaPearce Grouping (45 files):")
    print(f"  Unique Groups:    {tp_groups['unique_groups']} (1 file = 1 independent group)")
    print(f"  Ambiguous Clips:  {tp_groups['ambiguous_count']}")

    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "csgo": csgo_groups,
        "valorant": val_groups,
        "teapearce": tp_groups,
    }

    with OUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSource group inference complete. Saved to: {OUT_REPORT}")


if __name__ == "__main__":
    main()

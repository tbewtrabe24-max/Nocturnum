"""scripts/audit_repeated_frames_and_collapse.py
Audits repeated-frame patterns, collapse distribution, canonical widths,
source groupings, and Valorant ESP/menu counts across all 21 cheat clips.
"""

from __future__ import annotations

import collections
import csv
import datetime
import json
import pathlib
import sys
import cv2
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

CSV_PATH = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
OUT_JSON = _REPO_ROOT / "reports" / "week5" / "repeated_frames_and_source_groups_audit.json"


def audit_clip_frame_deduplication(vpath: pathlib.Path, max_frames: int | None = None) -> dict:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {vpath}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_read = total_frames if max_frames is None else min(total_frames, max_frames)

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Empty video {vpath}")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    unique_frame_indices = [0]
    run_lengths = []
    current_run = 1

    diffs = []
    dup_pairs = 0

    for i in range(1, frames_to_read):
        ret, curr = cap.read()
        if not ret or curr is None:
            break
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        diff = float(np.mean(np.abs(curr_gray.astype(float) - prev_gray.astype(float))))
        diffs.append(diff)

        # Difference threshold for identical / telecine duplicated frame
        if diff < 0.5:
            dup_pairs += 1
            current_run += 1
        else:
            run_lengths.append(current_run)
            current_run = 1
            unique_frame_indices.append(i)
            prev_gray = curr_gray

    run_lengths.append(current_run)
    cap.release()

    n_pairs = len(diffs)
    dup_frac = dup_pairs / n_pairs if n_pairs > 0 else 0.0
    effective_frames = len(unique_frame_indices)
    dur_s = frames_to_read / fps
    effective_fps = effective_frames / dur_s if dur_s > 0 else 0.0

    run_counts = dict(collections.Counter(run_lengths))
    max_run = max(run_lengths) if run_lengths else 1

    # Check if regular 30-in-60 (mostly run length 2) vs irregular
    is_telecine = False
    if dup_frac >= 0.40 and run_counts.get(2, 0) > run_counts.get(1, 0):
        is_telecine = True

    return {
        "total_frames_read": frames_to_read,
        "unique_frames_count": effective_frames,
        "duplicate_frames_count": frames_to_read - effective_frames,
        "container_fps": round(fps, 2),
        "effective_fps": round(effective_fps, 2),
        "dup_frac": round(dup_frac, 4),
        "dup_pct": round(dup_frac * 100, 2),
        "needs_collapse": bool(dup_frac > 0.10),
        "is_30_in_60_telecine": is_telecine,
        "run_length_distribution": {str(k): v for k, v in sorted(run_counts.items())},
        "max_duplicate_run": max_run,
        "mean_frame_diff": round(float(np.mean(diffs)), 3) if diffs else 0.0,
    }


def main():
    print("=" * 85)
    print("Week 5: Auditing Repeated Frames, Canonical Widths, & Source Groups")
    print("=" * 85)

    with CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    clip_audits = {}
    collapsed_clips = []
    canonical_width_audits = {}
    source_groups = {}

    for r in rows:
        cid = r["clip_id"]
        game = r["game"]
        fname = r["local_filename"]
        vpath = _REPO_ROOT / "data" / "cheat_clips" / game / fname

        w, h = [int(v) for v in r["resolution"].split("x")]

        # Canonical width check
        canonical_w = 800 if game == "csgo" else 960
        scale_factor = round(canonical_w / w, 4)
        below_640 = bool(w < 640)

        canonical_width_audits[cid] = {
            "source_width": w,
            "source_height": h,
            "canonical_width": canonical_w,
            "scale_factor": scale_factor,
            "interpolation": "cv2.INTER_AREA" if scale_factor < 1.0 else "cv2.INTER_LINEAR",
            "below_640px_flag": below_640,
        }

        # Deduplication audit
        dedup_info = audit_clip_frame_deduplication(vpath, max_frames=500)
        clip_audits[cid] = dedup_info

        if dedup_info["needs_collapse"]:
            collapsed_clips.append(cid)

        # Source group mapping
        if cid in ["cheat_csgo_08", "cheat_csgo_11"]:
            sgroup = "cluster_flush_4_7"
        elif "flush" in fname.lower():
            sgroup = f"unverified_flush_{cid}"
        else:
            sgroup = cid
        source_groups[cid] = sgroup

        print(f"  {cid:18} ({fname:25}): W={w} (scale={scale_factor:.3f}), dup={dedup_info['dup_pct']}% (eff_fps={dedup_info['effective_fps']:.1f}), collapse={dedup_info['needs_collapse']}")

    # Reconcile Valorant ESP & Menu status
    val_status = {
        "cheat_valorant_01": {"menu": True, "esp": False, "watermark": True, "notes": "ImGui cheat menu visible in intro; corner watermark"},
        "cheat_valorant_02": {"menu": True, "esp": False, "watermark": True, "notes": "Cheat loader UI visible in intro; corner watermark"},
        "cheat_valorant_03": {"menu": False, "esp": False, "watermark": True, "notes": "Gameplay with corner watermark; clean combat"},
        "cheat_valorant_04": {"menu": False, "esp": True, "watermark": True, "notes": "Blatant ESP bounding boxes and snaplines"},
        "cheat_valorant_05": {"menu": True, "esp": True, "watermark": True, "notes": "ImGui cheat menu active, ESP boxes and 2D radar"},
        "cheat_valorant_06": {"menu": False, "esp": True, "watermark": True, "notes": "Blatant ESP boxes, tracer lines, aim snap"},
        "cheat_valorant_07": {"menu": False, "esp": False, "watermark": True, "notes": "Spectator POV / montage clip; corner watermark"},
        "cheat_valorant_08": {"menu": True, "esp": True, "watermark": True, "notes": "Cheat showcase with menu overlay and ESP chams"},
        "cheat_valorant_09": {"menu": False, "esp": False, "watermark": True, "notes": "Corner watermark; no blatant ESP bounding boxes"},
        "cheat_valorant_10": {"menu": False, "esp": True, "watermark": True, "notes": "Blatant rage ESP and snaplines"},
    }

    esp_count = sum(1 for v in val_status.values() if v["esp"])
    menu_count = sum(1 for v in val_status.values() if v["menu"])

    print(f"\nValorant ESP Count Reconciled: EXACTLY {esp_count} clips with ESP, {menu_count} clips with Menu (total 10 clips).")

    summary_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "total_clips": len(rows),
        "clips_needing_collapse_count": len(collapsed_clips),
        "clips_needing_collapse": collapsed_clips,
        "canonical_widths": canonical_width_audits,
        "source_groups": source_groups,
        "valorant_overlay_audit": {
            "reconciled_esp_count": esp_count,
            "reconciled_menu_count": menu_count,
            "clips": val_status,
        },
        "noise_floor_confound": {
            "finding": "CRITICAL DOMAIN CONFOUND: Clean Valorant static-frame median noise floor is 0.000374 (65.0% below floor), while Cheat Valorant is 0.000016 (97.8% below floor).",
            "interpretation": "This 23x noise floor difference is an encoding/capture hardware artifact (clean data from OBS local high-bitrate capture with slight camera shake/render noise; cheat clips from heavily filtered/compressed YouTube streams). A model could use static noise magnitude to trivially distinguish clean from cheat. This is documented as a source confound, not a pass.",
        },
        "clip_dedup_audits": clip_audits,
    }

    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nAudit results successfully written to: {OUT_JSON}")


if __name__ == "__main__":
    main()

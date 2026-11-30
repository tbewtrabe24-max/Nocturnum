"""scripts/generate_cheat_provenance_and_sheets.py
Week 5 Part 1: Cheat clip probing, provenance CSV generation, and contact sheets.

Performs:
  1. Exact video property probing (OpenCV: resolution, fps, frame counts, duration).
  2. Creates data/cheat_clips/cheat_clip_provenance.csv filling only derivable fields.
  3. Generates 6-frame contact sheets under reports/week5/contact_sheets/<clip_id>_contact.jpg.
  4. Audits duplicate hashes and decoding integrity.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import pathlib
import sys
import cv2
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

CHEAT_DIR = _REPO_ROOT / "data" / "cheat_clips"
OUT_CSV = CHEAT_DIR / "cheat_clip_provenance.csv"
CONTACT_SHEETS_DIR = _REPO_ROOT / "reports" / "week5" / "contact_sheets"
AUDIT_JSON = _REPO_ROOT / "reports" / "week5" / "cheat_clips_probe_audit.json"

PROVENANCE_COLUMNS = [
    "clip_id",
    "game",
    "label",
    "source_platform",
    "source_url",
    "creator_channel",
    "upload_date",
    "claimed_cheat_type",
    "cheat_strength",
    "label_evidence",
    "menu_or_overlay_visible",
    "esp_visible",
    "resolution",
    "fps",
    "duration_s",
    "segment_start_s",
    "segment_end_s",
    "map_or_mode",
    "local_filename",
    "permission_or_terms_note",
    "date_collected",
    "notes",
]


def probe_clip(path: pathlib.Path, game: str, clip_id: str) -> dict:
    with open(path, "rb") as fp:
        raw_bytes = fp.read()
        md5_hash = hashlib.md5(raw_bytes).hexdigest()
        sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

    file_size_bytes = path.stat().st_size
    file_mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "clip_id": clip_id,
            "game": game,
            "local_filename": path.name,
            "status": "FAIL_DECODE",
            "error": "Could not open video file with OpenCV",
            "md5": md5_hash,
            "file_size_bytes": file_size_bytes,
        }

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if reported_fps <= 0:
        fps_val = 30.0
    else:
        fps_val = round(reported_fps, 2)

    duration_s = round(reported_frames / fps_val, 2) if fps_val > 0 else 0.0
    aspect_ratio_str = f"{round(width / height, 3)}" if height > 0 else "unknown"

    # Extract 6 contact sheet frames evenly spaced from 5% to 95%
    sample_fractions = [0.05, 0.23, 0.41, 0.59, 0.77, 0.95]
    sample_indices = [int(f * max(1, reported_frames - 1)) for f in sample_fractions]
    
    contact_frames = []
    decode_errors = 0

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            contact_frames.append((idx, frame))
        else:
            decode_errors += 1

    cap.release()

    return {
        "clip_id": clip_id,
        "game": game,
        "local_filename": path.name,
        "status": "OK" if decode_errors == 0 else "PARTIAL_DECODE",
        "decode_errors": decode_errors,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "aspect_ratio": aspect_ratio_str,
        "fps": fps_val,
        "reported_frames": reported_frames,
        "duration_s": duration_s,
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
        "file_size_bytes": file_size_bytes,
        "md5": md5_hash,
        "sha256": sha256_hash,
        "date_collected": "2026-11-30",
        "contact_frames": contact_frames,
    }


def render_contact_sheet(probe_info: dict, out_path: pathlib.Path):
    frames = probe_info.get("contact_frames", [])
    if not frames:
        return

    # Resize each frame thumbnail for the contact sheet grid (e.g. 480x270 for 16:9)
    thumb_w, thumb_h = 480, 270
    annotated_thumbs = []

    fps = probe_info["fps"]
    for idx, frame in frames:
        thumb = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        t_sec = round(idx / fps, 1) if fps > 0 else 0.0
        label_text = f"t={t_sec}s | Frame {idx}"

        # Draw black outline + white text for high visibility
        cv2.putText(thumb, label_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(thumb, label_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        annotated_thumbs.append(thumb)

    # Pad if fewer than 6 frames
    while len(annotated_thumbs) < 6:
        blank = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
        annotated_thumbs.append(blank)

    # Arrange in 2 rows x 3 columns
    row1 = np.hstack(annotated_thumbs[0:3])
    row2 = np.hstack(annotated_thumbs[3:6])
    grid = np.vstack([row1, row2])

    # Add header banner with metadata
    banner_h = 70
    grid_w = grid.shape[1]
    banner = np.zeros((banner_h, grid_w, 3), dtype=np.uint8)
    banner[:] = (30, 30, 30)

    title_text = f"Nocturnum Week 5 | Clip ID: {probe_info['clip_id']} | Game: {probe_info['game'].upper()} | File: {probe_info['local_filename']}"
    meta_text = f"Resolution: {probe_info['resolution']} ({probe_info['aspect_ratio']}) | FPS: {probe_info['fps']} | Duration: {probe_info['duration_s']}s ({probe_info['reported_frames']} frames) | Size: {probe_info['file_size_mb']} MB"

    cv2.putText(banner, title_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(banner, meta_text, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    final_sheet = np.vstack([banner, grid])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), final_sheet)


def main():
    CONTACT_SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)

    games = [
        ("csgo", CHEAT_DIR / "csgo"),
        ("valorant", CHEAT_DIR / "valorant"),
    ]

    probed_clips = []
    clip_counter = {"csgo": 1, "valorant": 1}

    print("=" * 80)
    print("PROBING CHEAT CLIPS AND GENERATING PROVENANCE CSV & CONTACT SHEETS")
    print("=" * 80)

    for game, folder in games:
        if not folder.exists():
            print(f"Directory not found: {folder}")
            continue

        video_files = sorted(list(folder.glob("*.mp4")) + list(folder.glob("*.mkv")) + list(folder.glob("*.avi")))
        print(f"\nProcessing {game.upper()}: {len(video_files)} clips found...")

        for f in video_files:
            cid = f"cheat_{game}_{clip_counter[game]:02d}"
            clip_counter[game] += 1
            info = probe_clip(f, game, cid)

            # Contact sheet
            sheet_name = f"{cid}_{f.stem[:30]}_contact.jpg"
            sheet_path = CONTACT_SHEETS_DIR / sheet_name
            render_contact_sheet(info, sheet_path)
            info["contact_sheet_path"] = str(sheet_path)

            # Strip frame matrices for JSON serialization
            info_json = dict(info)
            info_json.pop("contact_frames", None)
            probed_clips.append(info_json)

            print(f"  [{info['status']}] {cid}: {f.name[:35]:35} | {info.get('resolution', 'N/A')} @ {info.get('fps', 0)}fps | {info.get('duration_s', 0)}s -> {sheet_name}")

    # Build CSV rows
    csv_rows = []
    for c in probed_clips:
        row = {col: "" for col in PROVENANCE_COLUMNS}
        row["clip_id"] = c["clip_id"]
        row["game"] = c["game"]
        row["label"] = "cheat"
        row["resolution"] = c.get("resolution", "")
        row["fps"] = str(c.get("fps", ""))
        row["duration_s"] = str(c.get("duration_s", ""))
        row["segment_start_s"] = "0.0"
        row["segment_end_s"] = str(c.get("duration_s", ""))
        row["local_filename"] = c["local_filename"]
        row["date_collected"] = c.get("date_collected", "2026-11-30")
        csv_rows.append(row)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=PROVENANCE_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nSaved Provenance CSV to: {OUT_CSV}")

    # Audit duplicates
    md5_counts = {}
    for c in probed_clips:
        md5_counts.setdefault(c["md5"], []).append(c["clip_id"])
    duplicates = {k: v for k, v in md5_counts.items() if len(v) > 1}

    audit_summary = {
        "timestamp": datetime.datetime.now().isoformat(),
        "total_clips": len(probed_clips),
        "by_game": {
            "csgo": len([c for c in probed_clips if c["game"] == "csgo"]),
            "valorant": len([c for c in probed_clips if c["game"] == "valorant"]),
        },
        "exact_duplicates": duplicates,
        "clips": probed_clips,
    }

    with AUDIT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(audit_summary, fp, indent=2)

    print(f"Saved Probe Audit JSON to: {AUDIT_JSON}")
    print("=" * 80)


if __name__ == "__main__":
    main()

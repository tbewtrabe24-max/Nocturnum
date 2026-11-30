"""src/nocturnum/probe.py
Video inspection module for Nocturnum.
Extracts metadata, decoded frame counts, container audio flags, and PTS deltas
using OpenCV with container inspection fallback.
"""

from __future__ import annotations

import fractions
import math
import os
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import cv2


def check_mp4_audio(file_path: pathlib.Path) -> bool:
    """Check if an MP4 file contains an audio track by inspecting container atoms."""
    try:
        with file_path.open("rb") as f:
            header = f.read(256 * 1024)
            if b"soun" in header or b"smhd" in header:
                return True
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 512 * 1024), os.SEEK_SET)
            tail = f.read()
            return b"soun" in tail or b"smhd" in tail
    except Exception:
        return False


def probe_single_video(
    video_path: pathlib.Path,
    subset: str,
    label_path: Optional[pathlib.Path] = None,
    label_pairing_method: str = "unlabeled",
    max_pts_frames: int = 500,
) -> Dict[str, Any]:
    """Probe a single video file and return its properties."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_val = float(cap.get(cv2.CAP_PROP_FPS))
    nb_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip()
    if not fourcc_str or any(ord(c) < 32 or ord(c) > 126 for c in fourcc_str):
        fourcc_str = "unknown"

    # Compute fraction representation of fps
    if fps_val > 0:
        frac = fractions.Fraction(fps_val).limit_denominator(1001)
        fps_str = f"{frac.numerator}/{frac.denominator}"
    else:
        fps_str = "0/1"

    # Measure PTS deltas on up to max_pts_frames
    pts_list: List[float] = []
    decoded_count = 0

    while True:
        ret = cap.grab()
        if not ret:
            break
        decoded_count += 1
        if len(pts_list) < max_pts_frames:
            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            pts_list.append(pts_ms / 1000.0)

    cap.release()

    # Calculate pts deltas
    deltas = [pts_list[i] - pts_list[i - 1] for i in range(1, len(pts_list))]
    if deltas:
        pts_delta_min_s = float(min(deltas))
        pts_delta_max_s = float(max(deltas))
    elif fps_val > 0:
        pts_delta_min_s = float(1.0 / fps_val)
        pts_delta_max_s = float(1.0 / fps_val)
    else:
        pts_delta_min_s = 0.0
        pts_delta_max_s = 0.0

    duration_s = decoded_count / fps_val if fps_val > 0 else 0.0
    has_audio = check_mp4_audio(video_path)

    # Standard pixel format in OpenCV VideoCapture is typically yuv420p for H.264 / MPEG-4
    pix_fmt = "yuv420p"
    res_group = f"{width}x{height}"

    return {
        "subset": subset,
        "clip_id": video_path.stem,
        "video_path": str(video_path.resolve()),
        "label_path": str(label_path.resolve()) if label_path and label_path.exists() else "unlabeled",
        "label_pairing_method": label_pairing_method,
        "resolution_group": res_group,
        "width": width,
        "height": height,
        "fps": round(fps_val, 4),
        "fps_str": fps_str,
        "nb_frames_metadata": nb_frames_meta,
        "nb_frames_decoded": decoded_count,
        "duration_s": round(duration_s, 4),
        "codec": fourcc_str,
        "pix_fmt": pix_fmt,
        "has_audio": has_audio,
        "pts_delta_min_s": round(pts_delta_min_s, 6),
        "pts_delta_max_s": round(pts_delta_max_s, 6),
    }


def find_matching_label(
    video_path: pathlib.Path, subset: str, label_index: Dict[str, pathlib.Path]
) -> Optional[pathlib.Path]:
    """Find the matching label path for a given video."""
    stem = video_path.stem
    if subset == "valorant":
        candidate = video_path.parent / f"{stem}_actions.csv"
        if candidate.exists():
            return candidate
    elif subset in ("csgo_expert", "csgo_competitive"):
        csv_name = f"{stem}.csv"
        if csv_name in label_index:
            return label_index[csv_name]
    return None

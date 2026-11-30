"""scripts/ingest_week5_part1b.py
Ingest new CS:GO cheat clips (flush1..flush7), update provenance CSV safely,
generate contact sheets, and execute decode/duplicate audit across all 21 clips.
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

from scripts.validate_cheat_provenance import (
    REQUIRED_COLUMNS,
    HUMAN_COLUMNS,
    validate_provenance_csv,
)

CSV_PATH = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
CONTACT_SHEETS_DIR = _REPO_ROOT / "reports" / "week5" / "contact_sheets"
CONTACT_SHEETS_DIR.mkdir(parents=True, exist_ok=True)


def compute_md5(filepath: pathlib.Path) -> str:
    hasher = hashlib.md5()
    with filepath.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image_gray: np.ndarray, hash_size: int = 8) -> int:
    resized = cv2.resize(image_gray, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])


def hamming_distance(h1: int, h2: int) -> int:
    return bin(h1 ^ h2).count("1")


def generate_contact_sheet(
    video_path: pathlib.Path,
    out_path: pathlib.Path,
    clip_id: str,
    n_frames: int = 6,
) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if total_frames < n_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = [
            int(idx) for idx in np.linspace(total_frames * 0.05, total_frames * 0.95, n_frames)
        ]

    frames = []
    timestamps = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        ts_s = idx / fps
        banner = frame.copy()
        h, w = banner.shape[:2]
        font_scale = max(0.4, w / 1600.0)
        thickness = max(1, int(w / 800.0))
        text = f"f:{idx} ({ts_s:.2f}s)"
        cv2.rectangle(banner, (0, 0), (int(w * 0.4), int(h * 0.1)), (0, 0, 0), -1)
        cv2.putText(banner, text, (10, int(h * 0.07)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness)
        frames.append(banner)
        timestamps.append(ts_s)

    cap.release()

    if len(frames) == 0:
        return False

    # Normalize size for 2x3 grid
    target_w, target_h = 480, 270
    resized_frames = [cv2.resize(f, (target_w, target_h)) for f in frames]

    while len(resized_frames) < 6:
        blank = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        resized_frames.append(blank)

    row1 = np.hstack(resized_frames[0:3])
    row2 = np.hstack(resized_frames[3:6])
    grid = np.vstack([row1, row2])

    top_banner = np.zeros((40, grid.shape[1], 3), dtype=np.uint8)
    dur = total_frames / fps
    w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else target_w
    header_text = f"CLIP: {clip_id} | FILE: {video_path.name} | {len(frames)} frames sampled | total: {total_frames} fr ({dur:.2f}s) @ {fps:.1f}fps"
    cv2.putText(top_banner, header_text, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    final_sheet = np.vstack([top_banner, grid])
    cv2.imwrite(str(out_path), final_sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def ingest_and_audit():
    print("=" * 80)
    print("Week 5, Part 1b: Ingesting New CS:GO Cheat Clips and Auditing")
    print("=" * 80)

    # 1. Read existing CSV
    existing_rows = []
    existing_cids = set()
    existing_fnames = set()
    if CSV_PATH.exists():
        with CSV_PATH.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                existing_rows.append(r)
                existing_cids.add(r["clip_id"])
                existing_fnames.add((r["game"], r["local_filename"]))

    print(f"Loaded {len(existing_rows)} existing provenance rows.")

    # 2. Discover clips in data/cheat_clips/csgo and data/cheat_clips/valorant
    new_rows = []
    csgo_new_files = sorted(
        [p for p in (_REPO_ROOT / "data" / "cheat_clips" / "csgo").glob("*.mp4") if ("csgo", p.name) not in existing_fnames]
    )
    val_new_files = sorted(
        [p for p in (_REPO_ROOT / "data" / "cheat_clips" / "valorant").glob("*.mp4") if ("valorant", p.name) not in existing_fnames]
    )

    print(f"Discovered {len(csgo_new_files)} new CS:GO clips, {len(val_new_files)} new Valorant clips.")

    # Find highest existing csgo clip_id index
    csgo_indices = [
        int(r["clip_id"].split("_")[-1])
        for r in existing_rows
        if r["clip_id"].startswith("cheat_csgo_") and r["clip_id"].split("_")[-1].isdigit()
    ]
    next_csgo_idx = max(csgo_indices, default=0) + 1

    today_str = datetime.date.today().isoformat()

    for p in csgo_new_files:
        cid = f"cheat_csgo_{next_csgo_idx:02d}"
        next_csgo_idx += 1

        cap = cv2.VideoCapture(str(p))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = round(float(cap.get(cv2.CAP_PROP_FPS)), 2)
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        dur = round(cnt / fps, 2) if fps > 0 else 0.0

        row = {c: "" for c in REQUIRED_COLUMNS}
        row.update({
            "clip_id": cid,
            "game": "csgo",
            "label": "cheat",
            "resolution": f"{w}x{h}",
            "fps": str(fps),
            "duration_s": str(dur),
            "segment_start_s": "0.0",
            "segment_end_s": str(dur),
            "local_filename": p.name,
            "date_collected": today_str,
        })
        new_rows.append(row)
        print(f"  Added new row: {cid} -> {p.name} ({w}x{h}, {fps}fps, {dur}s)")

    # 3. Write updated CSV (preserving existing rows exactly)
    all_rows = existing_rows + new_rows
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nUpdated {CSV_PATH.name} with {len(all_rows)} total rows ({len(new_rows)} new rows appended).")

    # 4. Generate contact sheets for new clips
    print("\nGenerating contact sheets for new clips...")
    for r in new_rows:
        cid = r["clip_id"]
        game = r["game"]
        fname = r["local_filename"]
        vpath = _REPO_ROOT / "data" / "cheat_clips" / game / fname
        sheet_path = CONTACT_SHEETS_DIR / f"{cid}.jpg"
        ok = generate_contact_sheet(vpath, sheet_path, cid)
        print(f"  Contact sheet for {cid} ({fname}): {'OK' if ok else 'FAIL'}")

    # 5. Run full Decode and Duplicate Audit on ALL clips
    print("\nExecuting comprehensive decode and duplicate audit across ALL clips...")
    audit_records = []
    seen_md5 = {}
    dhashes = {}

    for r in all_rows:
        cid = r["clip_id"]
        game = r["game"]
        fname = r["local_filename"]
        vpath = _REPO_ROOT / "data" / "cheat_clips" / game / fname

        rec = {
            "clip_id": cid,
            "game": game,
            "filename": fname,
            "exists": vpath.is_file(),
            "md5": None,
            "decode_success": False,
            "actual_frames": 0,
            "fps": float(r["fps"]),
            "resolution": r["resolution"],
            "dhash_mid": None,
            "duplicate_of": None,
        }

        if vpath.is_file():
            md5_val = compute_md5(vpath)
            rec["md5"] = md5_val
            if md5_val in seen_md5:
                rec["duplicate_of"] = seen_md5[md5_val]
            else:
                seen_md5[md5_val] = cid

            cap = cv2.VideoCapture(str(vpath))
            if cap.isOpened():
                frame_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                mid_idx = frame_cnt // 2
                cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    rec["decode_success"] = True
                    rec["actual_frames"] = frame_cnt
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    h_val = compute_dhash(gray)
                    rec["dhash_mid"] = h_val
                    dhashes[cid] = h_val

        audit_records.append(rec)

    # Check perceptual near-duplicates (Hamming distance <= 2)
    near_dupes = []
    cids = list(dhashes.keys())
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            c1, c2 = cids[i], cids[j]
            dist = hamming_distance(dhashes[c1], dhashes[c2])
            if dist <= 2:
                near_dupes.append((c1, c2, dist))

    print("\n--- Audit Results ---")
    print(f"Total clips inspected: {len(audit_records)}")
    failed_decode = [r["clip_id"] for r in audit_records if not r["decode_success"]]
    exact_dupes = [r["clip_id"] for r in audit_records if r["duplicate_of"]]
    print(f"Decode failures: {len(failed_decode)} {failed_decode}")
    print(f"Exact MD5 duplicates: {len(exact_dupes)} {exact_dupes}")
    print(f"Near-duplicates (dHash <= 2): {len(near_dupes)} {near_dupes}")

    # 6. Run validator
    val_res = validate_provenance_csv(CSV_PATH, clips_root=_REPO_ROOT / "data" / "cheat_clips")
    print(f"\nProvenance Validation Status: {val_res['status']}")
    print(f"Games breakdown: {val_res['games_breakdown']}")

    # 7. Check human-empty columns
    print("\nHuman Columns Status:")
    for col, stat in val_res["human_fill_stats"].items():
        print(f"  {col:25}: {stat}")

    # Save probe audit JSON
    audit_json = _REPO_ROOT / "reports" / "week5" / "cheat_clips_full_probe_audit.json"
    with audit_json.open("w", encoding="utf-8") as f:
        json.dump({
            "total_clips": len(audit_records),
            "by_game": val_res["games_breakdown"],
            "decode_failures": failed_decode,
            "exact_duplicates": exact_dupes,
            "near_duplicates": near_dupes,
            "human_fill_stats": val_res["human_fill_stats"],
            "clips": audit_records,
        }, f, indent=2)
    print(f"\nAudit summary written to: {audit_json}")


if __name__ == "__main__":
    ingest_and_audit()

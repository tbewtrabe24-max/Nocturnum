"""scripts/export_d3b_labelling_set.py
Prepares an export for a second Valorant independent held-out test set (D3b):
- 40 frames from 40 distinct Sunain clips (none of the 50 D3 clips).
- Sampled at active combat moments (MOUSE_L == 1).
- Fixed seed 42, deduplicated at dHash > 2 against D3 frames and within D3b.
- Same classes.txt and LABELLING_GUIDE.md as D3.
- Strictly held-out and never trained on.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST_CSV = _REPO_ROOT / "data" / "derived" / "manifest.csv"
DET_DIR = _REPO_ROOT / "data" / "derived" / "detection"
SEED = 42
DHASH_THRESHOLD = 2


def compute_dhash_from_bgr(img_bgr: np.ndarray) -> int:
    """Compute 64-bit difference hash (dHash) from BGR frame."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def hamming_distance(a: int, b: int) -> int:
    """Compute bitwise Hamming distance between two 64-bit integer hashes."""
    return bin(a ^ b).count("1")


def is_near_duplicate(candidate_hash: int, hash_collection: Set[int], threshold: int = DHASH_THRESHOLD) -> bool:
    """Check if candidate hash matches any hash in collection within threshold."""
    for h in hash_collection:
        if hamming_distance(candidate_hash, h) <= threshold:
            return True
    return False


def load_existing_valorant_hashes() -> Set[int]:
    """Collect dHashes from training images and D3 test images."""
    hashes: Set[int] = set()

    # D3 manifest
    d3_manifest = DET_DIR / "valorant_sunain_test_labelling_manifest.csv"
    if d3_manifest.is_file():
        m = pd.read_csv(d3_manifest)
        for h in m["dhash_hex"].dropna():
            hashes.add(int(str(h), 16))

    # Valorant train list
    train_txt = DET_DIR / "valorant_train.txt"
    if train_txt.is_file():
        lines = [l.strip() for l in train_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
        for p in lines:
            fp = pathlib.Path(p)
            if fp.is_file():
                im = cv2.imread(str(fp))
                if im is not None:
                    hashes.add(compute_dhash_from_bgr(im))

    return hashes


def export_d3b() -> Dict[str, object]:
    print("=" * 75)
    print("Exporting D3b: Second Independent Held-Out Test Set (40 Combat Frames)")
    print("=" * 75)

    mdf = pd.read_csv(MANIFEST_CSV)
    val_mdf = mdf[mdf["subset"] == "valorant"].copy()

    # Exclude all 50 clips used in D3
    d3_manifest = pd.read_csv(DET_DIR / "valorant_sunain_test_labelling_manifest.csv")
    d3_clips = set(d3_manifest["clip_id"].unique())
    avail = val_mdf[~val_mdf["clip_id"].isin(d3_clips)].sort_values("clip_id").reset_index(drop=True)

    print(f"Total Valorant clips:      {len(val_mdf)}")
    print(f"D3 clips (excluded):       {len(d3_clips)}")
    print(f"Available non-D3 clips:    {len(avail)}")

    # Collect clips with MOUSE_L == 1
    candidates = []
    for _, r in avail.iterrows():
        lp = pathlib.Path(str(r["label_path"]))
        if not lp.is_file():
            continue
        ldf = pd.read_csv(lp)
        clicks = ldf[ldf["MOUSE_L"] == 1]["FRAME"].values
        if len(clicks) > 0:
            candidates.append((r, clicks))

    print(f"Non-D3 clips with MOUSE_L: {len(candidates)}")

    # Setup output directory
    out_base = DET_DIR / "labelling" / "valorant_sunain_d3b_test_set"
    img_dir = out_base / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    existing_hashes = load_existing_valorant_hashes()
    selected_hashes: Set[int] = set()

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(candidates))

    rows = []
    out_paths = []
    skipped_dups = 0

    for idx in perm:
        if len(rows) >= 40:
            break
        r, clicks = candidates[int(idx)]
        clip_id = str(r["clip_id"])
        res_g = str(r["resolution_group"])

        cap = cv2.VideoCapture(str(r["video_path"]))
        click_perm = rng.permutation(len(clicks))
        for c_idx in click_perm:
            fnum = int(clicks[int(c_idx)]) - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fnum))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            h = compute_dhash_from_bgr(frame)
            if is_near_duplicate(h, existing_hashes) or is_near_duplicate(h, selected_hashes):
                skipped_dups += 1
                continue

            fname = f"val_sunain_d3b_{len(rows) + 1:03d}_{res_g}_{clip_id[:20]}_f{fnum}.png"
            out_img_path = img_dir / fname
            cv2.imwrite(str(out_img_path), frame)
            selected_hashes.add(h)
            out_paths.append(str(out_img_path.resolve()))

            rows.append({
                "sample_id": len(rows) + 1,
                "image_path": str(out_img_path.resolve()),
                "clip_id": clip_id,
                "resolution_group": res_g,
                "frame_idx": fnum,
                "dhash_hex": f"{h:016x}",
                "seed": SEED,
            })
            break
        cap.release()

    if len(rows) != 40:
        raise RuntimeError(f"Expected to export exactly 40 frames, but exported {len(rows)}")

    # Write classes.txt
    (out_base / "classes.txt").write_text("crosshair\nenemy\nenemyhead\nteammate\n", encoding="utf-8")

    # Write LABELLING_GUIDE.md
    guide = """# Valorant Sunain Independent Held-Out Test Set (D3b: Active Combat) — Labelling Guide

- **Source:** Unlabelled Sunain Gameplay clips (40 frames across 40 distinct clips, disjoint from the 50 D3 clips, sampled at MOUSE_L == 1 active combat moments, seed 42, deduplicated at dHash > 2).
- **Strict Rules:**
  - **HELD-OUT TEST SET ONLY:** Never train or fine-tune any model on these frames.
  - **NO PRE-LABELLING:** Raw frames only; never pre-labelled with model predictions.
- **Classes (exact existing 4 Valorant classes):**
  1. `crosshair`: Screen-centre aiming reticle (draw tight bounding box around the reticle, ~15x15 px).
  2. `enemy`: Visible opposing enemy player body (red/yellow highlight).
  3. `enemyhead`: Visible head region of an enemy player.
  4. `teammate`: Visible friendly teammate player (do not label behind-wall silhouettes unless physically in line-of-sight).
- **Exclusions:** Do not label HUD elements, ability icons, minimaps, keypress overlays (`QWEASD`), or weapon viewmodels.
"""
    (out_base / "LABELLING_GUIDE.md").write_text(guide, encoding="utf-8")

    # Write path list and manifest
    list_path = DET_DIR / "valorant_sunain_d3b_test_labelling_frames.txt"
    manifest_path = DET_DIR / "valorant_sunain_d3b_test_labelling_manifest.csv"

    list_path.write_text("\n".join(out_paths) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(manifest_path, index=False)

    print(f"\nSuccessfully exported {len(rows)} frames from {len(rows)} distinct clips.")
    print(f"Skipped near-duplicates: {skipped_dups}")
    print(f"Path list saved:         {list_path}")
    print(f"Manifest saved:          {manifest_path}")
    print(f"Export directory:        {out_base}")

    return {
        "frames_exported": len(rows),
        "unique_clips": len(rows),
        "skipped_dups": skipped_dups,
        "list_path": str(list_path),
        "manifest_path": str(manifest_path),
    }


if __name__ == "__main__":
    export_d3b()

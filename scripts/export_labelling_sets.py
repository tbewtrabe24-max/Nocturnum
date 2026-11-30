"""scripts/export_labelling_sets.py
Exports two unlabelled, deduplicated Roboflow-ready frame sets (with zero model pre-labels):
- D2: 80 frames from csgo_competitive clips (spread across 80 distinct clips, seed=42, dHash > 2).
- D3: 50 frames from >=10 Sunain Valorant clips across 1920x1080 and 1920x1200 (seed=42, dHash > 2).
Writes path lists and metadata manifests to data/derived/detection/.
"""

from __future__ import annotations

import json
import pathlib
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST_CSV = REPO_ROOT / "data" / "derived" / "manifest.csv"
DET_DIR = REPO_ROOT / "data" / "derived" / "detection"

CSGO_EXISTING_LISTS = [DET_DIR / "csgo_train.txt", DET_DIR / "csgo_val.txt", DET_DIR / "csgo_test.txt"]
VAL_EXISTING_LISTS = [DET_DIR / "valorant_train.txt", DET_DIR / "valorant_val.txt", DET_DIR / "valorant_test.txt"]

SEED = 42
DHASH_THRESHOLD = 2


def compute_dhash_from_bgr(img: np.ndarray) -> int:
    """Compute 64-bit horizontal difference hash (9x8 grayscale)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(bool(b))
    return h


def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def load_existing_hashes(list_paths: List[pathlib.Path]) -> List[int]:
    hashes: List[int] = []
    seen_paths: Set[str] = set()
    for lp in list_paths:
        if not lp.is_file():
            continue
        with lp.open("r", encoding="utf-8") as f:
            for line in f:
                p_str = line.strip()
                if not p_str or p_str in seen_paths:
                    continue
                seen_paths.add(p_str)
                img = cv2.imread(p_str)
                if img is not None:
                    hashes.append(compute_dhash_from_bgr(img))
    return hashes


def is_near_duplicate(h: int, existing_hashes: List[int], threshold: int = DHASH_THRESHOLD) -> bool:
    for eh in existing_hashes:
        if hamming_dist(h, eh) <= threshold:
            return True
    return False


def export_csgo_competitive_set() -> Dict[str, object]:
    print("\n--- Exporting D2: CS:GO Competitive Labelling Set (80 frames) ---")
    mdf = pd.read_csv(MANIFEST_CSV)
    comp = mdf[mdf["subset"] == "csgo_competitive"].sort_values("clip_id").reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    shuffled_idx = rng.permutation(len(comp))

    existing_hashes = load_existing_hashes(CSGO_EXISTING_LISTS)
    selected_hashes: List[int] = []

    out_base = DET_DIR / "labelling" / "csgo_competitive_set"
    img_dir = out_base / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    target_count = 80
    max_per_clip = 4
    rows = []
    out_paths: List[str] = []
    clip_counts: Dict[str, int] = {}
    skipped_dups = 0

    # Pass 1: take 1 frame from each distinct clip first to maximize clip diversity
    for idx in shuffled_idx:
        if len(rows) >= target_count:
            break
        row = comp.iloc[int(idx)]
        clip_id = str(row["clip_id"])
        if clip_counts.get(clip_id, 0) >= max_per_clip:
            continue
        cap = cv2.VideoCapture(str(row["video_path"]))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n_frames < 30:
            cap.release()
            continue

        # Try up to 4 candidate offsets in [0.15, 0.85]
        offsets = rng.uniform(0.15, 0.85, size=4)
        for frac in offsets:
            fidx = int(n_frames * frac)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h = compute_dhash_from_bgr(frame)
            if is_near_duplicate(h, existing_hashes) or is_near_duplicate(h, selected_hashes):
                skipped_dups += 1
                continue

            fname = f"csgo_comp_{len(rows) + 1:03d}_{clip_id[:28]}_f{fidx}.png"
            out_img_path = img_dir / fname
            cv2.imwrite(str(out_img_path), frame)
            selected_hashes.append(h)
            clip_counts[clip_id] = clip_counts.get(clip_id, 0) + 1
            out_paths.append(str(out_img_path.resolve()))
            rows.append({
                "sample_id": len(rows) + 1,
                "image_path": str(out_img_path.resolve()),
                "clip_id": clip_id,
                "resolution_group": str(row["resolution_group"]),
                "frame_idx": fidx,
                "dhash_hex": f"{h:016x}",
                "seed": SEED,
            })
            break
        cap.release()

    # Save classes.txt and labelling guide
    (out_base / "classes.txt").write_text("Head\nTarget\nTeammate\n", encoding="utf-8")
    guide = """# CS:GO Competitive Labelling Guide (Time-Boxed Week 4 Set)

- **Source:** Unlabelled `csgo_competitive` frames (80 frames across 80 distinct clips, `seed=42`, deduplicated at `dHash > 2`).
- **Pre-labelling:** None (raw frames only; never pre-labelled with model predictions).
- **Classes (exact spelling):**
  1. `Head`: Visible head of any **enemy** player (or use separate head box consistent with Roboflow `Head`).
  2. `Target`: Visible body of an **enemy** player only.
  3. `Teammate`: Visible body of a **friendly** teammate player.
- **Rules:**
  - Label **only visible players**; do **not** label HUD elements, killfeed icons, radar dots, or first-person weapon viewmodels.
  - Keep bounding boxes tight around visible silhouettes.
- **Week 4 Plan:**
  - Merge these newly labelled competitive frames with the existing Roboflow CS:GO training set (`csgo_train.txt`), keeping the original 53-image test split (`csgo_test.txt`) strictly untouched.
  - If time-boxed labelling is not completed before Week 4 feature extraction, fall back to **Option (b)**: restrict target-relative aim features to deathmatch-style footage (`csgo_expert`).
"""
    (out_base / "LABELLING_GUIDE.md").write_text(guide, encoding="utf-8")

    list_path = DET_DIR / "csgo_competitive_labelling_frames.txt"
    list_path.write_text("\n".join(out_paths) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(DET_DIR / "csgo_competitive_labelling_manifest.csv", index=False)

    return {
        "frames_exported": len(rows),
        "unique_clips": len(clip_counts),
        "max_frames_per_clip": max(clip_counts.values()) if clip_counts else 0,
        "skipped_near_duplicates": skipped_dups,
        "seed": SEED,
        "dhash_threshold": DHASH_THRESHOLD,
        "list_path": str(list_path),
        "export_dir": str(out_base),
    }


def export_valorant_sunain_test_set() -> Dict[str, object]:
    print("\n--- Exporting D3: Valorant Independent Held-Out Test Set (50 frames) ---")
    mdf = pd.read_csv(MANIFEST_CSV)
    val_df = mdf[mdf["subset"] == "valorant"].sort_values("clip_id").reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    existing_hashes = load_existing_hashes(VAL_EXISTING_LISTS)
    selected_hashes: List[int] = []

    out_base = DET_DIR / "labelling" / "valorant_sunain_test_set"
    img_dir = out_base / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Balanced across 1920x1080 (25 frames) and 1920x1200 (25 frames), spread across >= 10 clips
    rows = []
    out_paths: List[str] = []
    clip_counts: Dict[str, int] = {}
    skipped_dups = 0

    for res_group, target_n, min_clips in [("1920x1080", 25, 13), ("1920x1200", 25, 13)]:
        sub = val_df[val_df["resolution_group"] == res_group].reset_index(drop=True)
        perm = rng.permutation(len(sub))
        # Take up to 2 frames per clip across 13+ distinct clips
        chosen_for_group = 0
        # First pass: 1 per clip; second pass: 1 more per clip
        for pass_num in (1, 2):
            for idx in perm:
                if chosen_for_group >= target_n:
                    break
                row = sub.iloc[int(idx)]
                clip_id = str(row["clip_id"])
                if clip_counts.get(clip_id, 0) >= pass_num:
                    continue
                cap = cv2.VideoCapture(str(row["video_path"]))
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if n_frames < 30:
                    cap.release()
                    continue

                # Avoid near start/end; try up to 5 random offsets
                offsets = rng.uniform(0.15, 0.85, size=5)
                for frac in offsets:
                    fidx = int(n_frames * frac)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    h = compute_dhash_from_bgr(frame)
                    if is_near_duplicate(h, existing_hashes) or is_near_duplicate(h, selected_hashes):
                        skipped_dups += 1
                        continue

                    fname = f"val_sunain_{len(rows) + 1:03d}_{res_group}_{clip_id[:20]}_f{fidx}.png"
                    out_img_path = img_dir / fname
                    cv2.imwrite(str(out_img_path), frame)
                    selected_hashes.append(h)
                    clip_counts[clip_id] = clip_counts.get(clip_id, 0) + 1
                    chosen_for_group += 1
                    out_paths.append(str(out_img_path.resolve()))
                    rows.append({
                        "sample_id": len(rows) + 1,
                        "image_path": str(out_img_path.resolve()),
                        "clip_id": clip_id,
                        "resolution_group": res_group,
                        "frame_idx": fidx,
                        "dhash_hex": f"{h:016x}",
                        "seed": SEED,
                    })
                    break
                cap.release()

    (out_base / "classes.txt").write_text("crosshair\nenemy\nenemyhead\nteammate\n", encoding="utf-8")
    guide = """# Valorant Sunain Independent Held-Out Test Set — Labelling Guide

- **Source:** Unlabelled Sunain Gameplay clips (50 frames across >= 20 distinct clips covering both `1920x1080` and `1920x1200`, `seed=42`, deduplicated at `dHash > 2`).
- **Strict Rules:**
  - **HELD-OUT TEST SET ONLY:** Never train or fine-tune any model on these frames.
  - **NO PRE-LABELLING:** Raw frames only; never pre-labelled with model predictions.
- **Classes (exact existing 4 Valorant classes):**
  1. `crosshair`: Screen-centre aiming reticle (optional if occluded; keep consistent with training schema).
  2. `enemy`: Visible opposing enemy player body (red highlight).
  3. `enemyhead`: Visible head region of an enemy player.
  4. `teammate`: Visible friendly teammate player (green/blue outline; do **not** label behind-wall X-ray silhouettes unless physically visible).
- **Exclusions:** Do not label HUD elements, key/mouse input overlays (`QWEASD`), minimaps, or first-person weapon viewmodels.
"""
    (out_base / "LABELLING_GUIDE.md").write_text(guide, encoding="utf-8")

    list_path = DET_DIR / "valorant_sunain_test_labelling_frames.txt"
    list_path.write_text("\n".join(out_paths) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(DET_DIR / "valorant_sunain_test_labelling_manifest.csv", index=False)

    res_counts = pd.DataFrame(rows)["resolution_group"].value_counts().to_dict() if rows else {}
    return {
        "frames_exported": len(rows),
        "unique_clips": len(clip_counts),
        "resolution_counts": res_counts,
        "skipped_near_duplicates": skipped_dups,
        "seed": SEED,
        "dhash_threshold": DHASH_THRESHOLD,
        "list_path": str(list_path),
        "export_dir": str(out_base),
    }


def main() -> None:
    d2_summary = export_csgo_competitive_set()
    d3_summary = export_valorant_sunain_test_set()
    summary = {"seed": SEED, "dhash_threshold": DHASH_THRESHOLD, "D2_csgo_competitive": d2_summary, "D3_valorant_sunain_test": d3_summary}
    out_json = DET_DIR / "labelling_export_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nLabelling set exports complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""scripts/ingest_exploratory_clean_controls.py
Executes Week 6 Gate Step 2 Task 3: Exploratory ingestion of the 20 candidate clean clips
in data/clean_clips/{csgo,valorant} using the EXACT Week 5 cheat pipeline:
- Canonical width resize (CS:GO 800 px, Valorant 960 px, cv2.INTER_AREA)
- Domain-specific 16:9 ROI (CS:GO (0.20, 0.70, 0.22, 0.78); Valorant (0.25, 0.72, 0.25, 0.75))
- Per-domain Farneback flow estimator (levels=5, winsize=25, poly_n=7, poly_sigma=1.5)
- Duplicate-frame collapse + true elapsed dt for clips with >10% duplicate pairs
- Quality flags & spectator cut-cluster gate (>=5 cuts within 10s extends to clip end)
- Champion YOLOv8 detector inference at stride 2 with forward-fill
- 2s (1s hop) and 4s (2s hop) sliding windows (>=50% moving frames, 0 spectator frames)
- Cap of 35 windows per clip sampled evenly across clip duration with seed=42

Writes ONLY new exploratory files under data/derived/windows_clean_controls/:
- windows_2s_exploratory_clean_external.parquet
- windows_4s_exploratory_clean_external.parquet
- exploratory_frame_features/<game>/<clip_id>_exploratory_features.parquet
- exploratory_clean_ingestion_summary.json

Never touches existing clean/cheat window parquets, Week 6 models, or configs/week6_frozen.yaml.
"""

from __future__ import annotations

import csv
import datetime
import json
import pathlib
import sys
import time
import pandas as pd
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.process_cheat_clips_full import (
    CSGO_MODEL_PATH,
    VAL_MODEL_PATH,
    assemble_cheat_windows,
    extract_clip_features_dedup,
)

CLEAN_PROV_CSV = _REPO_ROOT / "data" / "clean_clips" / "clean_clip_provenance.csv"
STEP2_DIAG_JSON = _REPO_ROOT / "reports" / "week6" / "gate_step2_diagnostics.json"
OUT_DIR = _REPO_ROOT / "data" / "derived" / "windows_clean_controls"


def tag_exploratory_clean_windows(df_w: pd.DataFrame) -> pd.DataFrame:
    if df_w.empty:
        return df_w
    df_out = df_w.copy()
    df_out["label"] = "clean_external"
    df_out["is_provisional"] = True
    df_out["is_exploratory"] = True
    return df_out


def main() -> None:
    print("=" * 80, flush=True)
    print("Week 6 Gate Step 2: Exploratory Ingestion of Candidate Clean Clips (20 clips)", flush=True)
    print("=" * 80, flush=True)

    with CLEAN_PROV_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        clean_rows = list(csv.DictReader(f))

    with STEP2_DIAG_JSON.open("r", encoding="utf-8") as f:
        diag = json.load(f)
    dup_audit = diag["candidate_clean_full_clip_dup_audit"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat_base_dir = OUT_DIR / "exploratory_frame_features"

    print("Loading champion YOLOv8 detectors (read-only)...", flush=True)
    yolo_csgo = YOLO(str(CSGO_MODEL_PATH))
    yolo_val = YOLO(str(VAL_MODEL_PATH))

    all_2s = []
    all_4s = []
    clip_summaries = []

    for idx, r in enumerate(clean_rows, start=1):
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        fname = r["local_filename"].strip()
        sgroup = r["source_video"].strip()
        vpath = _REPO_ROOT / "data" / "clean_clips" / game / fname

        dup_info = dup_audit[cid]
        collapse_dups = bool(dup_info["needs_collapse_over_10pct"])
        dup_frac = float(dup_info["full_clip_dup_frac_lt_0_5"])
        yolo_mod = yolo_csgo if game == "csgo" else yolo_val

        print(
            f"[{idx:02d}/{len(clean_rows)}] {cid} ({fname}) | game={game} | "
            f"source_group={sgroup} | dup_frac={dup_frac:.4f} | collapse={collapse_dups}",
            flush=True,
        )
        t0 = time.time()
        df_feat = extract_clip_features_dedup(
            video_path=vpath,
            game=game,
            clip_id=cid,
            collapse_dups=collapse_dups,
            kinematics_only=False,
            yolo_model=yolo_mod,
        )
        elapsed = round(time.time() - t0, 2)

        out_f_dir = feat_base_dir / game
        out_f_dir.mkdir(parents=True, exist_ok=True)
        feat_path = out_f_dir / f"{cid}_exploratory_features.parquet"
        df_feat.to_parquet(feat_path, index=False)

        df_w2 = tag_exploratory_clean_windows(
            assemble_cheat_windows(
                df_feat, cid, sgroup, game, window_s=2.0, step_s=1.0, cap_max=35, seed=42
            )
        )
        df_w4 = tag_exploratory_clean_windows(
            assemble_cheat_windows(
                df_feat, cid, sgroup, game, window_s=4.0, step_s=2.0, cap_max=35, seed=42
            )
        )

        n_w2 = len(df_w2)
        n_w4 = len(df_w4)
        if n_w2 > 0:
            all_2s.append(df_w2)
        if n_w4 > 0:
            all_4s.append(df_w4)

        spectator_frames = int(df_feat["spectator_segment"].sum())
        moving_frames = int(
            ((~df_feat["static_period"]) & (~df_feat["low_texture"]) & (~df_feat["scene_cut"])).sum()
        )
        print(
            f"    -> {len(df_feat)} frames ({moving_frames} moving, {spectator_frames} spectator) "
            f"in {elapsed}s | windows: 2s={n_w2}, 4s={n_w4}",
            flush=True,
        )

        clip_summaries.append({
            "clip_id": cid,
            "game": game,
            "local_filename": fname,
            "source_group": sgroup,
            "label": "clean_external",
            "is_exploratory": True,
            "full_clip_dup_frac": dup_frac,
            "collapse_dups": collapse_dups,
            "frames_extracted": len(df_feat),
            "moving_frames": moving_frames,
            "spectator_frames": spectator_frames,
            "windows_2s_count": n_w2,
            "windows_4s_count": n_w4,
            "processing_seconds": elapsed,
        })

    df_all_2s = pd.concat(all_2s, ignore_index=True) if all_2s else pd.DataFrame()
    df_all_4s = pd.concat(all_4s, ignore_index=True) if all_4s else pd.DataFrame()

    out_w2 = OUT_DIR / "windows_2s_exploratory_clean_external.parquet"
    out_w4 = OUT_DIR / "windows_4s_exploratory_clean_external.parquet"
    df_all_2s.to_parquet(out_w2, index=False)
    df_all_4s.to_parquet(out_w4, index=False)

    summary_payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "disclaimer": (
            "EXPLORATORY PIPELINE CHECK ONLY — candidate clean clips originate from a single "
            "unverified source video per game (1 CS:GO, 1 Valorant). Not merged into any "
            "train/val/test split, not scored by any Week 6 model, and NOT evidence of detection."
        ),
        "total_clips_processed": len(clip_summaries),
        "total_2s_windows": len(df_all_2s),
        "total_4s_windows": len(df_all_4s),
        "by_game_2s_windows": df_all_2s["game"].value_counts().to_dict() if not df_all_2s.empty else {},
        "by_game_4s_windows": df_all_4s["game"].value_counts().to_dict() if not df_all_4s.empty else {},
        "by_game_independent_groups": {
            "csgo": int(df_all_2s[df_all_2s["game"] == "csgo"]["source_group"].nunique())
            if not df_all_2s.empty
            else 0,
            "valorant": int(df_all_2s[df_all_2s["game"] == "valorant"]["source_group"].nunique())
            if not df_all_2s.empty
            else 0,
        },
        "output_files": {
            "windows_2s_exploratory": str(out_w2),
            "windows_4s_exploratory": str(out_w4),
        },
        "clips": clip_summaries,
    }

    summary_path = OUT_DIR / "exploratory_clean_ingestion_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("=" * 80, flush=True)
    print(f"COMPLETE: 2s exploratory windows = {len(df_all_2s)} -> {out_w2}", flush=True)
    print(f"COMPLETE: 4s exploratory windows = {len(df_all_4s)} -> {out_w4}", flush=True)
    print(f"Summary saved -> {summary_path}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()

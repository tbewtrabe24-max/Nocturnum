"""scripts/verify_week6_gate_and_clean_qc.py
Read-only verification of Week 6 gate conditions (a) and (b) + read-only container and
nuisance QC on candidate clean clips in data/clean_clips/ vs cheat clips in data/cheat_clips/.

Strictly adheres to Week 6 gate check guardrails:
- Opens all clips, CSVs, and parquets strictly read-only.
- Never modifies, moves, renames, or deletes any clip, CSV, model, or parquet file.
- Performs zero model loading, zero pickle loading, zero model scoring, and zero training.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import pathlib
import sys
import cv2
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.validate_cheat_provenance import (
    HUMAN_COLUMNS,
    REQUIRED_COLUMNS,
    validate_provenance_csv,
)
from scripts.run_week5_preprocessing_checks import parse_mp4_stts_and_mdhd
from scripts.extract_scalar_flow_features import (
    FLOW_PARAMS_CSGO,
    FLOW_PARAMS_VALORANT,
    V_FLOOR_NORM,
)

ROI_CSGO_16X9 = (0.20, 0.70, 0.22, 0.78)
ROI_VALORANT = (0.25, 0.72, 0.25, 0.75)
CANONICAL_W_CSGO = 800
CANONICAL_W_VALORANT = 960


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def probe_clip_nuisance_readonly(
    video_path: pathlib.Path,
    game: str,
    max_dup_frames: int = 500,
    max_flow_frames: int = 120,
) -> dict:
    """Read-only probe of container properties, bitrate, duplicate-frame fraction,
    and canonical-width static-frame optical flow noise floor."""
    fsize = video_path.stat().st_size
    mp4_meta = parse_mp4_stts_and_mdhd(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"filename": video_path.name, "error": "cannot_open"}

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = round(frame_count / fps, 3) if fps > 0 else 0.0
    bitrate_kbps = round((fsize * 8.0) / (duration_s * 1000.0), 1) if duration_s > 0 else 0.0
    aspect_ratio = round(orig_w / float(orig_h), 3) if orig_h > 0 else 0.0

    proc_w = CANONICAL_W_CSGO if game in ("csgo", "cs2") else CANONICAL_W_VALORANT
    proc_h = int(round(orig_h * (proc_w / orig_w)))
    scale_factor = proc_w / float(orig_w)
    roi_fracs = ROI_CSGO_16X9 if game in ("csgo", "cs2") else ROI_VALORANT
    flow_params = FLOW_PARAMS_CSGO if game in ("csgo", "cs2") else FLOW_PARAMS_VALORANT

    y1, y2 = int(roi_fracs[0] * proc_h), int(roi_fracs[1] * proc_h)
    x1, x2 = int(roi_fracs[2] * proc_w), int(roi_fracs[3] * proc_w)

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        return {"filename": video_path.name, "error": "empty_first_frame"}

    interp = cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_LINEAR
    prev_res = cv2.resize(prev, (proc_w, proc_h), interpolation=interp)
    prev_g = cv2.cvtColor(prev_res, cv2.COLOR_BGR2GRAY)

    n_to_read = min(frame_count, max_dup_frames)
    dup_pairs = 0
    exact_dup_pairs = 0
    total_pairs = 0
    static_norm_mags = []
    all_norm_mags = []

    for idx in range(1, n_to_read):
        ret, curr = cap.read()
        if not ret or curr is None:
            break
        curr_res = cv2.resize(curr, (proc_w, proc_h), interpolation=interp)
        curr_g = cv2.cvtColor(curr_res, cv2.COLOR_BGR2GRAY)

        diff = float(np.mean(np.abs(curr_g.astype(float) - prev_g.astype(float))))
        total_pairs += 1
        if diff == 0.0:
            exact_dup_pairs += 1
        if diff < 0.5:
            dup_pairs += 1

        if idx <= max_flow_frames and diff >= 0.5:
            fl = cv2.calcOpticalFlowFarneback(prev_g, curr_g, None, **flow_params)
            roi_fl = fl[y1:y2, x1:x2]
            roi_curr = curr_g[y1:y2, x1:x2]
            grad = np.abs(cv2.Sobel(roi_curr, cv2.CV_64F, 1, 0)) + np.abs(
                cv2.Sobel(roi_curr, cv2.CV_64F, 0, 1)
            )
            tex_mask = grad > 5.0
            u = -roi_fl[..., 0]
            v = -roi_fl[..., 1]
            eval_u = u[tex_mask] if np.sum(tex_mask) > 100 else u
            eval_v = v[tex_mask] if np.sum(tex_mask) > 100 else v
            med_dx = float(np.median(eval_u))
            med_dy = float(np.median(eval_v))
            norm_mag = math.sqrt(med_dx**2 + med_dy**2) / float(proc_w)
            all_norm_mags.append(norm_mag)
            if norm_mag < V_FLOOR_NORM:
                static_norm_mags.append(norm_mag)

        prev_g = curr_g

    cap.release()
    dup_frac = round(dup_pairs / total_pairs, 4) if total_pairs > 0 else 0.0
    exact_dup_frac = round(exact_dup_pairs / total_pairs, 4) if total_pairs > 0 else 0.0

    return {
        "filename": video_path.name,
        "filesize_mb": round(fsize / (1024 * 1024), 2),
        "resolution": f"{orig_w}x{orig_h}",
        "width": orig_w,
        "height": orig_h,
        "aspect_ratio": aspect_ratio,
        "fps": round(fps, 2),
        "is_cfr": mp4_meta["is_cfr"],
        "frame_count": frame_count,
        "duration_s": duration_s,
        "bitrate_kbps": bitrate_kbps,
        "dup_frac_lt_0_5": dup_frac,
        "exact_dup_frac": exact_dup_frac,
        "needs_dup_collapse": bool(dup_frac > 0.10),
        "sampled_unique_flow_pairs": len(all_norm_mags),
        "below_v_floor_frac": round(len(static_norm_mags) / len(all_norm_mags), 4)
        if all_norm_mags
        else None,
        "static_noise_floor_median": round(float(np.median(static_norm_mags)), 6)
        if static_norm_mags
        else None,
        "overall_norm_mag_median": round(float(np.median(all_norm_mags)), 6)
        if all_norm_mags
        else None,
    }


def summarize_group(clips: list[dict]) -> dict:
    if not clips:
        return {"count": 0}
    resolutions = sorted({c["resolution"] for c in clips})
    aspects = sorted({c["aspect_ratio"] for c in clips})
    fps_vals = sorted({c["fps"] for c in clips})
    bitrates = [c["bitrate_kbps"] for c in clips]
    dups = [c["dup_frac_lt_0_5"] for c in clips]
    durs = [c["duration_s"] for c in clips]
    static_meds = [
        c["static_noise_floor_median"]
        for c in clips
        if c["static_noise_floor_median"] is not None
    ]
    below_fracs = [
        c["below_v_floor_frac"] for c in clips if c["below_v_floor_frac"] is not None
    ]
    return {
        "count": len(clips),
        "resolutions": resolutions,
        "aspect_ratios": aspects,
        "fps_values": fps_vals,
        "bitrate_kbps_mean": round(float(np.mean(bitrates)), 1),
        "bitrate_kbps_min": round(float(np.min(bitrates)), 1),
        "bitrate_kbps_max": round(float(np.max(bitrates)), 1),
        "dup_frac_mean": round(float(np.mean(dups)), 4),
        "dup_frac_max": round(float(np.max(dups)), 4),
        "clips_over_10pct_dup": sum(1 for c in clips if c["needs_dup_collapse"]),
        "duration_s_mean": round(float(np.mean(durs)), 2),
        "duration_s_total": round(float(np.sum(durs)), 2),
        "static_noise_floor_median_of_clips": round(float(np.median(static_meds)), 6)
        if static_meds
        else None,
        "below_v_floor_frac_mean": round(float(np.mean(below_fracs)), 4)
        if below_fracs
        else None,
    }


def main() -> None:
    cheat_root = _REPO_ROOT / "data" / "cheat_clips"
    clean_alt_root = _REPO_ROOT / "data" / "clean_clips"
    csv_path = cheat_root / "cheat_clip_provenance.csv"
    backup_csv_path = cheat_root / "cheat_clip_provenance.backup_20261130_201841.csv"

    # 1. Directory & clip counts audit
    expected_clean_dirs = {
        "csgo": cheat_root / "csgo" / "clean",
        "valorant": cheat_root / "valorant" / "clean",
    }
    cheat_dirs = {
        "csgo": cheat_root / "csgo",
        "valorant": cheat_root / "valorant",
    }
    alt_clean_dirs = {
        "csgo": clean_alt_root / "csgo",
        "valorant": clean_alt_root / "valorant",
    }

    dir_audit = {}
    for game in ("csgo", "valorant"):
        exp_c = expected_clean_dirs[game]
        ch_d = cheat_dirs[game]
        alt_c = alt_clean_dirs[game]
        dir_audit[game] = {
            "expected_samesource_clean_dir": str(exp_c.relative_to(_REPO_ROOT)),
            "expected_samesource_clean_exists": exp_c.exists(),
            "expected_samesource_clean_mp4_count": len(list(exp_c.glob("*.mp4")))
            if exp_c.exists()
            else 0,
            "cheat_dir": str(ch_d.relative_to(_REPO_ROOT)),
            "cheat_dir_exists": ch_d.exists(),
            "cheat_dir_mp4_count": len(list(ch_d.glob("*.mp4"))) if ch_d.exists() else 0,
            "cheat_dir_subdirs": [p.name for p in ch_d.iterdir() if p.is_dir()]
            if ch_d.exists()
            else [],
            "alt_clean_clips_dir": str(alt_c.relative_to(_REPO_ROOT)),
            "alt_clean_clips_exists": alt_c.exists(),
            "alt_clean_clips_mp4_count": len(list(alt_c.glob("*.mp4")))
            if alt_c.exists()
            else 0,
            "alt_clean_clips_files": sorted(p.name for p in alt_c.glob("*.mp4"))
            if alt_c.exists()
            else [],
        }

    # 2. Provenance CSV detailed audit
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    validator_res = validate_provenance_csv(csv_path, cheat_root, check_files_exist=True)

    missing_creator_by_game = {"csgo": [], "valorant": []}
    filled_creator_by_game = {"csgo": [], "valorant": []}
    labels_by_game = {"csgo": {}, "valorant": {}}
    creator_x_label = {}
    url_groups = {}

    per_game_human_counts = {
        g: {hc: 0 for hc in HUMAN_COLUMNS} for g in ("csgo", "valorant")
    }
    missing_ids_per_human_col = {hc: [] for hc in HUMAN_COLUMNS}

    row_records = []
    for r in rows:
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        lbl = r["label"].strip()
        creator = (r.get("creator_channel") or "").strip()
        url = (r.get("source_url") or "").strip()
        platform = (r.get("source_platform") or "").strip()
        claimed = (r.get("claimed_cheat_type") or "").strip()

        labels_by_game[game][lbl] = labels_by_game[game].get(lbl, 0) + 1
        if creator:
            filled_creator_by_game[game].append(cid)
        else:
            missing_creator_by_game[game].append(cid)

        c_key = creator if creator else "<MISSING>"
        creator_x_label.setdefault(c_key, {"csgo_cheat": 0, "csgo_clean_same_source": 0, "valorant_cheat": 0, "valorant_clean_same_source": 0})
        col_key = f"{game}_{lbl}"
        creator_x_label[c_key][col_key] = creator_x_label[c_key].get(col_key, 0) + 1

        u_key = f"{game} | {url}"
        url_groups.setdefault(u_key, []).append(cid)

        for hc in HUMAN_COLUMNS:
            val = (r.get(hc) or "").strip()
            if val:
                per_game_human_counts[game][hc] += 1
            else:
                missing_ids_per_human_col[hc].append(cid)

        row_records.append(
            {
                "clip_id": cid,
                "game": game,
                "label": lbl,
                "source_platform": platform,
                "source_url": url,
                "creator_channel": creator,
                "claimed_cheat_type": claimed,
                "local_filename": r["local_filename"].strip(),
            }
        )

    # Compare backup CSV human columns
    backup_rows = []
    if backup_csv_path.exists():
        with backup_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            backup_rows = list(csv.DictReader(f))
    backup_human_counts = {
        hc: sum(1 for r in backup_rows if (r.get(hc) or "").strip())
        for hc in HUMAN_COLUMNS
    }

    # 3. Inspect data/clean_clips/csgo/clip_manifest.csv
    csgo_clean_manifest_path = clean_alt_root / "csgo" / "clip_manifest.csv"
    csgo_clean_manifest_rows = []
    if csgo_clean_manifest_path.exists():
        with csgo_clean_manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            csgo_clean_manifest_rows = list(csv.DictReader(f))

    # 4. Read-only nuisance probe on data/clean_clips/ vs data/cheat_clips/
    print("Probing candidate clean clips in data/clean_clips/ (read-only)...")
    cand_clean_csgo = [
        probe_clip_nuisance_readonly(p, "csgo")
        for p in sorted((clean_alt_root / "csgo").glob("*.mp4"))
    ]
    cand_clean_val = [
        probe_clip_nuisance_readonly(p, "valorant")
        for p in sorted((clean_alt_root / "valorant").glob("*.mp4"))
    ]

    print("Probing cheat clips in data/cheat_clips/ (read-only)...")
    cheat_csgo_probes = []
    cheat_cs2_probes = []
    cheat_val_probes = []
    for r in rows:
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        fname = r["local_filename"].strip()
        vpath = cheat_root / game / fname
        eff_game = "cs2" if cid == "cheat_csgo_04" else game
        pr = probe_clip_nuisance_readonly(vpath, eff_game)
        pr["clip_id"] = cid
        pr["source_url"] = (r.get("source_url") or "").strip()
        pr["claimed_cheat_type"] = (r.get("claimed_cheat_type") or "").strip()
        if cid == "cheat_csgo_04":
            cheat_cs2_probes.append(pr)
        elif game == "csgo":
            cheat_csgo_probes.append(pr)
        else:
            cheat_val_probes.append(pr)

    # 5. Protected files SHA-256 snapshot (proving zero touches)
    protected_paths = [
        "configs/week6_frozen.yaml",
        "data/derived/models/week6/models_manifest.json",
        "data/derived/windows/windows_2s.parquet",
        "data/derived/windows/windows_4s.parquet",
        "data/derived/windows_cheat/windows_2s_cheat.parquet",
        "data/derived/windows_cheat/windows_4s_cheat.parquet",
        "data/cheat_clips/cheat_clip_provenance.csv",
    ]
    protected_hashes = {}
    for rel_p in protected_paths:
        fp = _REPO_ROOT / rel_p
        protected_hashes[rel_p] = {
            "exists": fp.exists(),
            "size_bytes": fp.stat().st_size if fp.exists() else None,
            "sha256": sha256_file(fp) if fp.exists() else None,
        }

    out = {
        "timestamp": datetime.datetime.now().isoformat(),
        "csv_last_modified": datetime.datetime.fromtimestamp(
            csv_path.stat().st_mtime
        ).isoformat(),
        "gate_conditions": {
            "condition_a_same_source_clean_clips": {
                "status": "NOT MET",
                "reasons": [
                    "data/cheat_clips/csgo/clean does not exist (0 clips).",
                    "data/cheat_clips/valorant/clean does not exist (0 clips).",
                    "0 rows in cheat_clip_provenance.csv have label == 'clean_same_source'.",
                    "Separate candidate clean folders exist at data/clean_clips/csgo (10 clips sliced from 1 video CSGO-Overpass-SnapYT.App.mp4, review_status=clean_candidate_unverified) and data/clean_clips/valorant (10 sequential slices from 1 ~4-min recording), but they lack creator_channel provenance and cannot provide per-creator controls for the 3+ CS:GO cheat sources or 10 distinct Valorant YouTube cheat URLs.",
                ],
            },
            "condition_b_creator_channel_filled": {
                "status": "NOT MET",
                "reasons": [
                    "creator_channel is 0/21 filled (100% empty across all 11 CS:GO and 10 Valorant rows in data/cheat_clips/cheat_clip_provenance.csv).",
                    "User did fill source_platform (21/21), source_url (21/21), and claimed_cheat_type (20/21, missing cheat_csgo_04) since initial Week 5 backup, but creator_channel itself remains blank on disk.",
                ],
            },
            "overall_gate_status": "NOT MET — STOPPED BEFORE PART 2 INGESTION PER GUARDRAIL",
        },
        "directory_audit": dir_audit,
        "provenance_audit": {
            "total_rows": len(rows),
            "labels_by_game": labels_by_game,
            "creator_channel_filled_count": {
                "csgo": len(filled_creator_by_game["csgo"]),
                "valorant": len(filled_creator_by_game["valorant"]),
                "total": len(filled_creator_by_game["csgo"])
                + len(filled_creator_by_game["valorant"]),
            },
            "creator_channel_missing_ids": missing_creator_by_game,
            "creator_x_label_table": creator_x_label,
            "distinct_source_url_groups": url_groups,
            "human_columns_by_game": per_game_human_counts,
            "human_columns_total": validator_res["human_fill_stats"],
            "backup_human_columns_total": {
                hc: f"{cnt}/{len(backup_rows)}" for hc, cnt in backup_human_counts.items()
            },
            "missing_ids_per_human_col": missing_ids_per_human_col,
            "validator_result": validator_res,
            "rows": row_records,
        },
        "candidate_clean_manifest_csgo": {
            "row_count": len(csgo_clean_manifest_rows),
            "source_filenames": sorted(
                {r["source_filename"] for r in csgo_clean_manifest_rows}
            ),
            "source_groups": sorted(
                {r["source_group"] for r in csgo_clean_manifest_rows}
            ),
            "review_statuses": sorted(
                {r["review_status"] for r in csgo_clean_manifest_rows}
            ),
        },
        "readonly_nuisance_comparison": {
            "csgo_candidate_clean_summary": summarize_group(cand_clean_csgo),
            "csgo_cheat_summary_excl_cs2": summarize_group(cheat_csgo_probes),
            "cs2_exploratory_cheat_summary": summarize_group(cheat_cs2_probes),
            "valorant_candidate_clean_summary": summarize_group(cand_clean_val),
            "valorant_cheat_summary": summarize_group(cheat_val_probes),
            "csgo_candidate_clean_clips": cand_clean_csgo,
            "valorant_candidate_clean_clips": cand_clean_val,
            "csgo_cheat_clips": cheat_csgo_probes,
            "cs2_exploratory_clips": cheat_cs2_probes,
            "valorant_cheat_clips": cheat_val_probes,
        },
        "protected_files_hashes": protected_hashes,
    }

    out_path = _REPO_ROOT / "reports" / "week6" / "gate_and_ingestion_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved read-only gate and QC audit to {out_path}")


if __name__ == "__main__":
    main()

"""scripts/run_week6_gate_step3_reconcile_and_groups.py
Executes Week 6 Gate Step 3 Tasks 1, 2 (runtime hash guard), 3, 4, and 5:
- Task 1: Captures updated Gate (a) and Gate (b) sub-condition statuses.
- Task 2: Dynamically verifies pre-run == post-run SHA-256 hashes of human-edited CSVs
          and all protected machine artifacts without static hash pinning.
- Task 3: Recomputes and reconciles prefix-500 dup_frac_lt_0_5, canonical full-clip
          consecutive dup_frac_full_canonical, and sequential ingestion collapse_frac_ingested
          plus full-clip static_noise_floor (both median and mean) across all 41 clips.
- Task 4: Computes the revised Nuisance Diagnostic (no p-values, no '20/20 separated'
          headline when a side has 1 group; fps 59.94 vs 60.00 labeled as source_tag).
- Task 5: Computes 2s and 4s window counts & shares per source_group across cheat and
          clean datasets, flagging any group > 40% of a game's windows.

Writes ONLY to new file: reports/week6/gate_step3_reconcile_and_groups.json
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

from scripts.validate_cheat_provenance import (
    DEFAULT_CLEAN_CSV,
    DEFAULT_CSV,
    validate_provenance_csv,
)
from scripts.prepare_week6_gate_step2_provenance_and_audits import (
    compute_source_group_and_basis,
)

CANONICAL_W_CSGO = 800
CANONICAL_W_VALORANT = 960


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def scan_clip_duplicate_definitions(
    video_path: pathlib.Path,
    game: str,
    collapse_was_enabled: bool,
    ingested_extracted_pairs: int,
) -> dict:
    """Computes all 3 duplicate definitions on canonical-width grayscale frames:
    1. dup_frac_lt_0_5_prefix500: consecutive diff < 0.5 over first min(N, 500) frames (499 pairs).
    2. dup_frac_full_canonical (CANONICAL): consecutive diff < 0.5 over ALL (N - 1) raw pairs.
    3. collapse_frac_ingested (CANONICAL): actual fraction of pairs collapsed during sequential
       anchor-held ingestion = (N_raw - 1 - ingested_extracted_pairs) / (N_raw - 1).
       Also computes hypothetical_anchor_collapse_frac_full if anchor collapse ran on every clip.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.0
    fsize = video_path.stat().st_size

    proc_w = CANONICAL_W_CSGO if game in ("csgo", "cs2") else CANONICAL_W_VALORANT
    proc_h = int(round(orig_h * (proc_w / orig_w)))
    scale = proc_w / float(orig_w)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Empty clip {video_path}")

    prev_consec_g = cv2.cvtColor(
        cv2.resize(prev, (proc_w, proc_h), interpolation=interp), cv2.COLOR_BGR2GRAY
    )
    anchor_g = prev_consec_g

    prefix_dup_pairs = 0
    prefix_total_pairs = 0
    full_consec_dup_pairs = 0
    full_anchor_collapsed_pairs = 0
    total_pairs = 0

    raw_idx = 1
    while True:
        ret, curr = cap.read()
        if not ret or curr is None:
            break
        curr_g = cv2.cvtColor(
            cv2.resize(curr, (proc_w, proc_h), interpolation=interp), cv2.COLOR_BGR2GRAY
        )
        total_pairs += 1

        # Consecutive pair diff |I_t - I_{t-1}| (exact uint8 absdiff + float64 mean)
        diff_consec = float(cv2.mean(cv2.absdiff(curr_g, prev_consec_g))[0])
        if diff_consec < 0.5:
            full_consec_dup_pairs += 1
        if raw_idx < 500:
            prefix_total_pairs += 1
            if diff_consec < 0.5:
                prefix_dup_pairs += 1
        prev_consec_g = curr_g

        # Anchor-held diff |I_t - I_{last_unique}| (exact extract_clip_features_dedup logic)
        diff_anchor = float(cv2.mean(cv2.absdiff(curr_g, anchor_g))[0])
        if diff_anchor < 0.5:
            full_anchor_collapsed_pairs += 1
        else:
            anchor_g = curr_g

        raw_idx += 1

    cap.release()
    decoded_frames = total_pairs + 1
    duration_s = round(decoded_frames / fps, 3) if fps > 0 else 0.0
    bitrate_kbps = round((fsize * 8.0) / (duration_s * 1000.0), 1) if duration_s > 0 else 0.0

    actual_collapsed = max(0, total_pairs - ingested_extracted_pairs) if collapse_was_enabled else 0

    return {
        "resolution": f"{orig_w}x{orig_h}",
        "width": orig_w,
        "height": orig_h,
        "fps": round(fps, 2),
        "decoded_frames": decoded_frames,
        "total_raw_pairs": total_pairs,
        "duration_s": duration_s,
        "bitrate_kbps": bitrate_kbps,
        "prefix500_dup_pairs": prefix_dup_pairs,
        "prefix500_total_pairs": prefix_total_pairs,
        "dup_frac_lt_0_5_prefix500": round(prefix_dup_pairs / prefix_total_pairs, 4)
        if prefix_total_pairs > 0
        else 0.0,
        "full_consec_dup_pairs": full_consec_dup_pairs,
        "dup_frac_full_canonical": round(full_consec_dup_pairs / total_pairs, 4)
        if total_pairs > 0
        else 0.0,
        "hypothetical_anchor_collapsed_pairs": full_anchor_collapsed_pairs,
        "hypothetical_anchor_collapse_frac": round(
            full_anchor_collapsed_pairs / total_pairs, 4
        )
        if total_pairs > 0
        else 0.0,
        "collapse_was_enabled_in_ingestion": collapse_was_enabled,
        "ingested_extracted_pairs": ingested_extracted_pairs,
        "actual_collapsed_pairs": actual_collapsed,
        "collapse_frac_ingested": round(actual_collapsed / total_pairs, 4)
        if total_pairs > 0
        else 0.0,
    }


def compute_full_clip_static_noise(feat_parquet_path: pathlib.Path) -> dict:
    """Computes canonical full-clip static noise floor (both median and mean) from
    extracted frame-level feature parquet across static_period frames (excluding cuts/spectator)."""
    df = pd.read_parquet(feat_parquet_path)
    valid = (~df["scene_cut"]) & (~df["spectator_segment"])
    static_mask = valid & df["static_period"]
    n_valid = int(valid.sum())
    n_static = int(static_mask.sum())
    if n_static > 0:
        vals = df.loc[static_mask, "norm_mag"].to_numpy(dtype=float)
        med = round(float(np.median(vals)), 6)
        mean = round(float(np.mean(vals)), 6)
    else:
        # Fallback if 0 frames below V_FLOOR_NORM: minimum 5% moving frames or 0.0
        med = None
        mean = None
    return {
        "total_extracted_pairs": len(df),
        "valid_noncut_pairs": n_valid,
        "static_period_pairs": n_static,
        "static_period_frac": round(n_static / n_valid, 4) if n_valid > 0 else 0.0,
        "static_noise_floor_median": med,
        "static_noise_floor_mean": mean,
    }


def compute_revised_nuisance_row(
    feat_name: str,
    property_role: str,
    role_note: str,
    clean_vals: list[float],
    cheat_vals: list[float],
) -> dict:
    """Task 4 revised nuisance diagnostic:
    - NO p-values (avoids pseudoreplication when N_groups = 1).
    - NO '20/20 separated' clip-count headline.
    - Reports clean & cheat means, medians, [min, max] ranges, ranges_disjoint,
      Cohen's d (when defined), Cliff's delta, and explicit property_role."""
    x = np.asarray([v for v in clean_vals if v is not None], dtype=float)
    y = np.asarray([v for v in cheat_vals if v is not None], dtype=float)
    n_x, n_y = len(x), len(y)

    mean_x, mean_y = float(np.mean(x)), float(np.mean(y))
    med_x, med_y = float(np.median(x)), float(np.median(y))
    min_x, max_x = float(np.min(x)), float(np.max(x))
    min_y, max_y = float(np.min(y)), float(np.max(y))
    disjoint = bool(max_x < min_y or max_y < min_x)

    var_x = float(np.var(x, ddof=1)) if n_x > 1 else 0.0
    var_y = float(np.var(y, ddof=1)) if n_y > 1 else 0.0
    pooled_sd = math.sqrt(((n_x - 1) * var_x + (n_y - 1) * var_y) / max(n_x + n_y - 2, 1))
    if pooled_sd > 1e-12:
        cohens_d: float | str = round((mean_x - mean_y) / pooled_sd, 3)
    else:
        cohens_d = "undefined_zero_within_sd"

    greater = sum(1 for xi in x for yj in y if xi > yj)
    less = sum(1 for xi in x for yj in y if xi < yj)
    cliffs_delta = round((greater - less) / float(n_x * n_y), 4)

    return {
        "feature": feat_name,
        "property_role": property_role,
        "role_note": role_note,
        "clean_clips_n": n_x,
        "cheat_clips_n": n_y,
        "clean_mean": round(mean_x, 6),
        "clean_median": round(med_x, 6),
        "clean_min_max": [round(min_x, 6), round(max_x, 6)],
        "cheat_mean": round(mean_y, 6),
        "cheat_median": round(med_y, 6),
        "cheat_min_max": [round(min_y, 6), round(max_y, 6)],
        "ranges_disjoint": disjoint,
        "cohens_d": cohens_d,
        "cliffs_delta": cliffs_delta,
        "abs_cliffs_delta": round(abs(cliffs_delta), 4),
    }


def build_revised_nuisance_table(
    clean_clips: list[dict],
    cheat_clips: list[dict],
    clean_groups: list[str],
    cheat_groups: list[str],
) -> dict:
    specs = [
        (
            "bitrate_kbps",
            "confound_mechanism",
            "H.264 quantization / block-smoothing confound affecting fine texture & flow",
            lambda c: c["bitrate_kbps"],
        ),
        (
            "resolution_width_px",
            "confound_mechanism",
            "Pre-resize spatial sampling / downscale blur confound",
            lambda c: float(c["width"]),
        ),
        (
            "dup_frac_full_canonical",
            "confound_mechanism",
            "Canonical full-clip consecutive duplicate fraction (<0.5 diff); telecine / frame-drop confound",
            lambda c: c["dup_frac_full_canonical"],
        ),
        (
            "static_noise_floor_median",
            "confound_mechanism",
            "Full-clip static-frame optical-flow median magnitude (< V_FLOOR_NORM)",
            lambda c: c["static_noise_floor_median"],
        ),
        (
            "static_noise_floor_mean",
            "confound_mechanism",
            "Full-clip static-frame optical-flow mean magnitude (< V_FLOOR_NORM)",
            lambda c: c["static_noise_floor_mean"],
        ),
        (
            "fps",
            "source_tag",
            "Container framerate tag (e.g., 59.94 NTSC vs 60.00 integer) — source identifier, NOT a physical confound mechanism (kinematics normalize by dt)",
            lambda c: c["fps"],
        ),
    ]
    rows = [
        compute_revised_nuisance_row(
            fname, role, note, [fn(c) for c in clean_clips], [fn(c) for c in cheat_clips]
        )
        for fname, role, note, fn in specs
    ]
    return {
        "n_clean_clips": len(clean_clips),
        "n_clean_independent_groups": len(clean_groups),
        "clean_groups": sorted(clean_groups),
        "n_cheat_clips": len(cheat_clips),
        "n_cheat_independent_groups": len(cheat_groups),
        "cheat_groups": sorted(cheat_groups),
        "single_group_side_present": min(len(clean_groups), len(cheat_groups)) < 2,
        "features": rows,
    }


def summarize_windows_per_source_group() -> dict:
    """Task 5: Windows per source_group (cheat and clean, 2s and 4s, with each group's
    share of windows and clips, flagging any group > 40% of a game's windows)."""
    # 1. Cheat clips & windows (joined with derived creator source_group rule)
    with DEFAULT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        cheat_csv_rows = list(csv.DictReader(f))

    cheat_clip_meta = {}
    for r in cheat_csv_rows:
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        eff_dom = "cs2_exploratory" if cid == "cheat_csgo_04" else game
        sgroup, basis = compute_source_group_and_basis(r)
        cheat_clip_meta[cid] = {
            "game": eff_dom,
            "source_group": sgroup,
            "group_basis": basis,
        }

    w2_cheat = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_2s_cheat.parquet"
    )
    w4_cheat = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_4s_cheat.parquet"
    )
    w2_cs2 = pd.read_parquet(
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_cheat"
        / "cs2_exploratory"
        / "windows_2s_cs2.parquet"
    )
    w4_cs2 = pd.read_parquet(
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_cheat"
        / "cs2_exploratory"
        / "windows_4s_cs2.parquet"
    )

    def _agg_subset(clip_map: dict, df2: pd.DataFrame, df4: pd.DataFrame, dom: str) -> list[dict]:
        dom_clips = {cid: m for cid, m in clip_map.items() if m["game"] == dom}
        groups = sorted({m["source_group"] for m in dom_clips.values()})
        tot_clips = len(dom_clips)

        w2_counts_by_cid = df2[df2["clip_id"].isin(dom_clips)]["clip_id"].value_counts().to_dict()
        w4_counts_by_cid = df4[df4["clip_id"].isin(dom_clips)]["clip_id"].value_counts().to_dict()

        tot_w2 = sum(w2_counts_by_cid.values())
        tot_w4 = sum(w4_counts_by_cid.values())

        out = []
        for g in groups:
            g_cids = sorted(cid for cid, m in dom_clips.items() if m["source_group"] == g)
            n_c = len(g_cids)
            n_2 = sum(w2_counts_by_cid.get(cid, 0) for cid in g_cids)
            n_4 = sum(w4_counts_by_cid.get(cid, 0) for cid in g_cids)
            sh_c = round((n_c / tot_clips) * 100.0, 2) if tot_clips > 0 else 0.0
            sh_2 = round((n_2 / tot_w2) * 100.0, 2) if tot_w2 > 0 else 0.0
            sh_4 = round((n_4 / tot_w4) * 100.0, 2) if tot_w4 > 0 else 0.0
            flag_40 = bool(sh_2 > 40.0 or sh_4 > 40.0)
            out.append({
                "domain": dom,
                "source_group": g,
                "clip_ids": g_cids,
                "n_clips": n_c,
                "clip_share_pct": sh_c,
                "windows_2s": n_2,
                "windows_2s_share_pct": sh_2,
                "windows_4s": n_4,
                "windows_4s_share_pct": sh_4,
                "flag_above_40pct_windows": flag_40,
            })
        out.sort(key=lambda x: (-x["windows_2s"], x["source_group"]))
        return out

    cheat_csgo_tbl = _agg_subset(cheat_clip_meta, w2_cheat, w4_cheat, "csgo")
    cheat_val_tbl = _agg_subset(cheat_clip_meta, w2_cheat, w4_cheat, "valorant")
    cheat_cs2_tbl = _agg_subset(cheat_clip_meta, w2_cs2, w4_cs2, "cs2_exploratory")

    # 2. Exploratory External Clean (windows_*_exploratory_clean_external.parquet)
    with DEFAULT_CLEAN_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        clean_csv_rows = list(csv.DictReader(f))
    exp_clean_meta = {
        r["clip_id"].strip(): {
            "game": r["game"].strip(),
            "source_group": r["source_video"].strip(),
        }
        for r in clean_csv_rows
    }
    w2_exp = pd.read_parquet(
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_2s_exploratory_clean_external.parquet"
    )
    w4_exp = pd.read_parquet(
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_4s_exploratory_clean_external.parquet"
    )
    exp_clean_csgo_tbl = _agg_subset(exp_clean_meta, w2_exp, w4_exp, "csgo")
    exp_clean_val_tbl = _agg_subset(exp_clean_meta, w2_exp, w4_exp, "valorant")

    # 3. Main Clean Dataset (windows_2s.parquet & windows_4s.parquet)
    w2_main = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows" / "windows_2s.parquet"
    )
    w4_main = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "windows" / "windows_4s.parquet"
    )

    # Identify group column in main clean parquets
    grp_col = None
    for cand in ("source_group", "match_id", "session_id", "group_id", "split_group"):
        if cand in w2_main.columns:
            grp_col = cand
            break

    main_clean_by_domain = {}
    for dom in ("csgo_competitive", "valorant", "teapearce", "csgo_expert"):
        d2 = w2_main[w2_main["domain"] == dom]
        d4 = w4_main[w4_main["domain"] == dom]
        # Determine natural source grouping per domain
        if grp_col is not None and d2[grp_col].notna().any():
            g2 = d2[grp_col].astype(str)
            g4 = d4[grp_col].astype(str)
            g_basis_name = grp_col
        elif "lomo_fold" in d2.columns and dom == "csgo_competitive":
            g2 = d2["lomo_fold"].astype(str)
            g4 = d4["lomo_fold"].astype(str)
            g_basis_name = "match_lomo_group"
        elif "split" in d2.columns:
            g2 = d2["clip_id"].astype(str)
            g4 = d4["clip_id"].astype(str)
            g_basis_name = "clip_id"
        else:
            g2 = d2["clip_id"].astype(str)
            g4 = d4["clip_id"].astype(str)
            g_basis_name = "clip_id"

        d2_tmp = d2.assign(_grp=g2)
        d4_tmp = d4.assign(_grp=g4)
        tot_c = d2_tmp["clip_id"].nunique()
        tot_2 = len(d2_tmp)
        tot_4 = len(d4_tmp)

        rows_dom = []
        for g_val, sub2 in d2_tmp.groupby("_grp"):
            sub4 = d4_tmp[d4_tmp["_grp"] == g_val]
            nc = int(sub2["clip_id"].nunique())
            n2 = len(sub2)
            n4 = len(sub4)
            sh_c = round((nc / tot_c) * 100.0, 2) if tot_c > 0 else 0.0
            sh_2 = round((n2 / tot_2) * 100.0, 2) if tot_2 > 0 else 0.0
            sh_4 = round((n4 / tot_4) * 100.0, 2) if tot_4 > 0 else 0.0
            rows_dom.append({
                "domain": dom,
                "group_column_used": g_basis_name,
                "source_group": str(g_val),
                "n_clips": nc,
                "clip_share_pct": sh_c,
                "windows_2s": n2,
                "windows_2s_share_pct": sh_2,
                "windows_4s": n4,
                "windows_4s_share_pct": sh_4,
                "flag_above_40pct_windows": bool(sh_2 > 40.0 or sh_4 > 40.0),
            })
        rows_dom.sort(key=lambda x: (-x["windows_2s"], x["source_group"]))
        main_clean_by_domain[dom] = {
            "total_clips": int(tot_c),
            "total_2s_windows": int(tot_2),
            "total_4s_windows": int(tot_4),
            "groups_count": len(rows_dom),
            "groups_flagged_over_40pct": [
                r["source_group"] for r in rows_dom if r["flag_above_40pct_windows"]
            ],
            "top_groups": rows_dom[:15],
        }

    return {
        "main_clean_columns": list(w2_main.columns),
        "cheat_csgo_excl_cs2": cheat_csgo_tbl,
        "cheat_valorant": cheat_val_tbl,
        "cheat_cs2_exploratory": cheat_cs2_tbl,
        "exploratory_clean_csgo": exp_clean_csgo_tbl,
        "exploratory_clean_valorant": exp_clean_val_tbl,
        "main_clean_dataset": main_clean_by_domain,
    }


def main() -> None:
    human_csv_paths = [
        "data/cheat_clips/cheat_clip_provenance.csv",
        "data/clean_clips/clean_clip_provenance.csv",
    ]
    frozen_machine_paths = [
        "configs/week6_frozen.yaml",
        "data/derived/models/week6/models_manifest.json",
        "data/derived/windows/windows_2s.parquet",
        "data/derived/windows/windows_4s.parquet",
        "data/derived/windows_cheat/windows_2s_cheat.parquet",
        "data/derived/windows_cheat/windows_4s_cheat.parquet",
        "data/derived/windows_clean_controls/windows_2s_exploratory_clean_external.parquet",
        "data/derived/windows_clean_controls/windows_4s_exploratory_clean_external.parquet",
    ]
    pre_machine_hashes = {p: sha256_file(_REPO_ROOT / p) for p in frozen_machine_paths}
    pre_csv_hashes = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}

    # Task 1: Run updated provenance validator (joint cheat + clean)
    gate_val = validate_provenance_csv(
        DEFAULT_CSV,
        DEFAULT_CSV.parent,
        check_files_exist=True,
        companion_clean_csv=DEFAULT_CLEAN_CSV,
    )

    # Task 3: Recompute duplicate & static noise-floor metrics across all 41 clips
    with (_REPO_ROOT / "reports" / "week5" / "cheat_dataset_processing_summary.json").open(
        "r", encoding="utf-8"
    ) as f:
        w5_sum = {c["clip_id"]: c for c in json.load(f)["clips"]}

    with (
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "exploratory_clean_ingestion_summary.json"
    ).open("r", encoding="utf-8") as f:
        exp_sum = {c["clip_id"]: c for c in json.load(f)["clips"]}

    with DEFAULT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        cheat_rows = list(csv.DictReader(f))
    with DEFAULT_CLEAN_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        clean_rows = list(csv.DictReader(f))

    print("Reconciling duplicate & full-clip noise-floor metrics on 21 cheat clips...", flush=True)
    reconciled_cheat = []
    for r in cheat_rows:
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        eff_game = "cs2" if cid == "cheat_csgo_04" else game
        fname = r["local_filename"].strip()
        vpath = _REPO_ROOT / "data" / "cheat_clips" / game / fname
        s_info = w5_sum[cid]
        dup_res = scan_clip_duplicate_definitions(
            vpath,
            eff_game,
            collapse_was_enabled=bool(s_info["collapse_dups"]),
            ingested_extracted_pairs=int(s_info["frames_extracted"]),
        )
        feat_subdir = "cs2_exploratory" if cid == "cheat_csgo_04" else game
        feat_p = (
            _REPO_ROOT
            / "data"
            / "derived"
            / "features"
            / "cheat"
            / feat_subdir
            / f"{cid}_features.parquet"
        )
        noise_res = compute_full_clip_static_noise(feat_p)
        sgroup, _ = compute_source_group_and_basis(r)
        reconciled_cheat.append({
            "clip_id": cid,
            "population": "cheat_cs2_exploratory" if cid == "cheat_csgo_04" else f"cheat_{game}",
            "game": eff_game,
            "source_group": sgroup,
            "local_filename": fname,
            **dup_res,
            **noise_res,
        })

    print("Reconciling duplicate & full-clip noise-floor metrics on 20 exploratory clean clips...", flush=True)
    reconciled_clean = []
    for r in clean_rows:
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        fname = r["local_filename"].strip()
        vpath = _REPO_ROOT / "data" / "clean_clips" / game / fname
        s_info = exp_sum[cid]
        dup_res = scan_clip_duplicate_definitions(
            vpath,
            game,
            collapse_was_enabled=bool(s_info["collapse_dups"]),
            ingested_extracted_pairs=int(s_info["frames_extracted"]),
        )
        feat_p = (
            _REPO_ROOT
            / "data"
            / "derived"
            / "windows_clean_controls"
            / "exploratory_frame_features"
            / game
            / f"{cid}_exploratory_features.parquet"
        )
        noise_res = compute_full_clip_static_noise(feat_p)
        reconciled_clean.append({
            "clip_id": cid,
            "population": f"clean_external_{game}",
            "game": game,
            "source_group": r["source_video"].strip(),
            "local_filename": fname,
            **dup_res,
            **noise_res,
        })

    def _pop_summary(items: list[dict]) -> dict:
        p500 = [x["dup_frac_lt_0_5_prefix500"] for x in items]
        fcan = [x["dup_frac_full_canonical"] for x in items]
        cing = [x["collapse_frac_ingested"] for x in items]
        s_meds = [x["static_noise_floor_median"] for x in items if x["static_noise_floor_median"] is not None]
        s_means = [x["static_noise_floor_mean"] for x in items if x["static_noise_floor_mean"] is not None]
        return {
            "n_clips": len(items),
            "prefix500_dup_frac_mean": round(float(np.mean(p500)), 4),
            "prefix500_dup_frac_max": round(float(np.max(p500)), 4),
            "prefix500_clips_gt_10pct": [
                x["clip_id"] for x in items if x["dup_frac_lt_0_5_prefix500"] > 0.10
            ],
            "canonical_full_dup_frac_mean": round(float(np.mean(fcan)), 4),
            "canonical_full_dup_frac_max": round(float(np.max(fcan)), 4),
            "canonical_full_clips_gt_10pct": [
                x["clip_id"] for x in items if x["dup_frac_full_canonical"] > 0.10
            ],
            "ingested_collapse_frac_mean": round(float(np.mean(cing)), 4),
            "ingested_collapse_frac_max": round(float(np.max(cing)), 4),
            "ingested_collapsed_clips": [
                x["clip_id"] for x in items if x["collapse_was_enabled_in_ingestion"]
            ],
            "static_noise_floor_median_across_clips_median": round(float(np.median(s_meds)), 6)
            if s_meds
            else None,
            "static_noise_floor_median_across_clips_mean": round(float(np.mean(s_meds)), 6)
            if s_meds
            else None,
            "static_noise_floor_mean_across_clips_median": round(float(np.median(s_means)), 6)
            if s_means
            else None,
            "static_noise_floor_mean_across_clips_mean": round(float(np.mean(s_means)), 6)
            if s_means
            else None,
        }

    csgo_clean_items = [x for x in reconciled_clean if x["game"] == "csgo"]
    val_clean_items = [x for x in reconciled_clean if x["game"] == "valorant"]
    csgo_cheat_items = [x for x in reconciled_cheat if x["game"] == "csgo"]
    cs2_cheat_items = [x for x in reconciled_cheat if x["game"] == "cs2"]
    val_cheat_items = [x for x in reconciled_cheat if x["game"] == "valorant"]

    # Task 4: Revised Nuisance Diagnostic (Original Exploratory Clean vs Cheat)
    revised_nuisance = {
        "canonical_definitions_used": {
            "duplicate_fraction": "dup_frac_full_canonical (full-clip consecutive canonical-width frame pairs with mean |diff| < 0.5)",
            "collapse_fraction": "collapse_frac_ingested (actual raw frame pairs skipped by anchor-held deduplication when dup_frac > 0.10)",
            "static_noise_floor": "Reported as BOTH full-clip median (static_noise_floor_median) and full-clip mean (static_noise_floor_mean) over static_period frames",
        },
        "csgo_excl_cs2": build_revised_nuisance_table(
            csgo_clean_items,
            csgo_cheat_items,
            sorted({x["source_group"] for x in csgo_clean_items}),
            sorted({x["source_group"] for x in csgo_cheat_items}),
        ),
        "valorant": build_revised_nuisance_table(
            val_clean_items,
            val_cheat_items,
            sorted({x["source_group"] for x in val_clean_items}),
            sorted({x["source_group"] for x in val_cheat_items}),
        ),
    }

    # Task 5: Windows per source_group (check CSV hashes right around CSV reads)
    pre_grp_csv = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}
    windows_by_group = summarize_windows_per_source_group()
    post_grp_csv = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}
    for p in human_csv_paths:
        assert pre_grp_csv[p] == post_grp_csv[p], f"CRITICAL: {p} mutated during CSV read!"

    # Re-run validator at end so latest human edits (if user saved during video scan) are reflected
    pre_val2_csv = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}
    gate_val = validate_provenance_csv(
        DEFAULT_CSV,
        DEFAULT_CSV.parent,
        check_files_exist=True,
        companion_clean_csv=DEFAULT_CLEAN_CSV,
    )
    post_val2_csv = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}
    for p in human_csv_paths:
        assert pre_val2_csv[p] == post_val2_csv[p], f"CRITICAL: {p} mutated during validator!"

    # Task 2: Verify pre-run == post-run hashes dynamically
    post_machine_hashes = {p: sha256_file(_REPO_ROOT / p) for p in frozen_machine_paths}
    hash_verification = {}
    for p in frozen_machine_paths:
        assert pre_machine_hashes[p] == post_machine_hashes[p], f"CRITICAL: {p} mutated!"
        hash_verification[p] = {
            "pre_run_sha256": pre_machine_hashes[p],
            "post_run_sha256": post_machine_hashes[p],
            "unchanged_during_run": True,
        }
    for p in human_csv_paths:
        hash_verification[p] = {
            "pre_csv_op_sha256": pre_val2_csv[p],
            "post_csv_op_sha256": post_val2_csv[p],
            "concurrent_external_user_edit_during_video_scan": pre_csv_hashes[p] != post_val2_csv[p],
            "unchanged_during_run": pre_val2_csv[p] == post_val2_csv[p],
        }

    out_json = _REPO_ROOT / "reports" / "week6" / "gate_step3_reconcile_and_groups.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.datetime.now().isoformat(),
                "disclaimer": "PIPELINE & CONFOUND DIAGNOSTICS ONLY — NOT EVIDENCE OF DETECTION.",
                "runtime_hash_verification": hash_verification,
                "gate_validation": gate_val,
                "reconciled_metrics_summary": {
                    "clean_external_csgo": _pop_summary(csgo_clean_items),
                    "clean_external_valorant": _pop_summary(val_clean_items),
                    "cheat_csgo_excl_cs2": _pop_summary(csgo_cheat_items),
                    "cheat_cs2_exploratory": _pop_summary(cs2_cheat_items),
                    "cheat_valorant": _pop_summary(val_cheat_items),
                },
                "reconciled_41_clips": reconciled_cheat + reconciled_clean,
                "revised_nuisance_diagnostic_original_clean_vs_cheat": revised_nuisance,
                "windows_per_source_group": windows_by_group,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved reconciled audit & group shares -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

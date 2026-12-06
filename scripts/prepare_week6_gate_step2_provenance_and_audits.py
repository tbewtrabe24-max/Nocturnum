"""scripts/prepare_week6_gate_step2_provenance_and_audits.py
Executes Week 6 Gate Step 2 non-video-heavy tasks strictly under guardrails:
1. Backs up human-edited data/cheat_clips/cheat_clip_provenance.csv and leaves it untouched.
2. Creates data/clean_clips/clean_clip_provenance.csv (20 candidate clean clips, label=clean_external).
3. Generates derived cheat source_group table (data/derived/windows_clean_controls/cheat_source_groups_derived.csv)
   with source_group = creator_channel if filled, else source_url, else clip_id, and group_basis column,
   verifying cheat_csgo_05..11 share a single source_group.
4. Audits full-clip canonical duplicate-frame fraction across the 20 candidate clean clips for exact
   >10% duplicate-collapse parity with Week 5.
5. Computes Nuisance Separability Diagnostic (confound size only — zero model training, zero AUROC/FPR/accuracy).
6. Computes read-only Label-Evidence Audit (listing empty label_evidence clips and flagging cheat_csgo_01,
   cheat_csgo_02, and cheat_csgo_04 as weak).
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import pathlib
import shutil
import sys
import cv2
import numpy as np
from scipy.stats import mannwhitneyu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.validate_cheat_provenance import (
    CLEAN_EXTERNAL_REQUIRED_COLUMNS,
    validate_provenance_csv,
)

CANONICAL_W_CSGO = 800
CANONICAL_W_VALORANT = 960


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_source_group_and_basis(row: dict) -> tuple[str, str]:
    """Rule: creator_channel if filled, else source_url, else clip_id."""
    creator = (row.get("creator_channel") or "").strip()
    url = (row.get("source_url") or "").strip()
    cid = (row.get("clip_id") or "").strip()
    if creator:
        return creator, "creator"
    if url:
        return url, "url_proxy"
    return cid, "clip"


def scan_full_clip_canonical_duplicates(video_path: pathlib.Path, game: str) -> dict:
    """Computes duplicate-pair fraction (mean |diff| < 0.5) across ALL frames of a clip
    at canonical width (800 px CS:GO, 960 px Valorant), matching process_cheat_clips_full.py."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = round(frame_count / fps, 3) if fps > 0 else 0.0
    fsize = video_path.stat().st_size
    bitrate_kbps = round((fsize * 8.0) / (duration_s * 1000.0), 1) if duration_s > 0 else 0.0

    proc_w = CANONICAL_W_CSGO if game == "csgo" else CANONICAL_W_VALORANT
    proc_h = int(round(orig_h * (proc_w / orig_w)))
    scale = proc_w / float(orig_w)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Empty clip {video_path}")
    prev_g = cv2.cvtColor(cv2.resize(prev, (proc_w, proc_h), interpolation=interp), cv2.COLOR_BGR2GRAY)

    dup_pairs = 0
    total_pairs = 0
    while True:
        ret, curr = cap.read()
        if not ret or curr is None:
            break
        curr_g = cv2.cvtColor(cv2.resize(curr, (proc_w, proc_h), interpolation=interp), cv2.COLOR_BGR2GRAY)
        diff = float(np.mean(np.abs(curr_g.astype(float) - prev_g.astype(float))))
        total_pairs += 1
        if diff < 0.5:
            dup_pairs += 1
        prev_g = curr_g
    cap.release()

    dup_frac = round(dup_pairs / total_pairs, 4) if total_pairs > 0 else 0.0
    return {
        "resolution": f"{orig_w}x{orig_h}",
        "width": orig_w,
        "height": orig_h,
        "fps": round(fps, 2),
        "frame_count": total_pairs + 1,
        "duration_s": round((total_pairs + 1) / fps, 3),
        "bitrate_kbps": bitrate_kbps,
        "full_clip_dup_frac_lt_0_5": dup_frac,
        "needs_collapse_over_10pct": bool(dup_frac > 0.10),
    }


def compute_univariate_nuisance_stats(
    feat_name: str,
    clean_vals: list[float],
    cheat_vals: list[float],
) -> dict:
    """Purely distributional / non-parametric confound effect-size comparison.
    Zero ML model training; zero detection metrics (no AUROC, FPR, or accuracy)."""
    x = np.asarray(clean_vals, dtype=float)
    y = np.asarray(cheat_vals, dtype=float)
    n_x, n_y = len(x), len(y)

    mean_x, mean_y = float(np.mean(x)), float(np.mean(y))
    min_x, max_x = float(np.min(x)), float(np.max(x))
    min_y, max_y = float(np.min(y)), float(np.max(y))

    disjoint = bool(max_x < min_y or max_y < min_x)

    # Pooled SD Cohen's d
    var_x = float(np.var(x, ddof=1)) if n_x > 1 else 0.0
    var_y = float(np.var(y, ddof=1)) if n_y > 1 else 0.0
    pooled_sd = math.sqrt(((n_x - 1) * var_x + (n_y - 1) * var_y) / max(n_x + n_y - 2, 1))
    if pooled_sd > 1e-12:
        cohens_d = round((mean_x - mean_y) / pooled_sd, 3)
    else:
        cohens_d = None if abs(mean_x - mean_y) <= 1e-12 else float("inf") * (1 if mean_x > mean_y else -1)

    # Cliff's delta in [-1, +1]: (#(x_i > y_j) - #(x_i < y_j)) / (n_x * n_y)
    greater = sum(1 for xi in x for yj in y if xi > yj)
    less = sum(1 for xi in x for yj in y if xi < yj)
    cliffs_delta = round((greater - less) / float(n_x * n_y), 4)

    # Two-sided Mann-Whitney U p-value
    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        mw_p = 1.0
    else:
        _, mw_p_raw = mannwhitneyu(x, y, alternative="two-sided")
        mw_p = round(float(mw_p_raw), 6)

    # Descriptive single-cutpoint partition count (clips falling on opposite sides of cutpoint)
    all_pts = sorted(set(x.tolist() + y.tolist()))
    if len(all_pts) == 1:
        best_sep = max(n_x, n_y)
        best_cut = all_pts[0]
        best_dir = "identical_constant"
    else:
        mids = [(all_pts[i] + all_pts[i + 1]) / 2.0 for i in range(len(all_pts) - 1)]
        best_sep = -1
        best_cut = mids[0]
        best_dir = "clean > cutpoint"
        for c in mids:
            s_gt = int(np.sum(x > c) + np.sum(y <= c))
            s_lt = int(np.sum(x < c) + np.sum(y >= c))
            if s_gt > best_sep:
                best_sep = s_gt
                best_cut = c
                best_dir = "clean > cutpoint"
            if s_lt > best_sep:
                best_sep = s_lt
                best_cut = c
                best_dir = "clean < cutpoint"

    return {
        "feature": feat_name,
        "clean_n": n_x,
        "cheat_n": n_y,
        "clean_mean": round(mean_x, 6),
        "clean_min_max": [round(min_x, 6), round(max_x, 6)],
        "cheat_mean": round(mean_y, 6),
        "cheat_min_max": [round(min_y, 6), round(max_y, 6)],
        "ranges_disjoint": disjoint,
        "cohens_d": cohens_d,
        "cliffs_delta": cliffs_delta,
        "abs_cliffs_delta": round(abs(cliffs_delta), 4),
        "mann_whitney_two_sided_p": mw_p,
        "single_cutpoint_separated_clips": f"{best_sep}/{n_x + n_y}",
        "single_cutpoint_value": round(float(best_cut), 6),
        "single_cutpoint_direction": best_dir,
    }


def main() -> None:
    cheat_csv = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
    orig_sha = sha256_file(cheat_csv)

    # 0. Back up cheat_clip_provenance.csv and leave it strictly untouched
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = _REPO_ROOT / "data" / "cheat_clips" / f"cheat_clip_provenance.backup_{ts_tag}.csv"
    shutil.copy2(cheat_csv, backup_path)
    assert sha256_file(cheat_csv) == orig_sha
    assert sha256_file(backup_path) == orig_sha
    print(f"Backed up cheat_clip_provenance.csv -> {backup_path.name} (SHA-256: {orig_sha})", flush=True)

    # 1. Build data/clean_clips/clean_clip_provenance.csv
    clean_root = _REPO_ROOT / "data" / "clean_clips"
    csgo_manifest_path = clean_root / "csgo" / "clip_manifest.csv"
    with csgo_manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        csgo_manifest = {r["filename"].strip(): r for r in csv.DictReader(f)}

    clean_prov_rows = []
    full_dup_audit = {}

    for idx, mp4 in enumerate(sorted((clean_root / "csgo").glob("*.mp4")), start=1):
        cid = f"clean_ext_csgo_{idx:02d}"
        m_row = csgo_manifest[mp4.name]
        scan = scan_full_clip_canonical_duplicates(mp4, "csgo")
        full_dup_audit[cid] = scan
        clean_prov_rows.append({
            "clip_id": cid,
            "game": "csgo",
            "label": "clean_external",
            "source_video": m_row["source_group"].strip(),
            "source_url": "",
            "creator_channel": "",
            "resolution": scan["resolution"],
            "fps": scan["fps"],
            "bitrate_kbps": scan["bitrate_kbps"],
            "duration_s": scan["duration_s"],
            "local_filename": mp4.name,
            "review_status": m_row["review_status"].strip(),
            "notes": (
                f"Exploratory only; sliced from single source video "
                f"({m_row['source_filename'].strip()}, {m_row['source_start_s']}-{m_row['source_end_s']}s); "
                f"map={m_row['map'].strip()}; creator/URL unknown."
            ),
        })

    for idx, mp4 in enumerate(sorted((clean_root / "valorant").glob("*.mp4")), start=1):
        cid = f"clean_ext_valorant_{idx:02d}"
        scan = scan_full_clip_canonical_duplicates(mp4, "valorant")
        full_dup_audit[cid] = scan
        clean_prov_rows.append({
            "clip_id": cid,
            "game": "valorant",
            "label": "clean_external",
            "source_video": "valorant_clean_single_recording",
            "source_url": "",
            "creator_channel": "",
            "resolution": scan["resolution"],
            "fps": scan["fps"],
            "bitrate_kbps": scan["bitrate_kbps"],
            "duration_s": scan["duration_s"],
            "local_filename": mp4.name,
            "review_status": "clean_candidate_unverified",
            "notes": "Exploratory only; sequential time slice from single ~4-min recording; creator/URL unknown.",
        })

    clean_csv_path = clean_root / "clean_clip_provenance.csv"
    with clean_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CLEAN_EXTERNAL_REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(clean_prov_rows)
    print(f"Wrote {len(clean_prov_rows)} rows to {clean_csv_path}", flush=True)

    # Validate both CSVs with updated validator
    val_cheat = validate_provenance_csv(cheat_csv, cheat_csv.parent, check_files_exist=True)
    val_clean = validate_provenance_csv(clean_csv_path, clean_root, check_files_exist=True)

    # 2. Apply source_group rule to cheat clips in derived table (do NOT edit cheat_clip_provenance.csv)
    with cheat_csv.open("r", encoding="utf-8-sig", newline="") as f:
        cheat_rows = list(csv.DictReader(f))

    out_controls_dir = _REPO_ROOT / "data" / "derived" / "windows_clean_controls"
    out_controls_dir.mkdir(parents=True, exist_ok=True)
    derived_groups_csv = out_controls_dir / "cheat_source_groups_derived.csv"

    derived_rows = []
    for r in cheat_rows:
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        eff_game = "cs2_exploratory" if cid == "cheat_csgo_04" else game
        sgroup, basis = compute_source_group_and_basis(r)
        plat = (r.get("source_platform") or "").strip()
        caveat = ""
        if plat and sgroup.lower() == plat.lower():
            caveat = f"creator_channel equals generic platform '{plat}' (not an individual creator or unknown_*)"
        derived_rows.append({
            "clip_id": cid,
            "game": game,
            "effective_domain": eff_game,
            "label": r["label"].strip(),
            "creator_channel": (r.get("creator_channel") or "").strip(),
            "source_url": (r.get("source_url") or "").strip(),
            "source_group": sgroup,
            "group_basis": basis,
            "local_filename": r["local_filename"].strip(),
            "caveat": caveat,
        })

    flush_groups = {
        d["source_group"]
        for d in derived_rows
        if d["clip_id"] in {f"cheat_csgo_{i:02d}" for i in range(5, 12)}
    }
    assert len(flush_groups) == 1, f"Flush clips cheat_csgo_05..11 did not share 1 group: {flush_groups}"

    with derived_groups_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(derived_rows[0].keys()))
        writer.writeheader()
        writer.writerows(derived_rows)
    print(f"Wrote derived source-group table ({len(derived_rows)} rows) to {derived_groups_csv}", flush=True)

    # 3. Nuisance Separability Diagnostic (reuse static_noise_floor from gate_and_ingestion_audit.json)
    prev_audit_path = _REPO_ROOT / "reports" / "week6" / "gate_and_ingestion_audit.json"
    with prev_audit_path.open("r", encoding="utf-8") as f:
        prev_audit = json.load(f)

    nuisance_prev = prev_audit["readonly_nuisance_comparison"]
    clean_csgo_nuis = nuisance_prev["csgo_candidate_clean_clips"]
    cheat_csgo_nuis = nuisance_prev["csgo_cheat_clips"]
    clean_val_nuis = nuisance_prev["valorant_candidate_clean_clips"]
    cheat_val_nuis = nuisance_prev["valorant_cheat_clips"]

    def build_game_nuisance_diag(
        clean_list: list[dict],
        cheat_list: list[dict],
        clean_group_ids: list[str],
        cheat_group_ids: list[str],
    ) -> dict:
        feature_Extractors = [
            ("bitrate_kbps", lambda c: float(c["bitrate_kbps"])),
            ("resolution_width_px", lambda c: float(c["width"])),
            ("resolution_height_px", lambda c: float(c["height"])),
            ("resolution_megapixels", lambda c: round((float(c["width"]) * float(c["height"])) / 1e6, 4)),
            ("dup_frac_lt_0_5", lambda c: float(c["dup_frac_lt_0_5"])),
            ("static_noise_floor_median", lambda c: float(c["static_noise_floor_median"])),
            ("fps", lambda c: float(c["fps"])),
        ]
        feat_results = []
        for fname, fn in feature_Extractors:
            c_vals = [fn(x) for x in clean_list]
            ch_vals = [fn(x) for x in cheat_list]
            feat_results.append(compute_univariate_nuisance_stats(fname, c_vals, ch_vals))

        return {
            "n_clean_clips": len(clean_list),
            "n_clean_independent_groups": len(clean_group_ids),
            "clean_group_ids": sorted(clean_group_ids),
            "n_cheat_clips": len(cheat_list),
            "n_cheat_independent_groups": len(cheat_group_ids),
            "cheat_group_ids": sorted(cheat_group_ids),
            "group_aware_cv_possible_on_clean_side": len(clean_group_ids) >= 2,
            "group_aware_cv_note": (
                "IMPOSSIBLE on clean side: N_clean_groups = 1, so holding out one clean source group "
                "leaves 0 clean clips in either the reference or held-out split."
            ),
            "features": feat_results,
        }

    csgo_cheat_groups = sorted({
        d["source_group"] for d in derived_rows if d["effective_domain"] == "csgo"
    })
    val_cheat_groups = sorted({
        d["source_group"] for d in derived_rows if d["effective_domain"] == "valorant"
    })

    nuisance_diag = {
        "methodology_disclaimer": (
            "CONFOUND SIZE DIAGNOSTIC ONLY: Uses container/encoding nuisance features exclusively "
            "(bitrate, resolution, duplicate-frame fraction, static optical-flow noise floor, container fps). "
            "Zero ML models trained; zero cheat-vs-clean detection metrics (no AUROC, FPR, or accuracy). "
            "With only 1 clean source group per game, group-aware CV is impossible on the clean side."
        ),
        "csgo_excl_cs2": build_game_nuisance_diag(
            clean_csgo_nuis, cheat_csgo_nuis, ["csgo_overpass_snapyt"], csgo_cheat_groups
        ),
        "valorant": build_game_nuisance_diag(
            clean_val_nuis, cheat_val_nuis, ["valorant_clean_single_recording"], val_cheat_groups
        ),
    }

    # 4. Read-only Label-Evidence Audit
    empty_label_evidence_ids = []
    weak_evidence_flags = []
    per_clip_evidence = []

    for r in cheat_rows:
        cid = r["clip_id"].strip()
        game = r["game"].strip()
        ev = (r.get("label_evidence") or "").strip()
        url = (r.get("source_url") or "").strip()
        plat = (r.get("source_platform") or "").strip()
        creator = (r.get("creator_channel") or "").strip()
        claimed = (r.get("claimed_cheat_type") or "").strip()

        if not ev:
            empty_label_evidence_ids.append(cid)

        weak_flag = False
        weak_reason = ""
        if cid in ("cheat_csgo_01", "cheat_csgo_02"):
            weak_flag = True
            weak_reason = (
                "Generic Overwatch tracker URL (https://cs2tracker.gg/overwatch) without case-specific "
                "verdict permalink, no stated label_evidence, and platform name used as creator_channel."
            )
        elif cid == "cheat_csgo_04":
            weak_flag = True
            weak_reason = (
                "Third-party Reddit accusation/complaint post (r/VACsucks), empty claimed_cheat_type, "
                "empty label_evidence, no visible cheat UI/admission, and confirmed CS2 (Source 2) HUD."
            )

        if weak_flag:
            weak_evidence_flags.append({
                "clip_id": cid,
                "game": game,
                "source_platform": plat,
                "creator_channel": creator,
                "source_url": url,
                "claimed_cheat_type": claimed,
                "label_evidence": ev,
                "flag": "WEAK_EVIDENCE",
                "reason": weak_reason,
            })

        per_clip_evidence.append({
            "clip_id": cid,
            "game": game,
            "source_platform": plat,
            "creator_channel": creator,
            "claimed_cheat_type": claimed,
            "label_evidence_filled": bool(ev),
            "label_evidence": ev,
            "evidence_tier": "WEAK_FLAGGED" if weak_flag else ("UNSTATED_IN_CSV" if not ev else "STATED"),
        })

    # Confirm cheat_clip_provenance.csv remained completely untouched
    assert sha256_file(cheat_csv) == orig_sha, "CRITICAL: cheat_clip_provenance.csv was modified!"

    diag_out = {
        "timestamp": datetime.datetime.now().isoformat(),
        "cheat_csv_sha256_verified_untouched": orig_sha,
        "backup_csv_created": str(backup_path),
        "clean_provenance_csv": str(clean_csv_path),
        "derived_source_groups_csv": str(derived_groups_csv),
        "validator_results": {
            "cheat_clip_provenance": val_cheat,
            "clean_clip_provenance": val_clean,
        },
        "source_group_summary": {
            "flush_shared_source_group": next(iter(flush_groups)),
            "csgo_excl_cs2_groups": csgo_cheat_groups,
            "cs2_exploratory_groups": sorted({
                d["source_group"] for d in derived_rows if d["effective_domain"] == "cs2_exploratory"
            }),
            "valorant_groups": val_cheat_groups,
            "group_basis_counts": {
                b: sum(1 for d in derived_rows if d["group_basis"] == b)
                for b in ("creator", "url_proxy", "clip")
            },
            "rows": derived_rows,
        },
        "candidate_clean_full_clip_dup_audit": full_dup_audit,
        "nuisance_separability_diagnostic": nuisance_diag,
        "label_evidence_audit": {
            "total_cheat_clips": len(cheat_rows),
            "stated_label_evidence_count": len(cheat_rows) - len(empty_label_evidence_ids),
            "missing_label_evidence_count": len(empty_label_evidence_ids),
            "missing_label_evidence_clip_ids": empty_label_evidence_ids,
            "weak_evidence_flagged_clips": weak_evidence_flags,
            "per_clip_audit": per_clip_evidence,
        },
    }

    diag_json_path = _REPO_ROOT / "reports" / "week6" / "gate_step2_diagnostics.json"
    with diag_json_path.open("w", encoding="utf-8") as f:
        json.dump(diag_out, f, indent=2, ensure_ascii=False)
    print(f"Saved Step 2 diagnostics to {diag_json_path}", flush=True)


if __name__ == "__main__":
    main()

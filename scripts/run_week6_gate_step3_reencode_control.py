"""scripts/run_week6_gate_step3_reencode_control.py
Executes Week 6 Gate Step 3 Task 6: Matched Re-Encode Control (Pipeline Test Only).

1. Verifies bundled ffmpeg via imageio_ffmpeg (without installing anything).
2. Re-encodes the 20 exploratory clean clips strictly into data/derived/reencode_control/:
   - Valorant (10 clips): 1920x1080, 60 fps, H.264 (libx264 High, yuv420p), 2-pass bitrates
     sampled across the cheat bitrate range (3.1 - 6.3 Mbps, seed=42).
   - CS:GO (10 clips): first downscaled to 848x478 (area), 59.94 fps, H.264 (libx264 High, yuv420p),
     2-pass bitrates sampled across the cheat bitrate range (1.6 - 5.9 Mbps, seed=42).
3. Runs the exact Week 5 exploratory pipeline (canonical width resize, domain ROI, Farneback flow,
   >10% canonical full-clip duplicate collapse, quality gate, YOLOv8 stride-2 forward-fill,
   2s & 4s windows capped at 35 with seed=42).
4. Re-runs the revised Nuisance Diagnostic (Re-Encoded Clean vs Cheat) and compares against
   Original Clean vs Cheat to identify which separations disappear and which remain.
5. Compares kinematic (and target) features of each clean clip against its own re-encoded
   version using paired effect sizes only (paired Cohen's d_z, SD-normalized shift, Pearson r,
   median relative % change). Strictly NO model scoring, NO training, NO detection metrics.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import pathlib
import shutil
import subprocess
import sys
import time
import imageio_ffmpeg
import numpy as np
import pandas as pd
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.features import (
    MODEL_INPUT_FEATURES,
    MODEL_INPUT_KINEMATIC_FEATURES,
    MODEL_INPUT_TARGET_FEATURES,
)
from scripts.process_cheat_clips_full import (
    CSGO_MODEL_PATH,
    VAL_MODEL_PATH,
    assemble_cheat_windows,
    extract_clip_features_dedup,
)
from scripts.train_week6_oneclass import KINEMATIC_WITHOUT_ZSCORES, ZSCORE_FEATURES
from scripts.run_week6_gate_step3_reconcile_and_groups import (
    build_revised_nuisance_table,
    compute_full_clip_static_noise,
    scan_clip_duplicate_definitions,
    sha256_file,
)

CLEAN_PROV_CSV = _REPO_ROOT / "data" / "clean_clips" / "clean_clip_provenance.csv"
RECONCILE_JSON = _REPO_ROOT / "reports" / "week6" / "gate_step3_reconcile_and_groups.json"
REENC_DIR = _REPO_ROOT / "data" / "derived" / "reencode_control"


def run_two_pass_h264_reencode(
    ffmpeg_exe: str,
    src_mp4: pathlib.Path,
    dst_mp4: pathlib.Path,
    target_kbps: int,
    passlog_prefix: pathlib.Path,
    downscale_wh: tuple[int, int] | None = None,
) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    passlog_prefix.parent.mkdir(parents=True, exist_ok=True)

    vf_args = []
    if downscale_wh is not None:
        w, h = downscale_wh
        vf_args = ["-vf", f"scale={w}:{h}:flags=area"]

    common_v = [
        "-c:v", "libx264",
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-b:v", f"{target_kbps}k",
        "-fps_mode", "passthrough",
        "-an",
    ]

    # Pass 1
    cmd1 = [
        ffmpeg_exe, "-y", "-i", str(src_mp4),
        *vf_args, *common_v,
        "-pass", "1", "-passlogfile", str(passlog_prefix),
        "-f", "mp4", "NUL",
    ]
    r1 = subprocess.run(cmd1, capture_output=True, text=True, check=False)
    if r1.returncode != 0:
        raise RuntimeError(f"ffmpeg pass 1 failed on {src_mp4.name}: {r1.stderr[-600:]}")

    # Pass 2
    cmd2 = [
        ffmpeg_exe, "-y", "-i", str(src_mp4),
        *vf_args, *common_v,
        "-pass", "2", "-passlogfile", str(passlog_prefix),
        "-movflags", "+faststart",
        str(dst_mp4),
    ]
    r2 = subprocess.run(cmd2, capture_output=True, text=True, check=False)
    if r2.returncode != 0 or not dst_mp4.is_file():
        raise RuntimeError(f"ffmpeg pass 2 failed on {src_mp4.name}: {r2.stderr[-600:]}")


def compute_paired_feature_shifts(
    df_orig: pd.DataFrame,
    df_reenc: pd.DataFrame,
    feature_cols: list[str],
) -> dict:
    """Computes paired effect sizes (re-encoded minus original) at both:
    1. Clip-mean level (10 paired clips per game)
    2. Timestamp-matched 2.0s window level (inner join on clip_id, window_start_s)
    Zero p-values, zero detection metrics."""
    # Clip-mean level
    c_orig = df_orig.groupby("clip_id")[feature_cols].mean()
    c_reenc = df_reenc.groupby("clip_id")[feature_cols].mean()
    common_clips = sorted(set(c_orig.index) & set(c_reenc.index))

    # Window-matched level
    merged_w = pd.merge(
        df_orig[["clip_id", "window_start_s", *feature_cols]],
        df_reenc[["clip_id", "window_start_s", *feature_cols]],
        on=["clip_id", "window_start_s"],
        suffixes=("_orig", "_reenc"),
    )

    def _pair_stats(x: np.ndarray, y: np.ndarray) -> dict:
        mask = np.isfinite(x) & np.isfinite(y)
        x_v, y_v = x[mask], y[mask]
        n = len(x_v)
        if n < 2:
            return {
                "n_pairs": n,
                "orig_mean": None,
                "reenc_mean": None,
                "mean_diff": None,
                "paired_cohens_dz": None,
                "shift_in_orig_sd": None,
                "median_rel_abs_pct": None,
                "pearson_r": None,
            }
        diffs = y_v - x_v
        mu_diff = float(np.mean(diffs))
        sd_diff = float(np.std(diffs, ddof=1))
        sd_orig = float(np.std(x_v, ddof=1))

        dz = round(mu_diff / sd_diff, 4) if sd_diff > 1e-12 else 0.0
        shift_sd = round(mu_diff / sd_orig, 4) if sd_orig > 1e-12 else 0.0

        denom = np.maximum(np.abs(x_v), 1e-6)
        med_rel_pct = round(float(np.median(np.abs(diffs) / denom)) * 100.0, 2)

        if sd_orig > 1e-12 and float(np.std(y_v, ddof=1)) > 1e-12:
            r_val = round(float(np.corrcoef(x_v, y_v)[0, 1]), 4)
        else:
            r_val = None

        return {
            "n_pairs": int(n),
            "orig_mean": round(float(np.mean(x_v)), 6),
            "reenc_mean": round(float(np.mean(y_v)), 6),
            "mean_diff": round(mu_diff, 6),
            "paired_cohens_dz": dz,
            "abs_paired_cohens_dz": round(abs(dz), 4),
            "shift_in_orig_sd": shift_sd,
            "abs_shift_in_orig_sd": round(abs(shift_sd), 4),
            "median_rel_abs_pct": med_rel_pct,
            "pearson_r": r_val,
        }

    clip_level_rows = []
    window_level_rows = []
    for col in feature_cols:
        fam = (
            "primary_20_kinematic"
            if col in KINEMATIC_WITHOUT_ZSCORES
            else ("zscore_ablation" if col in ZSCORE_FEATURES else "target_dynamic")
        )
        cx = c_orig.loc[common_clips, col].to_numpy(dtype=float)
        cy = c_reenc.loc[common_clips, col].to_numpy(dtype=float)
        clip_level_rows.append({"feature": col, "family": fam, **_pair_stats(cx, cy)})

        wx = merged_w[f"{col}_orig"].to_numpy(dtype=float)
        wy = merged_w[f"{col}_reenc"].to_numpy(dtype=float)
        window_level_rows.append({"feature": col, "family": fam, **_pair_stats(wx, wy)})

    return {
        "n_orig_windows": len(df_orig),
        "n_reenc_windows": len(df_reenc),
        "n_matched_timestamp_windows": len(merged_w),
        "n_common_clips": len(common_clips),
        "window_level": window_level_rows,
        "clip_mean_level": clip_level_rows,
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

    path_ffmpeg = shutil.which("ffmpeg")
    bundled_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_ver = imageio_ffmpeg.get_ffmpeg_version()
    print(
        f"ffmpeg check: PATH={path_ffmpeg} | bundled imageio_ffmpeg={bundled_ffmpeg} (v{ffmpeg_ver})",
        flush=True,
    )

    with CLEAN_PROV_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        clean_rows = list(csv.DictReader(f))
    post_csv_read_hashes = {p: sha256_file(_REPO_ROOT / p) for p in human_csv_paths}
    for p in human_csv_paths:
        assert pre_csv_hashes[p] == post_csv_read_hashes[p], f"CRITICAL: {p} mutated during CSV read!"

    with RECONCILE_JSON.open("r", encoding="utf-8") as f:
        reconcile_data = json.load(f)

    # Deterministic target bitrates sampled across cheat ranges (seed=42)
    rng = np.random.default_rng(42)
    csgo_targets = rng.permutation(np.round(np.linspace(1600, 5860, 10)).astype(int)).tolist()
    val_targets = rng.permutation(np.round(np.linspace(3125, 6250, 10)).astype(int)).tolist()

    csgo_rows = [r for r in clean_rows if r["game"].strip() == "csgo"]
    val_rows = [r for r in clean_rows if r["game"].strip() == "valorant"]

    REENC_DIR.mkdir(parents=True, exist_ok=True)
    passlog_dir = REENC_DIR / "_passlogs"

    manifest_records = []
    print("=" * 80, flush=True)
    print("Step 1/2: Re-encoding 20 clean clips into data/derived/reencode_control/videos/", flush=True)
    print("=" * 80, flush=True)

    for r, tgt_kbps in zip(csgo_rows, csgo_targets):
        cid = r["clip_id"].strip()
        fname = r["local_filename"].strip()
        src_p = _REPO_ROOT / "data" / "clean_clips" / "csgo" / fname
        dst_p = REENC_DIR / "videos" / "csgo" / f"{cid}_848x478_{tgt_kbps}k.mp4"
        t0 = time.time()
        run_two_pass_h264_reencode(
            bundled_ffmpeg,
            src_p,
            dst_p,
            target_kbps=tgt_kbps,
            passlog_prefix=passlog_dir / cid,
            downscale_wh=(848, 478),
        )
        print(f"  [CS:GO re-encode] {cid} -> 848x478 @ target {tgt_kbps} kbps ({time.time()-t0:.1f}s)", flush=True)
        manifest_records.append({
            "clip_id": cid,
            "game": "csgo",
            "source_group": r["source_video"].strip(),
            "orig_filename": fname,
            "reenc_filename": dst_p.name,
            "reenc_relpath": str(dst_p.relative_to(_REPO_ROOT)),
            "target_bitrate_kbps": tgt_kbps,
            "target_resolution": "848x478",
        })

    for r, tgt_kbps in zip(val_rows, val_targets):
        cid = r["clip_id"].strip()
        fname = r["local_filename"].strip()
        src_p = _REPO_ROOT / "data" / "clean_clips" / "valorant" / fname
        dst_p = REENC_DIR / "videos" / "valorant" / f"{cid}_1080p_{tgt_kbps}k.mp4"
        t0 = time.time()
        run_two_pass_h264_reencode(
            bundled_ffmpeg,
            src_p,
            dst_p,
            target_kbps=tgt_kbps,
            passlog_prefix=passlog_dir / cid,
            downscale_wh=None,
        )
        print(f"  [Valorant re-encode] {cid} -> 1920x1080 @ target {tgt_kbps} kbps ({time.time()-t0:.1f}s)", flush=True)
        manifest_records.append({
            "clip_id": cid,
            "game": "valorant",
            "source_group": r["source_video"].strip(),
            "orig_filename": fname,
            "reenc_filename": dst_p.name,
            "reenc_relpath": str(dst_p.relative_to(_REPO_ROOT)),
            "target_bitrate_kbps": tgt_kbps,
            "target_resolution": "1920x1080",
        })

    print("=" * 80, flush=True)
    print("Step 2/2: Running exact Week 5 exploratory pipeline on 20 re-encoded clips...", flush=True)
    print("=" * 80, flush=True)

    yolo_csgo = YOLO(str(CSGO_MODEL_PATH))
    yolo_val = YOLO(str(VAL_MODEL_PATH))

    reenc_nuisance_items = []
    all_2s = []
    all_4s = []

    for idx, m in enumerate(manifest_records, start=1):
        cid = m["clip_id"]
        game = m["game"]
        sgroup = m["source_group"]
        vpath = _REPO_ROOT / m["reenc_relpath"]

        # Pre-scan canonical full-clip duplicate fraction to decide >10% collapse
        pre_scan = scan_clip_duplicate_definitions(
            vpath, game, collapse_was_enabled=False, ingested_extracted_pairs=0
        )
        collapse_dups = bool(pre_scan["dup_frac_full_canonical"] > 0.10)
        yolo_mod = yolo_csgo if game == "csgo" else yolo_val

        print(
            f"[{idx:02d}/20] {cid} ({vpath.name}) | actual_br={pre_scan['bitrate_kbps']}k | "
            f"res={pre_scan['resolution']} | dup_full={pre_scan['dup_frac_full_canonical']:.4f} | collapse={collapse_dups}",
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

        feat_out = REENC_DIR / "frame_features" / game / f"{cid}_reenc_features.parquet"
        feat_out.parent.mkdir(parents=True, exist_ok=True)
        df_feat.to_parquet(feat_out, index=False)

        # Finalize duplicate & static noise stats with exact extracted count
        dup_final = scan_clip_duplicate_definitions(
            vpath, game, collapse_was_enabled=collapse_dups, ingested_extracted_pairs=len(df_feat)
        )
        noise_final = compute_full_clip_static_noise(feat_out)

        df_w2 = assemble_cheat_windows(
            df_feat, cid, sgroup, game, window_s=2.0, step_s=1.0, cap_max=35, seed=42
        )
        df_w4 = assemble_cheat_windows(
            df_feat, cid, sgroup, game, window_s=4.0, step_s=2.0, cap_max=35, seed=42
        )
        for df_w in (df_w2, df_w4):
            if not df_w.empty:
                df_w["label"] = "clean_external_reencoded"
                df_w["is_provisional"] = True
                df_w["is_exploratory"] = True

        n_w2, n_w4 = len(df_w2), len(df_w4)
        if n_w2 > 0:
            all_2s.append(df_w2)
        if n_w4 > 0:
            all_4s.append(df_w4)

        print(
            f"    -> {len(df_feat)} pairs in {elapsed}s | windows: 2s={n_w2}, 4s={n_w4} | "
            f"noise_med={noise_final['static_noise_floor_median']}, noise_mean={noise_final['static_noise_floor_mean']}",
            flush=True,
        )

        m["actual_bitrate_kbps"] = dup_final["bitrate_kbps"]
        m["actual_resolution"] = dup_final["resolution"]
        m["dup_frac_full_canonical"] = dup_final["dup_frac_full_canonical"]
        m["collapse_frac_ingested"] = dup_final["collapse_frac_ingested"]
        m["static_noise_floor_median"] = noise_final["static_noise_floor_median"]
        m["static_noise_floor_mean"] = noise_final["static_noise_floor_mean"]
        m["windows_2s_count"] = n_w2
        m["windows_4s_count"] = n_w4
        m["processing_seconds"] = elapsed

        reenc_nuisance_items.append({
            "clip_id": cid,
            "game": game,
            "source_group": sgroup,
            **dup_final,
            **noise_final,
        })

    df_reenc_2s = pd.concat(all_2s, ignore_index=True) if all_2s else pd.DataFrame()
    df_reenc_4s = pd.concat(all_4s, ignore_index=True) if all_4s else pd.DataFrame()

    out_w2 = REENC_DIR / "windows_2s_reencode_control_exploratory.parquet"
    out_w4 = REENC_DIR / "windows_4s_reencode_control_exploratory.parquet"
    df_reenc_2s.to_parquet(out_w2, index=False)
    df_reenc_4s.to_parquet(out_w4, index=False)

    manifest_csv = REENC_DIR / "reencode_control_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_records[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_records)

    # Re-run revised Nuisance Diagnostic: Re-Encoded Clean vs Cheat
    all_reconciled = reconcile_data["reconciled_41_clips"]
    csgo_cheat_items = [x for x in all_reconciled if x["population"] == "cheat_csgo"]
    val_cheat_items = [x for x in all_reconciled if x["population"] == "cheat_valorant"]

    csgo_reenc_items = [x for x in reenc_nuisance_items if x["game"] == "csgo"]
    val_reenc_items = [x for x in reenc_nuisance_items if x["game"] == "valorant"]

    reenc_nuisance_diag = {
        "csgo_reencoded_clean_vs_cheat": build_revised_nuisance_table(
            csgo_reenc_items,
            csgo_cheat_items,
            sorted({x["source_group"] for x in csgo_reenc_items}),
            sorted({x["source_group"] for x in csgo_cheat_items}),
        ),
        "valorant_reencoded_clean_vs_cheat": build_revised_nuisance_table(
            val_reenc_items,
            val_cheat_items,
            sorted({x["source_group"] for x in val_reenc_items}),
            sorted({x["source_group"] for x in val_cheat_items}),
        ),
    }

    # Paired Kinematic & Target Feature Comparison: Original Clean vs Re-Encoded Clean (2s windows)
    df_orig_2s = pd.read_parquet(
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_2s_exploratory_clean_external.parquet"
    )
    paired_kinematics = {
        "disclaimer": (
            "PAIRED COMPRESSION / DOWNSCALE EFFECT SIZES ONLY (Original Clean vs Re-Encoded Clean). "
            "Quantifies how video re-encoding alone perturbs extracted features. NOT detection."
        ),
        "csgo": compute_paired_feature_shifts(
            df_orig_2s[df_orig_2s["game"] == "csgo"],
            df_reenc_2s[df_reenc_2s["game"] == "csgo"],
            MODEL_INPUT_FEATURES,
        ),
        "valorant": compute_paired_feature_shifts(
            df_orig_2s[df_orig_2s["game"] == "valorant"],
            df_reenc_2s[df_reenc_2s["game"] == "valorant"],
            MODEL_INPUT_FEATURES,
        ),
    }

    # Verify all frozen machine files unchanged across run, and human CSVs unchanged around CSV read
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
        end_sha = sha256_file(_REPO_ROOT / p)
        hash_verification[p] = {
            "pre_csv_op_sha256": pre_csv_hashes[p],
            "post_csv_op_sha256": post_csv_read_hashes[p],
            "concurrent_external_user_edit_during_video_run": post_csv_read_hashes[p] != end_sha,
            "unchanged_during_run": pre_csv_hashes[p] == post_csv_read_hashes[p],
        }

    out_summary_json = REENC_DIR / "reencode_control_results.json"
    with out_summary_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.datetime.now().isoformat(),
                "disclaimer": "MATCHED RE-ENCODE PIPELINE TEST ONLY — NOT EVIDENCE OF DETECTION.",
                "ffmpeg_info": {
                    "on_system_path": path_ffmpeg,
                    "bundled_imageio_ffmpeg_exe": bundled_ffmpeg,
                    "ffmpeg_version": ffmpeg_ver,
                    "codec": "libx264 (High profile, yuv420p, 2-pass ABR, -an)",
                },
                "runtime_hash_verification": hash_verification,
                "total_reencoded_clips": len(manifest_records),
                "total_2s_windows": len(df_reenc_2s),
                "total_4s_windows": len(df_reenc_4s),
                "by_game_2s_windows": df_reenc_2s["game"].value_counts().to_dict()
                if not df_reenc_2s.empty
                else {},
                "by_game_4s_windows": df_reenc_4s["game"].value_counts().to_dict()
                if not df_reenc_4s.empty
                else {},
                "clips_manifest": manifest_records,
                "revised_nuisance_reencoded_vs_cheat": reenc_nuisance_diag,
                "paired_feature_comparison_orig_vs_reenc": paired_kinematics,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved complete re-encode control results -> {out_summary_json}", flush=True)


if __name__ == "__main__":
    main()

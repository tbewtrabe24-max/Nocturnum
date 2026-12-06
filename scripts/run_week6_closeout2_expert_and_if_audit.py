"""scripts/run_week6_closeout2_expert_and_if_audit.py
Task 3: Read-only pipeline-artifact test for the csgo_expert shift vs csgo_competitive clean train:
  - MP4 container details (codec, pix_fmt, resolution, fps, file size, bitrate kbps, MP4 stts/mdhd time deltas)
  - Decoded video duplicate-frame fraction (exact diff==0, diff<0.1, diff<0.5), run lengths, and pixel diff on static frames
  - Frame-level parquet audit (static_period share, static-frame flow_mag & norm_mag noise floor, exact zero-flow share,
    frame-to-frame timestamp deltas, and decomposition of clip_log_jerk_over_vel_mean/std on all vs moving-only frames)
  - Counterfactual simulation testing whether duplicate frames / timing effects can produce the jerk-over-velocity shift (d = -4.84)

Task 4: Isolation Forest sensitivity (20-feature without_zscores primary model):
  - Score distribution (min, p05, p25, median, p75, p95, p99, max) for csgo_expert vs clean competitive val (and train/test)
  - Single-feature replacement sensitivity: replace each of the 20 features in csgo_expert (one at a time, plus grouped
    acc/jerk subsets) with the clean-train median and measure mean/median/p95 score shift and flagged-window count change.

Strictly read-only on all videos, parquets, and models; clean data only (assert_no_cheat_path enforced).
"""

from __future__ import annotations
import collections
import json
import struct
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from scripts.train_week6_oneclass import (
    KINEMATIC_WITHOUT_ZSCORES,
    assert_no_cheat_path,
    compute_anomaly_scores,
)
from scripts.eval_week6_clean_fp import load_model_and_preprocessor, transform_data


def parse_mp4_stts_and_mdhd(mp4_path: Path) -> dict:
    """Read-only MP4 box walker extracting video track mdhd timescale and stts sample deltas."""
    data = mp4_path.read_bytes()
    n = len(data)
    CONTAINER_BOXES = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}

    tracks = []

    def walk(start: int, end: int, cur_track: dict | None):
        pos = start
        while pos + 8 <= end:
            size = struct.unpack(">I", data[pos : pos + 4])[0]
            btype = data[pos + 4 : pos + 8]
            hdr = 8
            if size == 1:
                if pos + 16 > end:
                    break
                size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
                hdr = 16
            elif size == 0:
                size = end - pos
            if size < hdr or pos + size > end:
                break

            payload_start = pos + hdr
            payload_end = pos + size

            if btype == b"trak":
                t = {"handler": None, "timescale": None, "stts_entries": []}
                tracks.append(t)
                walk(payload_start, payload_end, t)
            elif btype in CONTAINER_BOXES:
                walk(payload_start, payload_end, cur_track)
            elif btype == b"hdlr" and cur_track is not None and payload_start + 12 <= payload_end:
                cur_track["handler"] = data[payload_start + 8 : payload_start + 12].decode("latin1", errors="ignore")
            elif btype == b"mdhd" and cur_track is not None and payload_start + 24 <= payload_end:
                ver = data[payload_start]
                if ver == 0:
                    cur_track["timescale"] = struct.unpack(">I", data[payload_start + 12 : payload_start + 16])[0]
                elif ver == 1 and payload_start + 28 <= payload_end:
                    cur_track["timescale"] = struct.unpack(">I", data[payload_start + 20 : payload_start + 24])[0]
            elif btype == b"stts" and cur_track is not None and payload_start + 8 <= payload_end:
                entry_count = struct.unpack(">I", data[payload_start + 4 : payload_start + 8])[0]
                p = payload_start + 8
                entries = []
                for _ in range(entry_count):
                    if p + 8 > payload_end:
                        break
                    sc, sd = struct.unpack(">II", data[p : p + 8])
                    entries.append((int(sc), int(sd)))
                    p += 8
                cur_track["stts_entries"] = entries

            pos += size

    walk(0, n, None)
    vid_tracks = [t for t in tracks if t["handler"] == "vide"]
    if not vid_tracks:
        vid_tracks = tracks[:1]
    if not vid_tracks:
        return {"timescale": None, "unique_dt_ms": [], "is_strict_cfr": None}

    vt = vid_tracks[0]
    ts = vt["timescale"] or 1
    entries = vt["stts_entries"]
    dt_counts_ms = {}
    for sc, sd in entries:
        dt_ms = round(1000.0 * sd / ts, 6)
        dt_counts_ms[str(dt_ms)] = dt_counts_ms.get(str(dt_ms), 0) + sc

    return {
        "timescale": ts,
        "stts_entry_count": len(entries),
        "dt_ms_distribution": dt_counts_ms,
        "is_strict_cfr": len(dt_counts_ms) == 1,
    }


def probe_video_duplicates_and_static(vpath: Path) -> dict:
    assert_no_cheat_path(vpath)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {vpath}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 32.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Clean CS:GO 4:3 ROI: (y0=0.20, y1=0.75, x0=0.20, x1=0.80)
    y0, y1 = int(round(0.20 * h)), int(round(0.75 * h))
    x0, x1 = int(round(0.20 * w)), int(round(0.80 * w))

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"Empty video {vpath}")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    full_diffs = []
    roi_diffs = []
    run_lengths_05 = []
    cur_run = 1

    frames_decoded = 1
    while True:
        ret, curr = cap.read()
        if not ret or curr is None:
            break
        frames_decoded += 1
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        diff_full = float(np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32))))
        diff_roi = float(np.mean(np.abs(curr_gray[y0:y1, x0:x1].astype(np.float32) - prev_gray[y0:y1, x0:x1].astype(np.float32))))
        full_diffs.append(diff_full)
        roi_diffs.append(diff_roi)
        if diff_full < 0.5:
            cur_run += 1
        else:
            run_lengths_05.append(cur_run)
            cur_run = 1
        prev_gray = curr_gray

    run_lengths_05.append(cur_run)
    cap.release()

    arr_full = np.array(full_diffs, dtype=np.float64)
    arr_roi = np.array(roi_diffs, dtype=np.float64)
    dur_s = frames_decoded / fps
    fsize = vpath.stat().st_size
    bitrate_kbps = (fsize * 8.0 / 1000.0) / dur_s if dur_s > 0 else 0.0
    mp4_timing = parse_mp4_stts_and_mdhd(vpath)

    return {
        "file_name": vpath.name,
        "frames_decoded": frames_decoded,
        "duration_s": round(dur_s, 3),
        "file_size_mb": round(fsize / (1024 * 1024), 3),
        "bitrate_kbps": round(bitrate_kbps, 2),
        "dup_exact_zero_frac": round(float(np.mean(arr_full == 0.0)), 5),
        "dup_lt_01_frac": round(float(np.mean(arr_full < 0.1)), 5),
        "dup_lt_05_frac": round(float(np.mean(arr_full < 0.5)), 5),
        "roi_dup_exact_zero_frac": round(float(np.mean(arr_roi == 0.0)), 5),
        "roi_dup_lt_01_frac": round(float(np.mean(arr_roi < 0.1)), 5),
        "roi_dup_lt_05_frac": round(float(np.mean(arr_roi < 0.5)), 5),
        "mean_full_pixel_diff": round(float(np.mean(arr_full)), 4),
        "p05_full_pixel_diff": round(float(np.percentile(arr_full, 5)), 4),
        "median_full_pixel_diff": round(float(np.median(arr_full)), 4),
        "max_run_lt_05": int(max(run_lengths_05)),
        "mp4_timing": mp4_timing,
    }


def analyze_frame_parquets(parquet_paths: list[Path]) -> dict:
    total_rows = 0
    clean_non_spec_rows = 0
    static_rows = 0
    exact_zero_flow_rows = 0
    exact_zero_jerk_rows = 0
    static_flow_mags = []
    static_norm_mags = []
    dt_vals = []
    moving_log_jov = []
    all_kept_style_log_jov = []

    for p in parquet_paths:
        assert_no_cheat_path(p)
        df = pd.read_parquet(p)
        total_rows += len(df)

        # Frame-to-frame timestamp deltas
        ts = df["timestamp_s"].to_numpy(dtype=np.float64)
        if len(ts) > 1:
            dts = np.round(np.diff(ts), 6)
            dt_vals.extend(dts.tolist())

        # Clean non-spectator frames
        spec = df["spectator_segment"].to_numpy(dtype=bool) if "spectator_segment" in df.columns else np.zeros(len(df), dtype=bool)
        qpass = df["quality_gate_passed"].to_numpy(dtype=bool) if "quality_gate_passed" in df.columns else np.ones(len(df), dtype=bool)
        clean_mask = (~spec) & qpass
        sub = df[clean_mask]
        clean_non_spec_rows += len(sub)
        if len(sub) == 0:
            continue

        st = sub["static_period"].to_numpy(dtype=bool)
        fm = sub["flow_mag"].to_numpy(dtype=np.float64)
        nm = sub["norm_mag"].to_numpy(dtype=np.float64)
        jk = sub["clip_jerk"].to_numpy(dtype=np.float64)
        ljov = sub["clip_log_jerk_over_vel"].to_numpy(dtype=np.float64)

        static_rows += int(np.sum(st))
        exact_zero_flow_rows += int(np.sum(fm == 0.0))
        exact_zero_jerk_rows += int(np.sum(jk == 0.0))

        if np.any(st):
            static_flow_mags.append(fm[st])
            static_norm_mags.append(nm[st])
        if np.any(~st):
            moving_log_jov.append(ljov[~st])
        all_kept_style_log_jov.append(ljov)

    sfm = np.concatenate(static_flow_mags) if static_flow_mags else np.array([0.0])
    snm = np.concatenate(static_norm_mags) if static_norm_mags else np.array([0.0])
    mlj = np.concatenate(moving_log_jov) if moving_log_jov else np.array([0.0])
    alj = np.concatenate(all_kept_style_log_jov) if all_kept_style_log_jov else np.array([0.0])
    dt_counter = collections.Counter([round(x, 6) for x in dt_vals])

    return {
        "n_clips": len(parquet_paths),
        "total_flow_rows": total_rows,
        "clean_non_spectator_rows": clean_non_spec_rows,
        "static_period_share": round(static_rows / max(1, clean_non_spec_rows), 4),
        "exact_zero_flow_share": round(exact_zero_flow_rows / max(1, clean_non_spec_rows), 4),
        "exact_zero_jerk_share": round(exact_zero_jerk_rows / max(1, clean_non_spec_rows), 4),
        "static_frame_flow_mag_px": {
            "median": round(float(np.median(sfm)), 5),
            "iqr": round(float(np.percentile(sfm, 75) - np.percentile(sfm, 25)), 5),
            "mean": round(float(np.mean(sfm)), 5),
            "p95": round(float(np.percentile(sfm, 95)), 5),
            "frac_exact_zero": round(float(np.mean(sfm == 0.0)), 4),
        },
        "static_frame_norm_mag": {
            "median": round(float(np.median(snm)), 6),
            "iqr": round(float(np.percentile(snm, 75) - np.percentile(snm, 25)), 6),
            "mean": round(float(np.mean(snm)), 6),
            "p95": round(float(np.percentile(snm, 95)), 6),
        },
        "frame_log_jerk_over_vel": {
            "all_clean_frames_mean": round(float(np.mean(alj)), 4),
            "all_clean_frames_median": round(float(np.median(alj)), 4),
            "all_clean_frames_zero_frac": round(float(np.mean(alj == 0.0)), 4),
            "moving_frames_only_mean": round(float(np.mean(mlj)), 4),
            "moving_frames_only_median": round(float(np.median(mlj)), 4),
            "moving_frames_only_iqr": round(float(np.percentile(mlj, 75) - np.percentile(mlj, 25)), 4),
        },
        "timestamp_dt_s_distribution": {str(k): int(v) for k, v in sorted(dt_counter.items())},
    }


def simulate_duplicate_frame_effect_on_jov(comp_train_parquets: list[Path]) -> dict:
    """Test directly on competitive clean clips whether inserting duplicate frames (v[t]=0)
    or pausing static frames can produce d = -4.84 on 2s window clip_log_jerk_over_vel_mean."""
    V_FLOOR = 0.0005
    fps = 32.0
    win_len = 64
    hop_len = 32

    orig_win_means = []
    orig_win_stds = []
    telecine_50pct_means = []  # every 2nd frame duplicated -> v=0 on odd frames
    dup_25pct_means = []       # every 4th frame duplicated -> v=0
    zero_clamp_static_means = []  # clamp static_period frames (v < 0.0005) to exact v=0 (eliminating sub-floor noise!)
    zero_clamp_static_stds = []

    rng = np.random.default_rng(42)
    for p in comp_train_parquets:
        assert_no_cheat_path(p)
        df = pd.read_parquet(p)
        spec = df["spectator_segment"].to_numpy(dtype=bool)
        qpass = df["quality_gate_passed"].to_numpy(dtype=bool)
        if not np.all(qpass):
            continue
        v_orig = df["norm_mag"].to_numpy(dtype=np.float64)
        st = df["static_period"].to_numpy(dtype=bool)
        excl = df["exclude_window"].to_numpy(dtype=bool)

        def calc_ljov(v_arr: np.ndarray) -> np.ndarray:
            n = len(v_arr)
            acc = np.zeros(n, dtype=np.float64)
            acc[1:] = np.abs(np.diff(v_arr)) * fps
            jerk = np.zeros(n, dtype=np.float64)
            jerk[2:] = np.abs(np.diff(acc[1:])) * fps
            return np.log1p(jerk / np.maximum(v_arr, V_FLOOR))

        lj_orig = calc_ljov(v_orig)

        # Counterfactual 1: 50% regular telecine duplication (v=0 every 2nd frame, keeping moving_fraction >= 0.5 check on base)
        v_tele = v_orig.copy()
        v_tele[1::2] = 0.0
        lj_tele = calc_ljov(v_tele)

        # Counterfactual 2: 25% irregular duplicate frames
        v_dup25 = v_orig.copy()
        dup_idx = rng.choice(len(v_dup25), size=len(v_dup25) // 4, replace=False)
        v_dup25[dup_idx] = 0.0
        lj_dup25 = calc_ljov(v_dup25)

        # Counterfactual 3: Zero out sub-floor static frames (v[st] = 0.0), simulating zero-noise high-bitrate static periods!
        v_zstat = v_orig.copy()
        v_zstat[st] = 0.0
        lj_zstat = calc_ljov(v_zstat)

        for start in range(0, len(df) - win_len + 1, hop_len):
            sl = slice(start, start + win_len)
            if np.any(spec[sl]) or np.any(excl[sl]):
                continue
            if np.mean(~st[sl]) < 0.50:
                continue
            orig_win_means.append(float(np.mean(lj_orig[sl])))
            orig_win_stds.append(float(np.std(lj_orig[sl])))
            telecine_50pct_means.append(float(np.mean(lj_tele[sl])))
            dup_25pct_means.append(float(np.mean(lj_dup25[sl])))
            zero_clamp_static_means.append(float(np.mean(lj_zstat[sl])))
            zero_clamp_static_stds.append(float(np.std(lj_zstat[sl])))

    mu_c = float(np.mean(orig_win_means))
    sd_c = float(np.std(orig_win_means))
    mu_cs = float(np.mean(orig_win_stds))
    sd_cs = float(np.std(orig_win_stds))

    return {
        "n_windows_simulated": len(orig_win_means),
        "baseline_comp_train": {
            "mean": round(mu_c, 4),
            "median": round(float(np.median(orig_win_means)), 4),
            "std_across_windows": round(sd_c, 4),
            "within_win_std_median": round(float(np.median(orig_win_stds)), 4),
        },
        "counterfactual_50pct_telecine_dups": {
            "median": round(float(np.median(telecine_50pct_means)), 4),
            "induced_cohens_d_mean": round((float(np.mean(telecine_50pct_means)) - mu_c) / sd_c, 4),
        },
        "counterfactual_25pct_random_dups": {
            "median": round(float(np.median(dup_25pct_means)), 4),
            "induced_cohens_d_mean": round((float(np.mean(dup_25pct_means)) - mu_c) / sd_c, 4),
        },
        "counterfactual_zero_noise_on_static_frames": {
            "median": round(float(np.median(zero_clamp_static_means)), 4),
            "induced_cohens_d_mean": round((float(np.mean(zero_clamp_static_means)) - mu_c) / sd_c, 4),
            "within_win_std_median": round(float(np.median(zero_clamp_static_stds)), 4),
            "induced_cohens_d_std": round((float(np.mean(zero_clamp_static_stds)) - mu_cs) / sd_cs, 4),
        },
    }


def run_if_sensitivity(df_2s: pd.DataFrame, models_dir: Path) -> dict:
    cols = KINEMATIC_WITHOUT_ZSCORES
    csgo_dir = models_dir / "csgo_competitive"
    iso_model, preproc = load_model_and_preprocessor(csgo_dir, "2s_without_zscores", "isolation_forest", input_dim=20)
    with open(models_dir / "models_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    t1 = manifest["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]["thresholds"]["1pct"]
    t5 = manifest["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]["thresholds"]["5pct"]

    comp_train = df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "train")].copy()
    comp_val = df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "val")].copy()
    comp_test = df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "test")].copy()
    exp_df = df_2s[df_2s["domain"] == "csgo_expert"].copy()

    def quantiles_dict(arr: np.ndarray) -> dict:
        return {
            "n": int(len(arr)),
            "min": round(float(np.min(arr)), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    s_tr = compute_anomaly_scores("isolation_forest", iso_model, transform_data(comp_train, preproc))
    s_va = compute_anomaly_scores("isolation_forest", iso_model, transform_data(comp_val, preproc))
    s_te = compute_anomaly_scores("isolation_forest", iso_model, transform_data(comp_test, preproc))
    s_ex_base = compute_anomaly_scores("isolation_forest", iso_model, transform_data(exp_df, preproc))

    train_medians = {c: float(comp_train[c].median()) for c in cols}

    # Replace each feature in turn on expert windows with clean-train median
    per_feature_shifts = []
    for c in cols:
        mod_df = exp_df.copy()
        mod_df[c] = train_medians[c]
        s_mod = compute_anomaly_scores("isolation_forest", iso_model, transform_data(mod_df, preproc))
        delta = s_mod - s_ex_base
        per_feature_shifts.append({
            "feature": c,
            "train_median_substituted": round(train_medians[c], 5),
            "expert_original_median": round(float(exp_df[c].median()), 5),
            "mean_score_before": round(float(np.mean(s_ex_base)), 5),
            "mean_score_after": round(float(np.mean(s_mod)), 5),
            "mean_delta_score": round(float(np.mean(delta)), 5),
            "median_delta_score": round(float(np.median(delta)), 5),
            "p95_score_before": round(float(np.percentile(s_ex_base, 95)), 5),
            "p95_score_after": round(float(np.percentile(s_mod, 95)), 5),
            "flagged_1pct_after": int(np.sum(s_mod > t1)),
            "flagged_5pct_after": int(np.sum(s_mod > t5)),
        })

    per_feature_shifts.sort(key=lambda x: abs(x["mean_delta_score"]), reverse=True)

    # Also test grouped replacements: all log_jerk_over_vel + acc + jerk features replaced simultaneously
    group_tests = {}
    for gname, gcols in [
        ("log_jerk_over_vel_pair", ["clip_log_jerk_over_vel_mean", "clip_log_jerk_over_vel_std"]),
        ("all_acc_features", ["clip_acc_mean", "clip_acc_std", "clip_acc_p95"]),
        ("all_jerk_features", ["clip_jerk_mean", "clip_jerk_std", "clip_jerk_p95"]),
        ("all_acc_jerk_and_log_jov_8feat", [
            "clip_log_jerk_over_vel_mean", "clip_log_jerk_over_vel_std",
            "clip_acc_mean", "clip_acc_std", "clip_acc_p95",
            "clip_jerk_mean", "clip_jerk_std", "clip_jerk_p95",
        ]),
    ]:
        mod_df = exp_df.copy()
        for c in gcols:
            mod_df[c] = train_medians[c]
        s_mod = compute_anomaly_scores("isolation_forest", iso_model, transform_data(mod_df, preproc))
        group_tests[gname] = {
            "features_replaced": gcols,
            "mean_score_before": round(float(np.mean(s_ex_base)), 5),
            "mean_score_after": round(float(np.mean(s_mod)), 5),
            "mean_delta_score": round(float(np.mean(s_mod - s_ex_base)), 5),
            "p95_score_after": round(float(np.percentile(s_mod, 95)), 5),
            "flagged_1pct_after": int(np.sum(s_mod > t1)),
            "flagged_5pct_after": int(np.sum(s_mod > t5)),
        }

    return {
        "thresholds_20feat": {"1pct": round(t1, 4), "5pct": round(t5, 4)},
        "score_distributions": {
            "comp_train": quantiles_dict(s_tr),
            "comp_val": quantiles_dict(s_va),
            "comp_test": quantiles_dict(s_te),
            "csgo_expert": quantiles_dict(s_ex_base),
        },
        "single_feature_replacement_on_expert": per_feature_shifts,
        "group_feature_replacement_on_expert": group_tests,
    }


def main():
    manifest_csv = repo_root / "data" / "derived" / "manifest.csv"
    clean_2s_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    assert_no_cheat_path(manifest_csv)
    assert_no_cheat_path(clean_2s_path)

    m_df = pd.read_csv(manifest_csv)
    df_2s = pd.read_parquet(clean_2s_path)

    # Identify clean competitive train stems vs expert stems
    comp_train_stems = sorted(df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "train")]["source_stem"].unique().tolist())
    exp_stems = sorted(df_2s[df_2s["domain"] == "csgo_expert"]["source_stem"].unique().tolist())

    video_dir = repo_root / "csgo_competitive_dataset" / "data" / "data"
    feat_exp_dir = repo_root / "data" / "derived" / "features" / "full_with_detector" / "csgo_expert"
    feat_comp_dir = repo_root / "data" / "derived" / "features" / "full_with_detector" / "csgo_competitive"

    # 1. Container & MP4 stts/bitrate across ALL 13 expert MP4s and ALL 198 competitive train MP4s
    print("1. Auditing MP4 stts/container/bitrate across all 13 expert & 198 competitive train MP4s...")
    exp_mp4_paths = [video_dir / f"{s}.mp4" for s in exp_stems if (video_dir / f"{s}.mp4").exists()]
    comp_train_mp4_paths = [video_dir / f"{s}.mp4" for s in comp_train_stems if (video_dir / f"{s}.mp4").exists()]

    comp_bitrates = []
    comp_cfr_flags = []
    comp_timescales = set()
    comp_dt_ms_all = collections.Counter()
    for vp in comp_train_mp4_paths:
        assert_no_cheat_path(vp)
        stts = parse_mp4_stts_and_mdhd(vp)
        comp_cfr_flags.append(stts["is_strict_cfr"])
        comp_timescales.add(stts["timescale"])
        for k, cnt in stts["dt_ms_distribution"].items():
            comp_dt_ms_all[k] += cnt
        row_m = m_df[m_df["video_path"].astype(str).str.endswith(vp.name)]
        dur = float(row_m["duration_s"].iloc[0]) if len(row_m) > 0 else 1.0
        comp_bitrates.append((vp.stat().st_size * 8.0 / 1000.0) / dur)

    # Full pixel-level duplicate & ROI diff probe on ALL 13 expert MP4s and 30 deterministic evenly-spaced competitive train MP4s
    print("2. Decoding all 13 expert MP4s and 30 evenly-spaced competitive train MP4s for pixel-duplicate & ROI noise check...")
    exp_vid_probes = [probe_video_duplicates_and_static(vp) for vp in exp_mp4_paths]
    sample_idx = np.linspace(0, len(comp_train_mp4_paths) - 1, 30, dtype=int)
    comp_sample_probes = [probe_video_duplicates_and_static(comp_train_mp4_paths[i]) for i in sample_idx]

    def summarize_probes(probes: list[dict]) -> dict:
        keys = [
            "bitrate_kbps",
            "dup_exact_zero_frac",
            "dup_lt_01_frac",
            "dup_lt_05_frac",
            "roi_dup_exact_zero_frac",
            "roi_dup_lt_01_frac",
            "roi_dup_lt_05_frac",
            "mean_full_pixel_diff",
            "p05_full_pixel_diff",
            "median_full_pixel_diff",
        ]
        out = {"n_videos_decoded": len(probes)}
        for k in keys:
            vals = [p[k] for p in probes]
            out[k] = {
                "mean": round(float(np.mean(vals)), 5),
                "median": round(float(np.median(vals)), 5),
                "min": round(float(np.min(vals)), 5),
                "max": round(float(np.max(vals)), 5),
            }
        out["max_run_lt_05_overall"] = int(max(p["max_run_lt_05"] for p in probes))
        out["all_strict_cfr_stts"] = bool(all(p["mp4_timing"]["is_strict_cfr"] for p in probes))
        out["timescales"] = sorted(list({p["mp4_timing"]["timescale"] for p in probes}))
        dt_agg = collections.Counter()
        for p in probes:
            for dk, dv in p["mp4_timing"]["dt_ms_distribution"].items():
                dt_agg[dk] += dv
        out["stts_dt_ms_distribution"] = dict(dt_agg)
        return out

    # 3. Frame-level parquet audit across ALL 13 expert parquets and ALL 198 competitive train parquets
    print("3. Auditing all 13 expert frame parquets and all 198 competitive train frame parquets...")
    exp_parquets = sorted(feat_exp_dir.glob("*.parquet"))
    comp_train_parquets = [feat_comp_dir / f"{s}_features.parquet" for s in comp_train_stems if (feat_comp_dir / f"{s}_features.parquet").exists()]

    exp_parquet_summary = analyze_frame_parquets(exp_parquets)
    comp_parquet_summary = analyze_frame_parquets(comp_train_parquets)

    # Also check clip_log_jerk_over_vel inside KEPT 2s windows specifically!
    print("4. Running counterfactual simulation on competitive train parquets...")
    sim_res = simulate_duplicate_frame_effect_on_jov(comp_train_parquets)

    # Manifest container metadata summary
    m_exp = m_df[m_df["subset"] == "csgo_expert"]
    m_comp = m_df[(m_df["subset"] == "csgo_competitive") & (m_df["video_path"].apply(lambda x: Path(str(x)).stem in set(comp_train_stems)))]

    container_comparison = {
        "csgo_expert_all_13": {
            "n_clips": len(m_exp),
            "codecs": sorted(m_exp["codec"].astype(str).unique().tolist()),
            "pix_fmts": sorted(m_exp["pix_fmt"].astype(str).unique().tolist()),
            "resolutions": sorted((m_exp["width"].astype(str) + "x" + m_exp["height"].astype(str)).unique().tolist()),
            "fps_values": sorted(m_exp["fps"].unique().tolist()),
            "has_audio_share": round(float(m_exp["has_audio"].mean()), 4),
            "pts_delta_min_s": float(m_exp["pts_delta_min_s"].min()),
            "pts_delta_max_s": float(m_exp["pts_delta_max_s"].max()),
            "bitrate_kbps_median": round(float(np.median([p["bitrate_kbps"] for p in exp_vid_probes])), 2),
            "bitrate_kbps_iqr": round(float(np.percentile([p["bitrate_kbps"] for p in exp_vid_probes], 75) - np.percentile([p["bitrate_kbps"] for p in exp_vid_probes], 25)), 2),
        },
        "csgo_competitive_train_all_190": {
            "n_clips": len(comp_train_mp4_paths),
            "codecs": sorted(m_comp["codec"].astype(str).unique().tolist()),
            "pix_fmts": sorted(m_comp["pix_fmt"].astype(str).unique().tolist()),
            "resolutions": sorted((m_comp["width"].astype(str) + "x" + m_comp["height"].astype(str)).unique().tolist()),
            "fps_values": sorted(m_comp["fps"].unique().tolist()),
            "has_audio_share": round(float(m_comp["has_audio"].mean()), 4),
            "pts_delta_min_s": float(m_comp["pts_delta_min_s"].min()),
            "pts_delta_max_s": float(m_comp["pts_delta_max_s"].max()),
            "all_190_strict_cfr_stts": bool(all(comp_cfr_flags)),
            "all_190_timescales": sorted(list(comp_timescales)),
            "all_190_stts_dt_ms": dict(comp_dt_ms_all),
            "bitrate_kbps_median": round(float(np.median(comp_bitrates)), 2),
            "bitrate_kbps_iqr": round(float(np.percentile(comp_bitrates, 75) - np.percentile(comp_bitrates, 25)), 2),
        },
    }

    # 5. Isolation Forest sensitivity (Task 4)
    print("5. Running 20-feature Isolation Forest sensitivity analysis...")
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    if_sens = run_if_sensitivity(df_2s, models_dir)

    out_json = repo_root / "reports" / "week6" / "closeout2_expert_artifact_and_if_sensitivity.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "container_comparison": container_comparison,
                "video_pixel_probe_expert_13": summarize_probes(exp_vid_probes),
                "video_pixel_probe_comp_train_sample_30": summarize_probes(comp_sample_probes),
                "frame_parquet_expert_13": exp_parquet_summary,
                "frame_parquet_comp_train": comp_parquet_summary,
                "duplicate_and_static_counterfactual_simulation": sim_res,
                "isolation_forest_sensitivity_20feat": if_sens,
            },
            f,
            indent=2,
        )
    print(f"Saved expert artifact & IF sensitivity audit to {out_json}")


if __name__ == "__main__":
    main()

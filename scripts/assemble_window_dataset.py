"""scripts/assemble_window_dataset.py
Week 4: Assemble Clean-Data Window Datasets (2s and 4s windows with 50% overlap).

Specifications:
  - Windows created in seconds (not frames): 2.0s (1.0s hop) and 4.0s (2.0s hop).
  - Window exclusion rule:
      exclude = (any frame exclude_window) | (clip failed quality gate) | (window moving frames < 50%)
  - Metadata: domain, game, clip_id, match_id, round_id, player_id, teammate_ambiguity, fps, window bounds.
  - Split annotations:
      Default Plan A (train/val/test), LOMO Fold 1, LOMO Fold 2, LOMO Fold 3.
  - Tier-1 Kinematic Features:
      clip_log_jerk_over_vel, clip_acc, clip_jerk, clip_peak_over_med, clip_max_over_med,
      clip_zscore_vel, clip_zscore_dx, clip_zscore_dy, norm_med_dx, norm_med_dy, norm_mag,
      nominal_ang_speed_deg_s, reversal_rate_per_sec.
  - Missingness-Aware Target Features:
      head_source fractions (detected, estimated, none), target_presence_share,
      target_dist_mean_present, target_dist_p95_present, target_ang_speed_present, nominal_target_ang_deg_mean.
  - Outputs:
      data/derived/windows/windows_2s.parquet
      data/derived/windows/windows_4s.parquet
      reports/week4/window_dataset_summary.json
"""

from __future__ import annotations

import datetime
import json
import math
import pathlib
import re
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

FEATURES_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"
OUT_DIR = _REPO_ROOT / "data" / "derived" / "windows"
OUT_REPORT = _REPO_ROOT / "reports" / "week4" / "window_dataset_summary.json"

MANIFEST_PATH = _REPO_ROOT / "data" / "derived" / "manifest.csv"

# CS:GO Pattern
CSGO_PATTERN = re.compile(
    r"^(?P<match>g\d+-[a-z]-\d+_[a-z0-9_]+)_(?P<round>round\d+)_(?P<side>[a-z]+)_tick_(?P<t1>\d+)_(?P<t2>\d+)_player_(?P<player>\d+)"
)


def get_split_assignments(clip_stem: str, domain: str) -> dict:
    splits = {
        "default_split": "train",
        "lomo_fold1": "train",
        "lomo_fold2": "train",
        "lomo_fold3": "train",
        "match_id": "none",
        "round_id": "none",
        "player_id": "none",
    }

    if domain == "csgo_competitive":
        m = CSGO_PATTERN.match(clip_stem)
        if m:
            mid = m.group("match")
            rid = f"{mid}_{m.group('round')}"
            pid = m.group("player")
        else:
            mid = "g151-c-20220403132450318523519_de_dust2"
            rid = "unlabeled_round"
            pid = "unlabeled_player"

        splits["match_id"] = mid
        splits["round_id"] = rid
        splits["player_id"] = pid

        # Default Plan A:
        # Train: Match 1 (0408101229) + Match 4 (0408093547) + Match 5 (0403132450)
        # Val: Match 2 (0402212855)
        # Test: Match 3 (0402174753)
        if "20220402212855368210429" in mid:
            splits["default_split"] = "val"
        elif "20220402174753329929803" in mid:
            splits["default_split"] = "test"
        else:
            splits["default_split"] = "train"

        # LOMO Fold 1: Test = M3, Val = M2, Train = M1 + S1 + S2
        if "20220402174753329929803" in mid:
            splits["lomo_fold1"] = "test"
        elif "20220402212855368210429" in mid:
            splits["lomo_fold1"] = "val"
        else:
            splits["lomo_fold1"] = "train"

        # LOMO Fold 2: Test = M2, Val = M1, Train = M3 + S1 + S2
        if "20220402212855368210429" in mid:
            splits["lomo_fold2"] = "test"
        elif "20220408101229287323360" in mid:
            splits["lomo_fold2"] = "val"
        else:
            splits["lomo_fold2"] = "train"

        # LOMO Fold 3: Test = M1, Val = M3, Train = M2 + S1 + S2
        if "20220408101229287323360" in mid:
            splits["lomo_fold3"] = "test"
        elif "20220402174753329929803" in mid:
            splits["lomo_fold3"] = "val"
        else:
            splits["lomo_fold3"] = "train"

    elif domain == "csgo_expert":
        # CS:GO expert: evaluation-only benchmark
        splits["match_id"] = clip_stem
        splits["round_id"] = clip_stem
        splits["player_id"] = "expert_aim"
        splits["default_split"] = "eval_only"
        splits["lomo_fold1"] = "eval_only"
        splits["lomo_fold2"] = "eval_only"
        splits["lomo_fold3"] = "eval_only"

    elif domain == "valorant":
        splits["match_id"] = "valorant_capture"
        splits["round_id"] = clip_stem
        splits["player_id"] = "val_player_01"
        # Split strictly by temporal recording session (8 sessions)
        # Parse timestamp from stem: clip_<idx>_<ts_ms>
        ts_match = re.search(r"_(\d{13})$", clip_stem)
        ts = int(ts_match.group(1)) if ts_match else 0

        # Session boundaries:
        # Sessions 1-5 (59 clips): ts <= 1767961541256 -> train
        # Sessions 6-7 (14 clips): 1767991086461 <= ts <= 1768000819555 -> val
        # Session 8 (53 clips): ts >= 1768092397105 -> test
        if ts >= 1768092397105:
            splits["default_split"] = "test"
        elif ts >= 1767991086461:
            splits["default_split"] = "val"
        else:
            splits["default_split"] = "train"

        splits["lomo_fold1"] = splits["default_split"]
        splits["lomo_fold2"] = splits["default_split"]
        splits["lomo_fold3"] = splits["default_split"]

    elif domain == "teapearce":
        # TeaPearce benchmark aim: separate domain (must be modelled per-domain)
        splits["match_id"] = "teapearce_drill"
        splits["round_id"] = clip_stem
        splits["player_id"] = "tp_player_01"
        # Split by file index (45 files)
        # Files 1-30: train (30 files)
        # Files 31-37: val (7 files)
        # Files 38-45: test (8 files)
        num_match = re.search(r"expert_(\d+)", clip_stem)
        file_num = int(num_match.group(1)) if num_match else 0
        if file_num >= 38:
            splits["default_split"] = "test"
        elif file_num >= 31:
            splits["default_split"] = "val"
        else:
            splits["default_split"] = "train"

        splits["lomo_fold1"] = splits["default_split"]
        splits["lomo_fold2"] = splits["default_split"]
        splits["lomo_fold3"] = splits["default_split"]

    return splits


def extract_windows_for_clip(
    df: pd.DataFrame,
    domain: str,
    window_s: float,
    hop_s: float,
) -> tuple[list[dict], dict]:
    n_frames = len(df)
    if n_frames < 3:
        return [], {
            "total_candidate": 0,
            "kept": 0,
            "net_excluded": 0,
            "rule_gate_fail": 0,
            "rule_spectator_exclude": 0,
            "rule_low_motion": 0,
            "primary_gate_fail": 0,
            "primary_spectator": 0,
            "primary_low_motion": 0,
        }

    timestamps = df["timestamp_s"].to_numpy()
    t_start = timestamps[0]
    t_end = timestamps[-1]

    clip_id = str(df["clip_id"].iloc[0])
    source_stem = str(df["source_stem"].iloc[0]) if "source_stem" in df.columns else clip_id
    game = str(df["game"].iloc[0]) if "game" in df.columns else ("csgo" if "csgo" in domain else "valorant")
    fps = float(df["fps"].iloc[0]) if "fps" in df.columns else 32.0

    teammate_amb = bool(df["teammate_ambiguity"].iloc[0]) if "teammate_ambiguity" in df.columns else False
    gate_passed = bool(df["quality_gate_passed"].iloc[0]) if "quality_gate_passed" in df.columns else True
    split_info = get_split_assignments(source_stem, domain)

    static_mask = df["static_period"].to_numpy(dtype=bool) if "static_period" in df.columns else np.zeros(n_frames, dtype=bool)
    exclude_mask = df["exclude_window"].to_numpy(dtype=bool) if "exclude_window" in df.columns else np.zeros(n_frames, dtype=bool)

    # Arrays for features
    log_jov = df["clip_log_jerk_over_vel"].to_numpy(dtype=float) if "clip_log_jerk_over_vel" in df.columns else np.zeros(n_frames)
    acc = df["clip_acc"].to_numpy(dtype=float) if "clip_acc" in df.columns else np.zeros(n_frames)
    jerk = df["clip_jerk"].to_numpy(dtype=float) if "clip_jerk" in df.columns else np.zeros(n_frames)
    peak_om = df["clip_peak_over_med"].to_numpy(dtype=float) if "clip_peak_over_med" in df.columns else np.zeros(n_frames)
    max_om = float(df["clip_max_over_med"].iloc[0]) if "clip_max_over_med" in df.columns else np.nan

    z_vel = df["clip_zscore_vel"].to_numpy(dtype=float) if "clip_zscore_vel" in df.columns else np.zeros(n_frames)
    z_dx = df["clip_zscore_dx"].to_numpy(dtype=float) if "clip_zscore_dx" in df.columns else np.zeros(n_frames)
    z_dy = df["clip_zscore_dy"].to_numpy(dtype=float) if "clip_zscore_dy" in df.columns else np.zeros(n_frames)

    norm_dx = df["norm_med_dx"].to_numpy(dtype=float) if "norm_med_dx" in df.columns else np.zeros(n_frames)
    norm_dy = df["norm_med_dy"].to_numpy(dtype=float) if "norm_med_dy" in df.columns else np.zeros(n_frames)
    norm_mag = df["norm_mag"].to_numpy(dtype=float) if "norm_mag" in df.columns else np.zeros(n_frames)
    ang_speed = df["nominal_ang_speed_deg_s"].to_numpy(dtype=float) if "nominal_ang_speed_deg_s" in df.columns else np.zeros(n_frames)

    h_sources = df["head_source"].to_numpy() if "head_source" in df.columns else np.array(["none"] * n_frames)
    tgt_presence = df["target_presence_share"].to_numpy(dtype=float) if "target_presence_share" in df.columns else np.zeros(n_frames)
    tgt_dist_mean = df["target_dist_mean_present"].to_numpy(dtype=float) if "target_dist_mean_present" in df.columns else np.full(n_frames, np.nan)
    tgt_dist_raw = df["norm_target_dist"].to_numpy(dtype=float) if "norm_target_dist" in df.columns else np.full(n_frames, np.nan)
    tgt_ang_speed = df["target_ang_speed_present"].to_numpy(dtype=float) if "target_ang_speed_present" in df.columns else np.full(n_frames, np.nan)
    tgt_ang_deg = df["nominal_target_ang_deg"].to_numpy(dtype=float) if "nominal_target_ang_deg" in df.columns else np.full(n_frames, np.nan)

    # Window sliding loop
    w_start = t_start
    kept_windows = []

    stats = {
        "total_candidate": 0,
        "kept": 0,
        "net_excluded": 0,
        # Independent rule counts (can overlap)
        "rule_gate_fail": 0,
        "rule_spectator_exclude": 0,
        "rule_low_motion": 0,
        # Hierarchical primary exclusion reason
        "primary_gate_fail": 0,
        "primary_spectator": 0,
        "primary_low_motion": 0,
    }

    while w_start + window_s <= t_end + 0.001:
        w_end = w_start + window_s
        stats["total_candidate"] += 1

        # Frame slice indices
        in_slice = np.where((timestamps >= w_start) & (timestamps <= w_end))[0]
        if len(in_slice) < max(3, int(round(window_s * fps * 0.40))):
            w_start += hop_s
            continue

        # Evaluate rules independently
        has_gate_fail = not gate_passed
        has_spectator = bool(np.any(exclude_mask[in_slice]))
        moving_frac = 1.0 - float(np.mean(static_mask[in_slice]))
        has_low_motion = bool(moving_frac < 0.50)

        if has_gate_fail:
            stats["rule_gate_fail"] += 1
        if has_spectator:
            stats["rule_spectator_exclude"] += 1
        if has_low_motion:
            stats["rule_low_motion"] += 1

        # Check exclusion rule: exclude_window | failed gate | moving frames < 50%
        if has_gate_fail or has_spectator or has_low_motion:
            stats["net_excluded"] += 1
            if has_gate_fail:
                stats["primary_gate_fail"] += 1
            elif has_spectator:
                stats["primary_spectator"] += 1
            else:
                stats["primary_low_motion"] += 1
            w_start += hop_s
            continue

        # Kept window! Compute aggregated features
        stats["kept"] += 1
        n_slice = len(in_slice)

        # Reversal rate per second in window
        dx_slice = norm_dx[in_slice]
        sign_changes = np.sum((dx_slice[:-1] * dx_slice[1:]) < 0)
        rev_rate = round(float(sign_changes / window_s), 3)

        # Head source distribution
        hs_slice = h_sources[in_slice]
        frac_det = round(float(np.mean(hs_slice == "detected")), 4)
        frac_est = round(float(np.mean(hs_slice == "estimated")), 4)
        frac_none = round(float(np.mean(hs_slice == "none")), 4)

        # Target features strictly on present frames
        present_mask = (hs_slice != "none")
        if np.any(present_mask):
            t_dist_slice = tgt_dist_raw[in_slice][present_mask]
            t_dist_mean_val = round(float(np.nanmean(t_dist_slice)), 5)
            t_dist_p95_val = round(float(np.nanpercentile(t_dist_slice, 95)), 5)
            t_ang_slice = tgt_ang_deg[in_slice][present_mask]
            t_ang_mean_val = round(float(np.nanmean(t_ang_slice)), 3)
        else:
            t_dist_mean_val = np.nan
            t_dist_p95_val = np.nan
            t_ang_mean_val = np.nan

        ang_spd_slice = tgt_ang_speed[in_slice]
        valid_spd = ang_spd_slice[~np.isnan(ang_spd_slice)]
        ang_spd_mean = round(float(np.mean(valid_spd)), 3) if len(valid_spd) > 0 else np.nan

        win_rec = {
            "clip_id": clip_id,
            "source_stem": source_stem,
            "domain": domain,
            "game": game,
            "fps": fps,
            "window_duration_s": round(window_s, 1),
            "window_start_s": round(w_start, 3),
            "window_end_s": round(w_end, 3),
            "n_frames": n_slice,
            "moving_fraction": round(moving_frac, 4),
            # Split assignments
            "default_split": split_info["default_split"],
            "lomo_fold1": split_info["lomo_fold1"],
            "lomo_fold2": split_info["lomo_fold2"],
            "lomo_fold3": split_info["lomo_fold3"],
            "match_id": split_info["match_id"],
            "round_id": split_info["round_id"],
            "player_id": split_info["player_id"],
            "teammate_ambiguity": teammate_amb,
            # Tier-1 Kinematic Features
            "clip_log_jerk_over_vel_mean": round(float(np.mean(log_jov[in_slice])), 4),
            "clip_log_jerk_over_vel_std": round(float(np.std(log_jov[in_slice])), 4),
            "clip_acc_mean": round(float(np.mean(acc[in_slice])), 4),
            "clip_acc_std": round(float(np.std(acc[in_slice])), 4),
            "clip_acc_p95": round(float(np.percentile(acc[in_slice], 95)), 4),
            "clip_jerk_mean": round(float(np.mean(jerk[in_slice])), 4),
            "clip_jerk_std": round(float(np.std(jerk[in_slice])), 4),
            "clip_jerk_p95": round(float(np.percentile(jerk[in_slice], 95)), 4),
            "clip_peak_over_med_mean": round(float(np.mean(peak_om[in_slice])), 4),
            "clip_peak_over_med_p95": round(float(np.percentile(peak_om[in_slice], 95)), 4),
            "clip_max_over_med": round(max_om, 4),
            "clip_zscore_vel_mean": round(float(np.mean(z_vel[in_slice])), 4),
            "clip_zscore_vel_std": round(float(np.std(z_vel[in_slice])), 4),
            "clip_zscore_dx_mean": round(float(np.mean(z_dx[in_slice])), 4),
            "clip_zscore_dy_mean": round(float(np.mean(z_dy[in_slice])), 4),
            "norm_med_dx_mean": round(float(np.mean(norm_dx[in_slice])), 5),
            "norm_med_dy_mean": round(float(np.mean(norm_dy[in_slice])), 5),
            "norm_mag_mean": round(float(np.mean(norm_mag[in_slice])), 5),
            "norm_mag_std": round(float(np.std(norm_mag[in_slice])), 5),
            "norm_mag_p95": round(float(np.percentile(norm_mag[in_slice], 95)), 5),
            "nominal_ang_speed_mean": round(float(np.mean(ang_speed[in_slice])), 3),
            "nominal_ang_speed_median": round(float(np.median(ang_speed[in_slice])), 3),
            "nominal_ang_speed_p95": round(float(np.percentile(ang_speed[in_slice], 95)), 3),
            "reversal_rate_per_sec": rev_rate,
            # Missingness-Aware Target Features
            "head_source_detected_frac": frac_det,
            "head_source_estimated_frac": frac_est,
            "head_source_none_frac": frac_none,
            "target_presence_share": round(float(np.mean(tgt_presence[in_slice])), 4),
            "target_dist_mean_present": t_dist_mean_val,
            "target_dist_p95_present": t_dist_p95_val,
            "target_ang_speed_present": ang_spd_mean,
            "nominal_target_ang_deg_mean": t_ang_mean_val,
        }
        kept_windows.append(win_rec)
        w_start += hop_s

    return kept_windows, stats


def build_window_datasets():
    print("=" * 85)
    print("Assembling Clean-Data Window Datasets (2s and 4s windows with 50% overlap)")
    print("  Exclusion Rule: exclude_window | clip failed quality gate | moving frames < 50%")
    print("=" * 85)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    domains = ["valorant", "teapearce", "csgo_expert", "csgo_competitive"]

    configs = [
        {"win_s": 2.0, "hop_s": 1.0, "out_p": OUT_DIR / "windows_2s.parquet"},
        {"win_s": 4.0, "hop_s": 2.0, "out_p": OUT_DIR / "windows_4s.parquet"},
    ]

    dataset_summary = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "exclusion_rule": "exclude_window | (~quality_gate_passed) | (moving_frames_pct < 0.50)",
        "window_configurations": {},
    }

    for cfg in configs:
        win_s = cfg["win_s"]
        hop_s = cfg["hop_s"]
        out_p = cfg["out_p"]

        print(f"\nProcessing Window Duration: {win_s}s (Hop: {hop_s}s)...")
        all_windows = []
        domain_stats = {
            d: {
                "total_candidate": 0,
                "kept": 0,
                "net_excluded": 0,
                "rule_gate_fail": 0,
                "rule_spectator_exclude": 0,
                "rule_low_motion": 0,
                "primary_gate_fail": 0,
                "primary_spectator": 0,
                "primary_low_motion": 0,
            }
            for d in domains
        }

        for dom in domains:
            files = sorted(list((FEATURES_DIR / dom).glob("*.parquet")))
            for p in files:
                df = pd.read_parquet(p)
                wins, s = extract_windows_for_clip(df, dom, win_s, hop_s)
                all_windows.extend(wins)
                for k in domain_stats[dom]:
                    domain_stats[dom][k] += s[k]

        df_wins = pd.DataFrame(all_windows)
        df_wins.to_parquet(out_p, index=False)
        print(f"  Saved {len(df_wins):,} valid windows to: {out_p.name} ({round(out_p.stat().st_size / (1024*1024), 2)} MB)")

        # Detailed breakdown per domain, split, and fold
        summary_by_domain = {}
        for dom, s in domain_stats.items():
            tot = max(s["total_candidate"], 1)
            summary_by_domain[dom] = {
                "total_candidate_windows": s["total_candidate"],
                "kept_windows": s["kept"],
                "kept_pct": round(s["kept"] / tot * 100, 2),
                "excluded_total": s["net_excluded"],
                "excluded_pct": round(s["net_excluded"] / tot * 100, 2),
                # Independent rule occurrence shares (% of candidates triggering rule)
                "rule_shares_independent": {
                    "rule_gate_fail_pct": round(s["rule_gate_fail"] / tot * 100, 2),
                    "rule_spectator_exclude_pct": round(s["rule_spectator_exclude"] / tot * 100, 2),
                    "rule_low_motion_pct": round(s["rule_low_motion"] / tot * 100, 2),
                    "rule_gate_fail_count": s["rule_gate_fail"],
                    "rule_spectator_exclude_count": s["rule_spectator_exclude"],
                    "rule_low_motion_count": s["rule_low_motion"],
                },
                # Mutually exclusive primary cause
                "primary_exclusion_cause": {
                    "primary_gate_fail_pct": round(s["primary_gate_fail"] / tot * 100, 2),
                    "primary_spectator_pct": round(s["primary_spectator"] / tot * 100, 2),
                    "primary_low_motion_pct": round(s["primary_low_motion"] / tot * 100, 2),
                    "primary_gate_fail_count": s["primary_gate_fail"],
                    "primary_spectator_count": s["primary_spectator"],
                    "primary_low_motion_count": s["primary_low_motion"],
                },
            }

        # Breakdown by splits
        def count_splits(col_name: str) -> dict:
            return df_wins[col_name].value_counts().to_dict() if col_name in df_wins.columns else {}

        split_counts = {
            "default_plan_a": count_splits("default_split"),
            "lomo_fold1": count_splits("lomo_fold1"),
            "lomo_fold2": count_splits("lomo_fold2"),
            "lomo_fold3": count_splits("lomo_fold3"),
        }

        # CS:GO competitive specific breakdown
        csgo_comp_wins = df_wins[df_wins["domain"] == "csgo_competitive"]
        csgo_comp_splits = {
            "default_plan_a": csgo_comp_wins["default_split"].value_counts().to_dict(),
            "lomo_fold1": csgo_comp_wins["lomo_fold1"].value_counts().to_dict(),
            "lomo_fold2": csgo_comp_wins["lomo_fold2"].value_counts().to_dict(),
            "lomo_fold3": csgo_comp_wins["lomo_fold3"].value_counts().to_dict(),
        }

        dataset_summary["window_configurations"][f"{int(win_s)}s_windows"] = {
            "window_duration_s": win_s,
            "hop_duration_s": hop_s,
            "output_parquet": str(out_p),
            "file_size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
            "total_kept_windows": len(df_wins),
            "domain_summary": summary_by_domain,
            "all_domains_split_counts": split_counts,
            "csgo_competitive_split_counts": csgo_comp_splits,
        }

    # Add CS:GO competitive folds and splits summary (clip, frame, and player counts)
    dataset_summary["csgo_competitive_folds_summary"] = {
        "description": "Leave-One-Match-Out (LOMO) cross-validation folds and Plan A default split on CS:GO competitive (355 clips, 612,690 decoded frames, 612,335 flow rows, 22 player groups across 5 matches). Single-clip matches S1 and S2 always assigned to Train.",
        "frame_counts_reconciliation": {
            "decoded_video_frames_manifest": {
                "M1": 332825,
                "M2": 199278,
                "M3": 78634,
                "S1": 1454,
                "S2": 499,
                "total": 612690
            },
            "flow_feature_rows_parquet": {
                "M1": 332629,
                "M2": 199181,
                "M3": 78574,
                "S1": 1453,
                "S2": 498,
                "total": 612335
            },
            "explanation": "Flow vectors are calculated between consecutive frame pairs, yielding N-1 flow rows for N decoded frames per clip across all 355 clips (612,690 - 355 = 612,335). The earlier draft note of (335,849 / 172,323 / 102,126) was an unverified scratch allocation; decoded frames are 332,825 / 199,278 / 78,634."
        },
        "matches": {
            "M1": {"match_id": "g151-c-20220408101229287323360_de_dust2", "clips": 196, "decoded_frames": 332825, "flow_frames": 332629, "players": 10},
            "M2": {"match_id": "g151-c-20220402212855368210429_de_dust2", "clips": 97, "decoded_frames": 199278, "flow_frames": 199181, "players": 6},
            "M3": {"match_id": "g151-n-20220402174753329929803_de_dust2", "clips": 60, "decoded_frames": 78634, "flow_frames": 78574, "players": 4},
            "S1": {"match_id": "g151-c-20220408093547288403881_de_dust2", "clips": 1, "decoded_frames": 1454, "flow_frames": 1453, "players": 1},
            "S2": {"match_id": "g151-c-20220403132450318523519_de_dust2", "clips": 1, "decoded_frames": 499, "flow_frames": 498, "players": 1},
        },
        "default_plan_a": {
            "train": {"matches": ["M1", "S1", "S2"], "clips": 198, "clips_pct": 55.77, "decoded_frames": 334778, "flow_frames": 334580, "players": 12},
            "val": {"matches": ["M2"], "clips": 97, "clips_pct": 27.32, "decoded_frames": 199278, "flow_frames": 199181, "players": 6},
            "test": {"matches": ["M3"], "clips": 60, "clips_pct": 16.90, "decoded_frames": 78634, "flow_frames": 78574, "players": 4},
        },
        "lomo_fold1": {
            "description": "Hold out M3 as Test, M2 as Val, M1+S1+S2 as Train",
            "train": {"clips": 198, "decoded_frames": 334778, "flow_frames": 334580, "players": 12},
            "val": {"clips": 97, "decoded_frames": 199278, "flow_frames": 199181, "players": 6},
            "test": {"clips": 60, "decoded_frames": 78634, "flow_frames": 78574, "players": 4},
        },
        "lomo_fold2": {
            "description": "Hold out M2 as Test, M1 as Val, M3+S1+S2 as Train",
            "train": {"clips": 62, "decoded_frames": 80587, "flow_frames": 80525, "players": 6},
            "val": {"clips": 196, "decoded_frames": 332825, "flow_frames": 332629, "players": 10},
            "test": {"clips": 97, "decoded_frames": 199278, "flow_frames": 199181, "players": 6},
        },
        "lomo_fold3": {
            "description": "Hold out M1 as Test, M3 as Val, M2+S1+S2 as Train",
            "train": {"clips": 99, "decoded_frames": 201231, "flow_frames": 201132, "players": 8},
            "val": {"clips": 60, "decoded_frames": 78634, "flow_frames": 78574, "players": 4},
            "test": {"clips": 196, "decoded_frames": 332825, "flow_frames": 332629, "players": 10},
        },
    }

    # Valorant session-based splits documentation
    dataset_summary["valorant_splits_summary"] = {
        "description": "Valorant dataset split strictly by 8 temporal recording sessions (zero temporal leakage).",
        "total_clips": 126,
        "total_decoded_frames": 143306,
        "total_flow_frames": 143180,
        "splits": {
            "train": {"sessions": [1, 2, 3, 4, 5], "clips": 59, "clips_pct": 46.83},
            "val": {"sessions": [6, 7], "clips": 14, "clips_pct": 11.11},
            "test": {"sessions": [8], "clips": 53, "clips_pct": 42.06}
        }
    }

    # TeaPearce file-based splits documentation & domain boundary statement
    dataset_summary["teapearce_splits_summary"] = {
        "description": "TeaPearce dataset split strictly by file index across 45 HDF5-derived files.",
        "domain_boundary_note": "TeaPearce is a separate domain (2D benchmark target clicking, 16 fps, 280x150, 0.032-0.035 deg/count empirical calibration). It must be modelled per domain and never naively pooled with in-game 3D tactical FPS footage.",
        "total_files": 45,
        "total_flow_frames": 44955,
        "splits": {
            "train": {"files_range": "expert_1 to expert_30", "files_count": 30, "files_pct": 66.67},
            "val": {"files_range": "expert_31 to expert_37", "files_count": 7, "files_pct": 15.56},
            "test": {"files_range": "expert_38 to expert_45", "files_count": 8, "files_pct": 17.78}
        }
    }

    # CS:GO expert evaluation-only documentation
    dataset_summary["csgo_expert_summary"] = {
        "description": "CS:GO expert aim benchmark dataset (Aim Botz / Deathmatch scenario).",
        "role": "Evaluation-only benchmark (never used in train/val sets)",
        "total_clips": 13,
        "total_decoded_frames": 34281,
        "total_flow_frames": 34268,
        "split_assignment": "eval_only"
    }

    with OUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2)

    print("\n" + "=" * 85)
    print("WINDOW DATASET ASSEMBLY COMPLETE")
    print(f"  Summary Artifact: {OUT_REPORT}")
    print("=" * 85)

    return dataset_summary


if __name__ == "__main__":
    build_window_datasets()

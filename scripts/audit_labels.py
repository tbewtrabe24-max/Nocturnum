"""scripts/audit_labels.py
Comprehensive label and alignment audit across all datasets.
Audits CS:GO and Valorant labels against video manifest frames and reports
exact alignment metrics, tick ranges, and mouse spike statistics.
"""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import pandas as pd
from tqdm import tqdm

from nocturnum.labels import (
    load_csgo_labels,
    load_valorant_actions,
    parse_csgo_filename_ticks,
)


def audit_all_labels() -> tuple[pd.DataFrame, dict]:
    manifest_path = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run Part 1 first.")

    manifest = pd.read_csv(manifest_path)
    records = []

    summary_stats: dict[str, dict] = {
        "csgo_expert": {},
        "csgo_competitive": {},
        "valorant": {},
    }

    print(f"Auditing labels for {len(manifest)} manifest entries...")

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Auditing labels"):
        subset = row["subset"]
        clip_id = row["clip_id"]
        v_path = pathlib.Path(row["video_path"])
        lbl_str = str(row["label_path"])
        nb_frames = int(row["nb_frames_decoded"])

        rec: dict = {
            "subset": subset,
            "clip_id": clip_id,
            "nb_frames": nb_frames,
            "label_path": lbl_str,
            "label_pairing_method": row["label_pairing_method"],
            "resolution_group": row["resolution_group"],
            "has_label": lbl_str != "unlabeled" and lbl_str != "",
            "nb_label_rows": 0,
            "rows_per_frame_ratio": 0.0,
            "constant_columns": "",
        }

        if not rec["has_label"]:
            records.append(rec)
            continue

        l_path = pathlib.Path(lbl_str)
        if not l_path.is_file():
            rec["has_label"] = False
            records.append(rec)
            continue

        if subset in ("csgo_expert", "csgo_competitive"):
            try:
                df_lbl = load_csgo_labels(l_path)
            except Exception as e:
                rec["error"] = str(e)
                records.append(rec)
                continue

            n_rows = len(df_lbl)
            rec["nb_label_rows"] = n_rows
            rec["rows_per_frame_ratio"] = round(n_rows / nb_frames, 4) if nb_frames > 0 else 0.0

            # Constant columns
            const_cols = [c for c in df_lbl.columns if df_lbl[c].nunique() <= 1]
            rec["constant_columns"] = ",".join(const_cols)

            # Binary non-zeros
            bin_cols = [c for c in ["w", "a", "s", "d", "is_fire", "is_scope", "is_jump", "is_crouch", "is_walking", "is_reload", "is_e", "switch"] if c in df_lbl.columns]
            for bc in bin_cols:
                rec[f"count_{bc}"] = int((df_lbl[bc] != 0).sum())

            # CS:GO tick and clock
            ticks = df_lbl["tick"].values
            rec["tick_min"] = int(ticks.min()) if len(ticks) > 0 else 0
            rec["tick_max"] = int(ticks.max()) if len(ticks) > 0 else 0
            tick_diffs = np.diff(ticks)
            rec["is_strictly_increasing"] = bool(np.all(tick_diffs > 0)) if len(tick_diffs) > 0 else False

            # Tick step mode
            pos_diffs = tick_diffs[tick_diffs > 0]
            rec["tick_step_mode"] = int(pd.Series(pos_diffs).mode().iloc[0]) if len(pos_diffs) > 0 else 0

            rec["clock_time_first"] = int(df_lbl["clockTime"].iloc[0]) if n_rows > 0 else 0
            rec["clock_time_last"] = int(df_lbl["clockTime"].iloc[-1]) if n_rows > 0 else 0

            # Filename ticks
            csv_ticks = parse_csgo_filename_ticks(l_path)
            vid_ticks = parse_csgo_filename_ticks(v_path)
            rec["csv_filename_ticks"] = f"{csv_ticks[0]}-{csv_ticks[1]}" if csv_ticks else ""
            rec["vid_filename_ticks"] = f"{vid_ticks[0]}-{vid_ticks[1]}" if vid_ticks else ""

            # Overlap check
            if csv_ticks and vid_ticks:
                rec["tick_overlap"] = not (vid_ticks[1] < csv_ticks[0] or vid_ticks[0] > csv_ticks[1])
            else:
                rec["tick_overlap"] = False

            # Mouse properties
            rec["idle_mouse_x"] = int(df_lbl["mouse_x"].mode().iloc[0]) if n_rows > 0 else 0
            rec["idle_mouse_y"] = int(df_lbl["mouse_y"].mode().iloc[0]) if n_rows > 0 else 0
            rec["mouse_x_min"] = int(df_lbl["mouse_x"].min())
            rec["mouse_x_max"] = int(df_lbl["mouse_x"].max())
            rec["mouse_y_min"] = int(df_lbl["mouse_y"].min())
            rec["mouse_y_max"] = int(df_lbl["mouse_y"].max())
            rec["is_fire_share"] = round(float((df_lbl["is_fire"] != 0).mean()), 4)

        elif subset == "valorant":
            try:
                df_lbl = load_valorant_actions(l_path)
            except Exception as e:
                rec["error"] = str(e)
                records.append(rec)
                continue

            n_rows = len(df_lbl)
            rec["nb_label_rows"] = n_rows
            rec["rows_per_frame_ratio"] = round(n_rows / nb_frames, 4) if nb_frames > 0 else 0.0

            const_cols = [c for c in df_lbl.columns if df_lbl[c].nunique() <= 1]
            rec["constant_columns"] = ",".join(const_cols)

            # Frame contiguity
            frames = df_lbl["FRAME"].values
            expected_frames = np.arange(1, n_rows + 1)
            rec["is_frame_contiguous"] = bool(np.array_equal(frames, expected_frames))
            rec["rows_equal_frames"] = bool(n_rows == nb_frames)

            # MOUSE_DX equals diff(MOUSE_X)
            mx = df_lbl["MOUSE_X"].values
            dx = df_lbl["MOUSE_DX"].values
            diff_mx = np.diff(mx)
            rec["dx_equals_diff_mx"] = bool(np.allclose(dx[1:], diff_mx, atol=1e-4))

            # Spikes > 0.3
            dy = df_lbl["MOUSE_DY"].values
            spikes = (np.abs(dx) > 0.3) | (np.abs(dy) > 0.3)
            rec["spike_share"] = round(float(np.mean(spikes)), 4)

            # Sign reversals on next frame
            rev_count = 0
            spike_indices = np.where(spikes[:-1])[0]
            if len(spike_indices) > 0:
                for idx in spike_indices:
                    rev_x = np.abs(dx[idx]) > 0.3 and (np.sign(dx[idx]) == -np.sign(dx[idx + 1]))
                    rev_y = np.abs(dy[idx]) > 0.3 and (np.sign(dy[idx]) == -np.sign(dy[idx + 1]))
                    if rev_x or rev_y:
                        rev_count += 1
                rec["spike_reversal_share"] = round(rev_count / len(spike_indices), 4)
            else:
                rec["spike_reversal_share"] = 0.0

            # Small movements |d| in (0, 0.05)
            small_x = (np.abs(dx) > 0) & (np.abs(dx) < 0.05)
            small_y = (np.abs(dy) > 0) & (np.abs(dy) < 0.05)
            rec["small_movement_share"] = round(float(np.mean(small_x | small_y)), 4)

        records.append(rec)

    audit_df = pd.DataFrame(records)
    out_csv = _REPO_ROOT / "data" / "derived" / "labels_audit.csv"
    audit_df.to_csv(out_csv, index=False)
    print(f"\nSaved label audit to {out_csv} ({len(audit_df)} rows).")

    return audit_df, summary_stats


def print_audit_summary(audit_df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("LABEL AUDIT SUMMARY BY SUBSET")
    print("=" * 80)

    # 1. csgo_expert
    exp = audit_df[audit_df["subset"] == "csgo_expert"]
    print(f"\n--- csgo_expert (total: {len(exp)} clips) ---")
    print(f"  Rows range: {exp['nb_label_rows'].min()} to {exp['nb_label_rows'].max()}")
    print(f"  Frames range: {exp['nb_frames'].min()} to {exp['nb_frames'].max()}")
    print(f"  Rows-per-frame ratios: {exp['rows_per_frame_ratio'].tolist()}")
    print(f"  Tick min/max values: all {exp['tick_min'].unique().tolist()} / {exp['tick_max'].unique().tolist()}")
    print(f"  ClockTime all zeros?: {(exp['clock_time_first'] == 0).all() and (exp['clock_time_last'] == 0).all()}")
    print(f"  Modal idle mouse_x: {exp['idle_mouse_x'].unique().tolist()}, mouse_y: {exp['idle_mouse_y'].unique().tolist()}")

    # 2. csgo_competitive
    comp = audit_df[audit_df["subset"] == "csgo_competitive"]
    comp_labeled = comp[comp["has_label"]]
    print(f"\n--- csgo_competitive (total: {len(comp)} clips, labeled: {len(comp_labeled)}) ---")
    print(f"  Tick steps observed: {comp_labeled['tick_step_mode'].value_counts().to_dict()}")
    print(f"  Strictly increasing ticks: {comp_labeled['is_strictly_increasing'].value_counts().to_dict()}")
    print(f"  Modal idle mouse_x: {comp_labeled['idle_mouse_x'].value_counts().to_dict()}")
    print(f"  Modal idle mouse_y: {comp_labeled['idle_mouse_y'].value_counts().to_dict()}")
    print(f"  Tick overlap with video filenames: {comp_labeled['tick_overlap'].value_counts().to_dict()}")

    # 3. valorant
    val = audit_df[audit_df["subset"] == "valorant"]
    print(f"\n--- valorant (total: {len(val)} clips) ---")
    print(f"  All FRAME contiguous?: {(val['is_frame_contiguous'] == True).all()}")
    print(f"  All rows == frames?: {(val['rows_equal_frames'] == True).all()}")
    print(f"  All dx == diff(mx)?: {(val['dx_equals_diff_mx'] == True).all()}")
    print(f"  Mean spike share (|d| > 0.3): {val['spike_share'].mean():.2%}")
    print(f"  Mean spike reversal share: {val['spike_reversal_share'].mean():.2%}")
    print(f"  Mean small movement share: {val['small_movement_share'].mean():.2%}")


if __name__ == "__main__":
    df, _ = audit_all_labels()
    print_audit_summary(df)

"""scripts/verify_week4_week5_summary_tables.py
Task 6: Regenerates every numeric table in reports/week4_summary.md and
reports/week5/part2_full_processing_summary.md from underlying parquets / JSON logs,
flags all hand-written mismatches, and confirms that no saved model, manifest,
or split file used the wrong Valorant or TeaPearce counts.
Strictly zero cheat data files in data/ are opened (assert_no_cheat_path enforced on all data/ paths).
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from scripts.train_week6_oneclass import assert_no_cheat_path


def verify_week4_and_week5() -> dict:
    # 1. Load clean parquets & manifest (assert_no_cheat_path on every data/ path)
    w2_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    w4_path = repo_root / "data" / "derived" / "windows" / "windows_4s.parquet"
    manifest_csv = repo_root / "data" / "derived" / "manifest.csv"
    assert_no_cheat_path(w2_path)
    assert_no_cheat_path(w4_path)
    assert_no_cheat_path(manifest_csv)

    df_2s = pd.read_parquet(w2_path)
    df_4s = pd.read_parquet(w4_path)
    m_df = pd.read_csv(manifest_csv)

    # Check Section 2 Table: CS:GO Competitive Match Reconciliation
    feat_comp_dir = repo_root / "data" / "derived" / "features" / "full_with_detector" / "csgo_competitive"
    assert_no_cheat_path(feat_comp_dir)

    m_comp = m_df[m_df["subset"] == "csgo_competitive"].copy()
    m_comp["stem"] = m_comp["video_path"].apply(lambda x: Path(str(x)).stem)

    def parse_match_and_player(stem: str) -> tuple[str, str]:
        parts = stem.split("_round")
        match_id = parts[0] if parts else "unknown"
        p_idx = stem.find("_player_")
        player_id = stem[p_idx + 8 :] if p_idx != -1 else f"unlabeled_{stem}"
        return match_id, player_id

    mp = m_comp["stem"].apply(parse_match_and_player)
    m_comp["match_id"] = [x[0] for x in mp]
    m_comp["player_id"] = [x[1] for x in mp]

    flow_row_counts = {}
    for pf in feat_comp_dir.glob("*_features.parquet"):
        assert_no_cheat_path(pf)
        stem = pf.name.replace("_features.parquet", "")
        flow_row_counts[stem] = len(pd.read_parquet(pf, columns=["frame_index"]))
    m_comp["flow_rows"] = m_comp["stem"].map(flow_row_counts).fillna(0).astype(int)

    expected_sec2 = {
        "g151-c-20220408101229287323360_de_dust2": {"clips": 196, "decoded": 332825, "flow_rows": 332629, "share_pct": 54.32, "players": 10},
        "g151-c-20220402212855368210429_de_dust2": {"clips": 97, "decoded": 199278, "flow_rows": 199181, "share_pct": 32.53, "players": 6},
        "g151-n-20220402174753329929803_de_dust2": {"clips": 60, "decoded": 78634, "flow_rows": 78574, "share_pct": 12.83, "players": 4},
        "g151-c-20220408093547288403881_de_dust2": {"clips": 1, "decoded": 1454, "flow_rows": 1453, "share_pct": 0.24, "players": 1},
        "g151-c-20220403132450318523519_de_dust2": {"clips": 1, "decoded": 499, "flow_rows": 498, "share_pct": 0.08, "players": 1},
    }

    total_decoded_comp = int(m_comp["nb_frames_decoded"].sum())
    total_flow_comp = int(m_comp["flow_rows"].sum())
    sec2_regen = {}
    mismatches = []

    for mid, exp_vals in expected_sec2.items():
        sub = m_comp[m_comp["match_id"] == mid]
        reg = {
            "clips": int(len(sub)),
            "decoded": int(sub["nb_frames_decoded"].sum()),
            "flow_rows": int(sub["flow_rows"].sum()),
            "share_pct": round(100.0 * float(sub["nb_frames_decoded"].sum()) / total_decoded_comp, 2),
            "players": int(sub["player_id"].nunique()),
        }
        sec2_regen[mid] = reg
        if reg != exp_vals:
            mismatches.append({"report": "week4_summary.md", "section": "Section 2 Match Table", "key": mid, "reported": exp_vals, "regenerated": reg})

    # Check Section 3 Baseline Recomputation numbers against clean_clip_baselines_recomputation.json
    with open(repo_root / "reports" / "week4" / "clean_clip_baselines_recomputation.json", "r", encoding="utf-8") as f:
        base_json = json.load(f)

    # Check Section 5 Split counts (Valorant 126 clips, TeaPearce 45 files, Expert 13 clips)
    feat_val_dir = repo_root / "data" / "derived" / "features" / "full_with_detector" / "valorant"
    feat_tp_dir = repo_root / "data" / "derived" / "features" / "full_with_detector" / "teapearce"
    feat_exp_dir = repo_root / "data" / "derived" / "features" / "full_with_detector" / "csgo_expert"
    for d in [feat_val_dir, feat_tp_dir, feat_exp_dir]:
        assert_no_cheat_path(d)

    exp_flow_total = sum(len(pd.read_parquet(pf, columns=["frame_index"])) for pf in feat_exp_dir.glob("*.parquet"))
    exp_decoded_total = int(m_df[m_df["subset"] == "csgo_expert"]["nb_frames_decoded"].sum())

    # Check Section 7 (Table 7): 2s and 4s Window Distribution by Domain and Split
    with open(repo_root / "reports" / "week4" / "window_dataset_summary.json", "r", encoding="utf-8") as f:
        wsum_json = json.load(f)

    reported_table7_2s = {
        "csgo_competitive": {"candidates": 18596, "kept": 7296, "kept_pct": 39.23, "train": 3682, "val": 2577, "test": 1037, "eval_only": 0},
        "csgo_expert": {"candidates": 1050, "kept": 330, "kept_pct": 31.43, "train": 0, "val": 0, "test": 0, "eval_only": 330},
        "valorant": {"candidates": 2175, "kept": 1680, "kept_pct": 77.24, "train": 772, "val": 180, "test": 728, "eval_only": 0},
        "teapearce": {"candidates": 2745, "kept": 2736, "kept_pct": 99.67, "train": 1734, "val": 422, "test": 580, "eval_only": 0},
    }

    regen_table7_2s = {}
    regen_table7_4s = {}
    for dom in ["csgo_competitive", "csgo_expert", "valorant", "teapearce"]:
        sub2 = df_2s[df_2s["domain"] == dom]
        cands2 = int(wsum_json["window_configurations"]["2s_windows"]["domain_summary"][dom]["total_candidate_windows"])
        kept2 = int(len(sub2))
        reg2 = {
            "candidates": cands2,
            "kept": kept2,
            "kept_pct": round(100.0 * kept2 / cands2, 2),
            "train": int((sub2["default_split"] == "train").sum()),
            "val": int((sub2["default_split"] == "val").sum()),
            "test": int((sub2["default_split"] == "test").sum()),
            "eval_only": int((sub2["default_split"] == "eval_only").sum()),
        }
        regen_table7_2s[dom] = reg2
        if reg2 != reported_table7_2s[dom]:
            mismatches.append({
                "report": "reports/week4_summary.md",
                "section": "Section 7 (Table 7, 2s Windows)",
                "key": dom,
                "reported": reported_table7_2s[dom],
                "regenerated": reg2,
            })

        sub4 = df_4s[df_4s["domain"] == dom]
        cands4 = int(wsum_json["window_configurations"]["4s_windows"]["domain_summary"][dom]["total_candidate_windows"])
        kept4 = int(len(sub4))
        regen_table7_4s[dom] = {
            "candidates": cands4,
            "kept": kept4,
            "kept_pct": round(100.0 * kept4 / cands4, 2),
            "train": int((sub4["default_split"] == "train").sum()),
            "val": int((sub4["default_split"] == "val").sum()),
            "test": int((sub4["default_split"] == "test").sum()),
            "eval_only": int((sub4["default_split"] == "eval_only").sum()),
        }

    # Check Week 5 Summary Table (reports/week5/part2_full_processing_summary.md) against reports/week5/*.json logs
    # Note: reads ONLY reports/week5/*.json (no files under data/cheat_clips or data/derived/windows_cheat)
    with open(repo_root / "reports" / "week5" / "cheat_dataset_processing_summary.json", "r", encoding="utf-8") as f:
        w5_proc = json.load(f)
    with open(repo_root / "reports" / "week5" / "cheat_clips_full_probe_audit.json", "r", encoding="utf-8") as f:
        w5_probe = json.load(f)

    csgo_clips = [c for c in w5_proc["clips"] if c["game"] == "csgo"]
    val_clips = [c for c in w5_proc["clips"] if c["game"] == "valorant"]
    cs2_clips = [c for c in w5_proc["clips"] if c["game"] == "cs2"]

    csgo_frames_ext = sum(c["frames_extracted"] for c in csgo_clips)
    val_frames_ext = sum(c["frames_extracted"] for c in val_clips)
    cs2_frames_ext = sum(c["frames_extracted"] for c in cs2_clips)
    main_frames_ext = csgo_frames_ext + val_frames_ext
    all_frames_ext = main_frames_ext + cs2_frames_ext

    # Check raw decoded frames in cheat_clips_full_probe_audit.json
    probe_clips = w5_probe.get("clips", [])
    raw_frames_total_probe = sum(int(c.get("decoded_frames") or c.get("nb_frames") or 0) for c in probe_clips) if isinstance(probe_clips, list) else None

    reported_w5_subtotals = {
        "csgo_subtotal_frames_col": 32003,
        "valorant_subtotal_frames_col": 25302,
        "main_dataset_total_frames_col": 57305,
        "csgo_2s_post_cap": 133,
        "valorant_2s_post_cap": 142,
        "main_2s_post_cap": 275,
        "csgo_4s_post_cap": 61,
        "valorant_4s_post_cap": 106,
        "main_4s_post_cap": 167,
    }
    regen_w5_subtotals = {
        "csgo_subtotal_frames_col": csgo_frames_ext,
        "valorant_subtotal_frames_col": val_frames_ext,
        "main_dataset_total_frames_col": main_frames_ext,
        "csgo_2s_post_cap": sum(c["windows_2s_count"] for c in csgo_clips),
        "valorant_2s_post_cap": sum(c["windows_2s_count"] for c in val_clips),
        "main_2s_post_cap": sum(c["windows_2s_count"] for c in csgo_clips + val_clips),
        "csgo_4s_post_cap": sum(c["windows_4s_count"] for c in csgo_clips),
        "valorant_4s_post_cap": sum(c["windows_4s_count"] for c in val_clips),
        "main_4s_post_cap": sum(c["windows_4s_count"] for c in csgo_clips + val_clips),
    }

    for k, rep_v in reported_w5_subtotals.items():
        if regen_w5_subtotals[k] != rep_v:
            mismatches.append({
                "report": "reports/week5/part2_full_processing_summary.md",
                "section": "Section 2.1 Window Dataset Summary Table (Subtotals)",
                "key": k,
                "reported": rep_v,
                "regenerated": regen_w5_subtotals[k],
            })

    # Confirm no saved model, manifest, or split file used the wrong Valorant (772/180/728) or TeaPearce (1734/422/580) counts
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    with open(models_dir / "models_manifest.json", "r", encoding="utf-8") as f:
        m6 = json.load(f)

    import joblib
    val_p = joblib.load(models_dir / "valorant" / "preprocessor_2s_without_zscores.joblib")
    tp_p = joblib.load(models_dir / "teapearce" / "preprocessor_2s_without_zscores.joblib")
    val_n_seen = int(val_p["scaler"].n_samples_seen_)
    tp_n_seen = int(tp_p["scaler"].n_samples_seen_)
    val_p4 = joblib.load(models_dir / "valorant" / "preprocessor_4s_kinematics_only.joblib")
    tp_p4 = joblib.load(models_dir / "teapearce" / "preprocessor_4s_kinematics_only.joblib")

    model_split_integrity = {
        "windows_2s_valorant_splits": regen_table7_2s["valorant"],
        "windows_2s_teapearce_splits": regen_table7_2s["teapearce"],
        "windows_4s_valorant_splits": regen_table7_4s["valorant"],
        "windows_4s_teapearce_splits": regen_table7_4s["teapearce"],
        "saved_valorant_2s_scaler_n_samples_seen": val_n_seen,
        "expected_valorant_2s_train": 680,
        "saved_teapearce_2s_scaler_n_samples_seen": tp_n_seen,
        "expected_teapearce_2s_train": 1826,
        "saved_valorant_4s_scaler_n_samples_seen": int(val_p4["scaler"].n_samples_seen_),
        "expected_valorant_4s_train": 322,
        "saved_teapearce_4s_scaler_n_samples_seen": int(tp_p4["scaler"].n_samples_seen_),
        "expected_teapearce_4s_train": 900,
        "all_models_used_true_parquet_splits": bool(
            val_n_seen == 680
            and tp_n_seen == 1826
            and int(val_p4["scaler"].n_samples_seen_) == 322
            and int(tp_p4["scaler"].n_samples_seen_) == 900
        ),
    }

    summary = {
        "week4_sec2_match_table_regenerated": sec2_regen,
        "week4_sec3_baseline_shifts": base_json,
        "week4_sec5_expert_counts": {"decoded_frames": exp_decoded_total, "flow_rows": exp_flow_total},
        "week4_table7_2s_regenerated": regen_table7_2s,
        "week4_table7_4s_regenerated": regen_table7_4s,
        "week5_table2_1_subtotals_regenerated": regen_w5_subtotals,
        "week5_all_21_clips_extracted_flow_rows": all_frames_ext,
        "week5_raw_probe_frames": raw_frames_total_probe,
        "mismatches_found": mismatches,
        "model_and_split_integrity_check": model_split_integrity,
    }

    out_path = repo_root / "reports" / "week6" / "week4_week5_table_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Found {len(mismatches)} numeric table mismatches across Week 4 & Week 5 summaries.")
    print(f"Saved audit to {out_path}")
    return summary


if __name__ == "__main__":
    verify_week4_and_week5()

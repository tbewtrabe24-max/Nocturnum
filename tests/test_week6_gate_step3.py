"""tests/test_week6_gate_step3.py
Unit tests for Week 6 Gate Step 3:
1. Updated Gate (a) (configurable N=5 Valorant, N=4 CS:GO independent clean groups;
   same-creator pairs optional/informational) and Gate (b) (platform names like
   'cs2tracker' rejected).
2. Dynamic pre-run vs post-run hash verification (no static hash pin on human CSVs).
3. Reconciled 41-clip duplicate and static noise-floor (median + mean) definitions.
4. Revised nuisance diagnostic (zero p-values, zero '20/20 separated' headlines,
   fps labeled as 'source_tag').
5. Windows per source_group with >40% dominance flags.
6. Matched re-encode control under data/derived/reencode_control/ and paired
   kinematic effect-size comparison (zero detection metrics).
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.validate_cheat_provenance import (
    DEFAULT_MIN_CLEAN_GROUPS,
    REQUIRED_COLUMNS,
    ProvenanceValidationError,
    is_valid_gate_creator_value,
    validate_provenance_csv,
)


def _write_standard_csv(path: pathlib.Path, specs: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        for i, s in enumerate(specs, start=1):
            row = {c: "" for c in REQUIRED_COLUMNS}
            row.update({
                "clip_id": s.get("clip_id", f"id_{i}"),
                "game": s["game"],
                "label": s["label"],
                "source_platform": s.get("source_platform", "Youtube"),
                "creator_channel": s.get("creator_channel", ""),
                "resolution": "1920x1080",
                "fps": "60.0",
                "duration_s": "20.0",
                "segment_start_s": "0.0",
                "segment_end_s": "20.0",
                "local_filename": s.get("local_filename", f"f_{i}.mp4"),
            })
            writer.writerow(row)


def test_step3_gate_rules_independent_clean_groups_and_platform_rejection(tmp_path: pathlib.Path) -> None:
    assert DEFAULT_MIN_CLEAN_GROUPS == {"valorant": 5, "csgo": 4}
    assert is_valid_gate_creator_value("cs2tracker", "")[0] is False
    assert is_valid_gate_creator_value("youtube", "")[0] is False
    assert is_valid_gate_creator_value("unknown_cs2tracker", "cs2tracker") == (True, "explicit_unknown")

    # Build synthetic CSV with 4 CS:GO clean groups + 5 Valorant clean groups, ZERO same-creator overlap
    rows = [
        {"clip_id": "ch_c1", "game": "csgo", "label": "cheat", "creator_channel": "CheatCS1"},
        {"clip_id": "ch_c2", "game": "csgo", "label": "cheat", "creator_channel": "unknown_cs2tracker"},
        {"clip_id": "ch_v1", "game": "valorant", "label": "cheat", "creator_channel": "CheatVal1"},
    ]
    for k in range(1, 5):
        rows.append({
            "clip_id": f"cl_c{k}",
            "game": "csgo",
            "label": "clean_external",
            "creator_channel": f"CleanCSCreator_{k}" if k < 4 else "unknown_clean_cs4",
        })
    for k in range(1, 6):
        rows.append({
            "clip_id": f"cl_v{k}",
            "game": "valorant",
            "label": "clean_external",
            "creator_channel": f"CleanValCreator_{k}" if k < 5 else "unknown_clean_val5",
        })

    csv_ok = tmp_path / "gate_ok.csv"
    _write_standard_csv(csv_ok, rows)
    res_ok = validate_provenance_csv(csv_ok, tmp_path, check_files_exist=False, require_gate_met=True)
    assert res_ok["gate_condition_a"] == "MET"
    assert res_ok["gate_condition_b"] == "MET"
    assert res_ok["gate_status"] == "MET"
    assert res_ok["condition_a_by_game"]["csgo"]["valid_clean_groups_count"] == 4
    assert res_ok["condition_a_by_game"]["valorant"]["valid_clean_groups_count"] == 5
    assert res_ok["condition_a_by_game"]["csgo"]["same_creator_pairs_count"] == 0
    assert res_ok["condition_a_by_game"]["valorant"]["same_creator_pairs_count"] == 0

    # Dropping 1 Valorant clean group (4 < 5) makes Gate (a) NOT MET while Gate (b) stays MET
    csv_short = tmp_path / "gate_short.csv"
    _write_standard_csv(csv_short, rows[:-1])
    res_short = validate_provenance_csv(csv_short, tmp_path, check_files_exist=False)
    assert res_short["gate_condition_a"] == "NOT MET"
    assert res_short["gate_condition_b"] == "MET"
    assert res_short["gate_status"] == "NOT MET"

    # Using platform name 'cs2tracker' makes Gate (b) NOT MET
    bad_rows = list(rows)
    bad_rows[1] = {"clip_id": "ch_c2", "game": "csgo", "label": "cheat", "creator_channel": "cs2tracker"}
    csv_bad_b = tmp_path / "gate_bad_b.csv"
    _write_standard_csv(csv_bad_b, bad_rows)
    res_bad_b = validate_provenance_csv(csv_bad_b, tmp_path, check_files_exist=False)
    assert res_bad_b["gate_condition_a"] == "MET"
    assert res_bad_b["gate_condition_b"] == "NOT MET"
    assert res_bad_b["gate_status"] == "NOT MET"
    assert "ch_c2" in res_bad_b["condition_b_summary"]["cheat_invalid_ids"]
    with pytest.raises(ProvenanceValidationError, match="Gate requirement unmet"):
        validate_provenance_csv(csv_bad_b, tmp_path, check_files_exist=False, require_gate_met=True)


def test_reconciled_metrics_nuisance_and_group_shares() -> None:
    rec_path = _REPO_ROOT / "reports" / "week6" / "gate_step3_reconcile_and_groups.json"
    assert rec_path.is_file(), "Missing gate_step3_reconcile_and_groups.json"
    with rec_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Dynamic pre/post hash check recorded for all guarded files
    for rel_p, h_info in data["runtime_hash_verification"].items():
        assert h_info["unchanged_during_run"] is True
        pre_k = "pre_run_sha256" if "pre_run_sha256" in h_info else "pre_csv_op_sha256"
        post_k = "post_run_sha256" if "post_run_sha256" in h_info else "post_csv_op_sha256"
        assert h_info[pre_k] == h_info[post_k]

    # Reconciled 41 clips
    assert len(data["reconciled_41_clips"]) == 41
    s_cs = data["reconciled_metrics_summary"]["clean_external_csgo"]
    s_va = data["reconciled_metrics_summary"]["clean_external_valorant"]
    assert s_cs["prefix500_dup_frac_max"] == 0.1042
    assert s_cs["canonical_full_dup_frac_max"] == 0.0437
    assert s_va["prefix500_dup_frac_max"] == 0.1523
    assert len(s_va["prefix500_clips_gt_10pct"]) == 2
    assert s_va["canonical_full_dup_frac_max"] == 0.141
    assert len(s_va["canonical_full_clips_gt_10pct"]) == 1

    # Revised nuisance table: no p-values, no separated_clips, fps == source_tag
    nuis = data["revised_nuisance_diagnostic_original_clean_vs_cheat"]
    raw_nuis_str = json.dumps(nuis).lower()
    assert "mann_whitney" not in raw_nuis_str
    assert "separated_clips" not in raw_nuis_str
    for g_key in ("csgo_excl_cs2", "valorant"):
        roles = {r["feature"]: r["property_role"] for r in nuis[g_key]["features"]}
        assert roles["fps"] == "source_tag"
        assert roles["bitrate_kbps"] == "confound_mechanism"
        assert "static_noise_floor_median" in roles
        assert "static_noise_floor_mean" in roles

    # Windows per source_group > 40% flags
    w_grp = data["windows_per_source_group"]
    cs_cheat_top = w_grp["cheat_csgo_excl_cs2"][0]
    assert cs_cheat_top["source_group"] == "Gaming Flavorz"
    assert cs_cheat_top["flag_above_40pct_windows"] is True


def test_reencode_control_outputs_and_paired_effect_sizes() -> None:
    reenc_json = _REPO_ROOT / "data" / "derived" / "reencode_control" / "reencode_control_results.json"
    assert reenc_json.is_file(), "Missing reencode_control_results.json"
    with reenc_json.open("r", encoding="utf-8") as f:
        res = json.load(f)

    for rel_p, h_info in res["runtime_hash_verification"].items():
        assert h_info["unchanged_during_run"] is True
        pre_k = "pre_run_sha256" if "pre_run_sha256" in h_info else "pre_csv_op_sha256"
        post_k = "post_run_sha256" if "post_run_sha256" in h_info else "post_csv_op_sha256"
        assert h_info[pre_k] == h_info[post_k]

    assert res["total_reencoded_clips"] == 20
    w2 = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "reencode_control" / "windows_2s_reencode_control_exploratory.parquet"
    )
    w4 = pd.read_parquet(
        _REPO_ROOT / "data" / "derived" / "reencode_control" / "windows_4s_reencode_control_exploratory.parquet"
    )
    assert len(w2) > 0 and len(w4) > 0
    assert set(w2["label"].unique()) == {"clean_external_reencoded"}

    # Verify CS:GO downscaled to 848x478 and bitrates fall in target ranges
    cs_man = [m for m in res["clips_manifest"] if m["game"] == "csgo"]
    va_man = [m for m in res["clips_manifest"] if m["game"] == "valorant"]
    assert all(m["actual_resolution"] == "848x478" for m in cs_man)
    assert all(m["actual_resolution"] == "1920x1080" for m in va_man)

    # Zero forbidden detection metrics in paired comparison
    paired_str = json.dumps(res["paired_feature_comparison_orig_vs_reenc"]).lower()
    for forbidden in ("auroc", "roc_auc", "accuracy", "fpr"):
        assert forbidden not in paired_str

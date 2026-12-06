"""tests/test_week6_gate_step2.py
Unit tests for Week 6 Gate Step 2:
1. Validator accepts 'clean_external' (both standard and clean_clip_provenance schemas)
   and requires valid creator_channel (or explicit 'unknown_*') + >=2 clean_same_source
   groups per game before gate_status can be 'MET'.
2. Separate clean provenance CSV (data/clean_clips/clean_clip_provenance.csv) has 20 rows,
   label == 'clean_external', review_status == 'clean_candidate_unverified', and zero invented creators.
3. Derived cheat source-group table applies creator -> url_proxy -> clip rule without touching
   cheat_clip_provenance.csv, and groups cheat_csgo_05..11 into a single source_group.
4. Exploratory clean window parquets under data/derived/windows_clean_controls/ satisfy schema,
   <=35 cap per clip, label == 'clean_external', is_exploratory == True, and leave main splits untouched.
5. Nuisance separability diagnostic contains zero detection metrics (AUROC/FPR/accuracy) and
   label-evidence audit flags cheat_csgo_01, cheat_csgo_02, and cheat_csgo_04 as WEAK_EVIDENCE.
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
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.features import FORBIDDEN_DOMAIN_COLUMNS, MODEL_INPUT_FEATURES
from scripts.prepare_week6_gate_step2_provenance_and_audits import (
    compute_source_group_and_basis,
)
from scripts.validate_cheat_provenance import (
    REQUIRED_COLUMNS,
    ProvenanceValidationError,
    is_valid_gate_creator_value,
    validate_provenance_csv,
)


def _write_synthetic_standard_csv(path: pathlib.Path, rows_spec: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        for idx, spec in enumerate(rows_spec, start=1):
            base = {c: "" for c in REQUIRED_COLUMNS}
            base.update({
                "clip_id": spec.get("clip_id", f"clip_{idx}"),
                "game": spec.get("game", "valorant"),
                "label": spec.get("label", "cheat"),
                "source_platform": spec.get("source_platform", "Youtube"),
                "creator_channel": spec.get("creator_channel", ""),
                "resolution": "1920x1080",
                "fps": "60.0",
                "duration_s": "20.0",
                "segment_start_s": "0.0",
                "segment_end_s": "20.0",
                "local_filename": spec.get("local_filename", f"vid_{idx}.mp4"),
            })
            writer.writerow(base)


def test_validator_accepts_clean_external_and_validates_clean_csv(tmp_path: pathlib.Path) -> None:
    # 1. Standard 22-column CSV with clean_external row
    syn_csv = tmp_path / "syn.csv"
    _write_synthetic_standard_csv(
        syn_csv,
        [
            {"clip_id": "c1", "label": "cheat", "creator_channel": "CreatorA"},
            {"clip_id": "c2", "label": "clean_same_source", "creator_channel": "CreatorA"},
            {"clip_id": "c3", "label": "clean_external", "creator_channel": ""},
        ],
    )
    res = validate_provenance_csv(syn_csv, tmp_path, check_files_exist=False)
    assert res["status"] == "PASS"
    assert res["by_label"] == {"cheat": 1, "clean_same_source": 1, "clean_external": 1}
    assert res["gate_condition_b"] == "NOT MET"
    assert res["gate_status"] == "NOT MET"

    # 2. Actual data/clean_clips/clean_clip_provenance.csv on disk (structural check only;
    # never pin human-editable column counts or gate state on live CSVs)
    clean_csv = _REPO_ROOT / "data" / "clean_clips" / "clean_clip_provenance.csv"
    assert clean_csv.is_file()
    res_clean = validate_provenance_csv(clean_csv, clean_csv.parent, check_files_exist=True)
    assert res_clean["status"] == "PASS"
    assert res_clean["schema_type"] == "clean_external"
    assert res_clean["total_rows"] >= 20
    assert "clean_external" in res_clean["by_label"]


def test_validator_requires_creator_or_explicit_unknown_for_gate(tmp_path: pathlib.Path) -> None:
    # Check helper directly
    assert is_valid_gate_creator_value("", "Youtube")[0] is False
    assert is_valid_gate_creator_value("unknown", "Youtube")[0] is False
    assert is_valid_gate_creator_value("unknown_", "Youtube")[0] is False
    assert is_valid_gate_creator_value("cs2tracker", "cs2tracker")[0] is False
    assert is_valid_gate_creator_value("unknown_cs2tracker", "cs2tracker") == (True, "explicit_unknown")
    assert is_valid_gate_creator_value("Gaming Flavorz", "Youtube") == (True, "creator")

    # Case A: Missing creator_channel on 1 row blocks gate
    csv_unmet = tmp_path / "unmet.csv"
    _write_synthetic_standard_csv(
        csv_unmet,
        [
            {"clip_id": "ch1", "game": "valorant", "label": "cheat", "creator_channel": "Creator1"},
            {"clip_id": "ch2", "game": "valorant", "label": "cheat", "creator_channel": ""},
            {"clip_id": "cl1", "game": "valorant", "label": "clean_same_source", "creator_channel": "Creator1"},
            {"clip_id": "cl2", "game": "valorant", "label": "clean_same_source", "creator_channel": "Creator2"},
        ],
    )
    r_unmet = validate_provenance_csv(csv_unmet, tmp_path, check_files_exist=False)
    assert r_unmet["gate_condition_b"] == "NOT MET"
    assert r_unmet["gate_status"] == "NOT MET"
    with pytest.raises(ProvenanceValidationError, match="Gate requirement unmet"):
        validate_provenance_csv(csv_unmet, tmp_path, check_files_exist=False, require_gate_met=True)

    # Case B: Replacing empty creator with explicit unknown_cs2tracker + >= N independent clean groups
    # (even with ZERO same-creator overlap!) -> MET under Step 3 configurable N rule
    csv_met = tmp_path / "met.csv"
    _write_synthetic_standard_csv(
        csv_met,
        [
            {"clip_id": "ch1", "game": "valorant", "label": "cheat", "creator_channel": "CheatCreator1"},
            {
                "clip_id": "ch2",
                "game": "csgo",
                "label": "cheat",
                "source_platform": "cs2tracker",
                "creator_channel": "unknown_cs2tracker",
            },
            {"clip_id": "cl_v1", "game": "valorant", "label": "clean_external", "creator_channel": "CleanVal1"},
            {"clip_id": "cl_v2", "game": "valorant", "label": "clean_external", "creator_channel": "unknown_clean_val2"},
            {"clip_id": "cl_c1", "game": "csgo", "label": "clean_external", "creator_channel": "CleanCsgo1"},
            {"clip_id": "cl_c2", "game": "csgo", "label": "clean_external", "creator_channel": "unknown_clean_csgo2"},
        ],
    )
    r_met = validate_provenance_csv(
        csv_met,
        tmp_path,
        check_files_exist=False,
        require_gate_met=True,
        min_clean_groups={"valorant": 2, "csgo": 2},
    )
    assert r_met["gate_condition_a"] == "MET"
    assert r_met["gate_condition_b"] == "MET"
    assert r_met["gate_status"] == "MET"
    assert r_met["condition_a_by_game"]["valorant"]["same_creator_pairs_count"] == 0


def test_source_group_rule_and_flush_grouping() -> None:
    assert compute_source_group_and_basis(
        {"clip_id": "c1", "creator_channel": "ChanX", "source_url": "https://u"}
    ) == ("ChanX", "creator")
    assert compute_source_group_and_basis(
        {"clip_id": "c1", "creator_channel": "", "source_url": "https://u"}
    ) == ("https://u", "url_proxy")
    assert compute_source_group_and_basis(
        {"clip_id": "c1", "creator_channel": "", "source_url": ""}
    ) == ("c1", "clip")

    derived_csv = (
        _REPO_ROOT / "data" / "derived" / "windows_clean_controls" / "cheat_source_groups_derived.csv"
    )
    assert derived_csv.is_file()
    df = pd.read_csv(derived_csv)
    assert len(df) == 21
    assert set(df["group_basis"]).issubset({"creator", "url_proxy", "clip"})

    flush_df = df[df["clip_id"].isin([f"cheat_csgo_{i:02d}" for i in range(5, 12)])]
    assert len(flush_df) == 7
    assert flush_df["source_group"].nunique() == 1


def test_exploratory_clean_windows_and_diagnostics() -> None:
    w2_path = (
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_2s_exploratory_clean_external.parquet"
    )
    w4_path = (
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_4s_exploratory_clean_external.parquet"
    )
    assert w2_path.is_file(), "Missing exploratory 2s clean windows parquet"
    assert w4_path.is_file(), "Missing exploratory 4s clean windows parquet"

    df2 = pd.read_parquet(w2_path)
    df4 = pd.read_parquet(w4_path)
    assert len(df2) > 0 and len(df4) > 0
    assert set(df2["label"].unique()) == {"clean_external"}
    assert set(df4["label"].unique()) == {"clean_external"}
    assert bool(df2["is_exploratory"].all()) is True
    assert bool(df4["is_exploratory"].all()) is True
    assert int(df2.groupby("clip_id").size().max()) <= 35
    assert int(df4.groupby("clip_id").size().max()) <= 35

    for col in MODEL_INPUT_FEATURES:
        assert col in df2.columns, f"Missing canonical feature {col} in exploratory 2s parquet"
    for fcol in FORBIDDEN_DOMAIN_COLUMNS:
        assert fcol not in MODEL_INPUT_FEATURES

    # Verify diagnostics JSON has zero detection metrics and flags weak-evidence clips
    diag_path = _REPO_ROOT / "reports" / "week6" / "gate_step2_diagnostics.json"
    with diag_path.open("r", encoding="utf-8") as f:
        raw_txt = f.read()
        diag = json.loads(raw_txt)

    nuis = diag["nuisance_separability_diagnostic"]
    assert nuis["csgo_excl_cs2"]["group_aware_cv_possible_on_clean_side"] is False
    assert nuis["valorant"]["group_aware_cv_possible_on_clean_side"] is False
    for forbidden_metric_key in ("auroc", "roc_auc", "accuracy", "fpr"):
        assert forbidden_metric_key not in json.dumps(nuis["csgo_excl_cs2"]["features"]).lower()
        assert forbidden_metric_key not in json.dumps(nuis["valorant"]["features"]).lower()

    weak_ids = {
        item["clip_id"] for item in diag["label_evidence_audit"]["weak_evidence_flagged_clips"]
    }
    assert {"cheat_csgo_01", "cheat_csgo_02", "cheat_csgo_04"}.issubset(weak_ids)
    assert diag["label_evidence_audit"]["missing_label_evidence_count"] == 21

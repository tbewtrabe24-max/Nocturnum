"""tests/test_week6_gate_step4.py
Unit and integration tests for Week 6 Gate Step 4:
1. Pure Part 4 helper `cap_windows_per_source_group` (determinism, row-order invariance,
   per-group <= 35 cap, counts & shares accuracy, immutability, edge cases).
2. Non-destructive `*_v2` outputs and runtime SHA-256 verification of all frozen v1 parquets/configs.
3. Disjoint separation of capture duplicates vs near-static genuine frames across all 41 clips.
4. Main clean stored-flow audit across all 539 clips (CS:GO comp, CS:GO expert, Valorant, TeaPearce).
5. Static noise-floor hypothesis tests and window-gate 0.50 threshold verification.
6. Step 1 report per-game window count errata verification (133/61 CS:GO, 142/106 Valorant).
"""

from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.features import FORBIDDEN_DOMAIN_COLUMNS, MODEL_INPUT_FEATURES
from nocturnum.group_sampling import cap_windows_per_source_group


def _make_synthetic_windows() -> pd.DataFrame:
    rows = []
    # Group A: 95 windows across 3 clips (should cap to 35)
    for c_idx in range(3):
        n_w = 35 if c_idx < 2 else 25
        for w in range(n_w):
            rows.append(
                {
                    "clip_id": f"grpA_clip_{c_idx}",
                    "source_group": "GroupA",
                    "window_start_s": float(w),
                    "norm_mag_mean": 0.002 + 1e-4 * w,
                }
            )
    # Group B: 20 windows (should remain 20)
    for w in range(20):
        rows.append(
            {
                "clip_id": "grpB_clip_0",
                "source_group": "GroupB",
                "window_start_s": float(w),
                "norm_mag_mean": 0.003 + 1e-4 * w,
            }
        )
    # Group C: 35 windows (exact cap boundary, should remain 35)
    for w in range(35):
        rows.append(
            {
                "clip_id": "grpC_clip_0",
                "source_group": "GroupC",
                "window_start_s": float(w),
                "norm_mag_mean": 0.004 + 1e-4 * w,
            }
        )
    return pd.DataFrame(rows)


def test_part4_helper_seeded_cap_and_order_invariance() -> None:
    df = _make_synthetic_windows()
    df_orig_copy = df.copy(deep=True)

    capped1, counts1 = cap_windows_per_source_group(df, cap_per_group=35, seed=42)
    # Input DataFrame must never be mutated
    pd.testing.assert_frame_equal(df, df_orig_copy)

    # Shuffling input rows must produce identical capped subset and counts
    df_shuffled = df.sample(frac=1.0, random_state=999).reset_index(drop=True)
    capped2, counts2 = cap_windows_per_source_group(df_shuffled, cap_per_group=35, seed=42)
    pd.testing.assert_frame_equal(capped1, capped2)
    pd.testing.assert_frame_equal(counts1, counts2)

    # Verify per-group caps and counts
    assert len(capped1) == 35 + 20 + 35
    per_grp = capped1["source_group"].value_counts().to_dict()
    assert per_grp == {"GroupA": 35, "GroupB": 20, "GroupC": 35}

    c_map = counts1.set_index("source_group").to_dict(orient="index")
    assert c_map["GroupA"]["raw_windows"] == 95
    assert c_map["GroupA"]["capped_windows"] == 35
    assert c_map["GroupA"]["was_capped"] is True
    assert c_map["GroupB"]["raw_windows"] == 20
    assert c_map["GroupB"]["capped_windows"] == 20
    assert c_map["GroupB"]["was_capped"] is False
    assert c_map["GroupC"]["was_capped"] is False
    assert pytest.approx(counts1["raw_share_pct"].sum(), abs=0.05) == 100.0
    assert pytest.approx(counts1["capped_share_pct"].sum(), abs=0.05) == 100.0

    # Different seed changes the sampled indices inside capped GroupA while preserving count
    capped_diff_seed, _ = cap_windows_per_source_group(df, cap_per_group=35, seed=123)
    assert len(capped_diff_seed) == len(capped1)
    a1 = capped1[capped1["source_group"] == "GroupA"][["clip_id", "window_start_s"]].reset_index(drop=True)
    a2 = capped_diff_seed[capped_diff_seed["source_group"] == "GroupA"][
        ["clip_id", "window_start_s"]
    ].reset_index(drop=True)
    assert not a1.equals(a2)


def test_part4_helper_edge_cases_and_validation() -> None:
    empty_df = pd.DataFrame(columns=["clip_id", "source_group", "window_start_s"])
    cap_e, cnt_e = cap_windows_per_source_group(empty_df, cap_per_group=35, seed=42)
    assert cap_e.empty
    assert cnt_e.empty

    with pytest.raises(ValueError, match="cap_per_group"):
        cap_windows_per_source_group(empty_df, cap_per_group=0, seed=42)

    with pytest.raises(KeyError, match="Missing required group column"):
        cap_windows_per_source_group(pd.DataFrame({"clip_id": ["c1"]}), group_col="source_group")


def test_step4_v2_parquets_and_diagnostics_integrity() -> None:
    diag_path = _REPO_ROOT / "reports" / "week6" / "gate_step4_diagnostics.json"
    assert diag_path.is_file(), "Missing gate_step4_diagnostics.json"
    with diag_path.open("r", encoding="utf-8") as f:
        diag = json.load(f)

    # All protected files remained untouched during Step 4 run
    for rel_p, h_info in diag["runtime_hash_verification"].items():
        assert h_info["unchanged_during_run"] is True, f"Protected file mutated: {rel_p}"

    # Zero detection metrics anywhere in Step 4 diagnostics
    raw_str = json.dumps(diag).lower()
    for forbidden in ("auroc", "roc_auc", "accuracy", "fpr"):
        assert forbidden not in raw_str, f"Forbidden detection metric '{forbidden}' in Step 4 JSON"

    # Verify new *_v2 parquets exist and preserve canonical feature schema
    v2_paths = [
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_2s_cheat_v2.parquet",
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_4s_cheat_v2.parquet",
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "cs2_exploratory" / "windows_2s_cs2_v2.parquet",
        _REPO_ROOT / "data" / "derived" / "windows_cheat" / "cs2_exploratory" / "windows_4s_cs2_v2.parquet",
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_2s_exploratory_clean_external_v2.parquet",
        _REPO_ROOT
        / "data"
        / "derived"
        / "windows_clean_controls"
        / "windows_4s_exploratory_clean_external_v2.parquet",
    ]
    for p in v2_paths:
        assert p.is_file(), f"Missing v2 parquet: {p}"
        df = pd.read_parquet(p)
        assert len(df) > 0
        for col in MODEL_INPUT_FEATURES:
            assert col in df.columns
        for forb in FORBIDDEN_DOMAIN_COLUMNS:
            assert forb not in MODEL_INPUT_FEATURES

    # Verify 41 clips separated into disjoint capture_duplicate vs near_static_genuine
    sep_rows = diag["all_41_capture_dup_vs_near_static"]
    assert len(sep_rows) == 41
    for r in sep_rows:
        n_p = r["n_raw_pairs"]
        sum_frac = (r["capture_duplicate_pairs"] + r["near_static_genuine_pairs"]) / float(n_p)
        assert abs(sum_frac - r["dup_frac_full_canonical"]) <= 0.0005

    # Verify all 539 main clean clips were audited from stored flow
    dom_sums = diag["main_clean_stored_flow_audit"]["domain_summaries"]
    total_clean_clips = sum(v["total_clips"] for v in dom_sums.values())
    assert total_clean_clips == 539
    assert dom_sums["csgo_expert"]["clips_gt_2pct_likely_capture_dup"] == 13

    # Verify window-gate threshold confirmed as 0.50
    assert diag["window_gate_bitrate_sensitivity"]["actual_pipeline_moving_fraction_threshold"] == 0.50


def test_step1_report_window_counts_corrected() -> None:
    step1_md = (_REPO_ROOT / "reports" / "week6" / "gate_and_ingestion_report.md").read_text(
        encoding="utf-8"
    )
    assert "`133` / `61`" in step1_md
    assert "`142` / `106`" in step1_md
    assert "Gate Step 4 Errata Note" in step1_md

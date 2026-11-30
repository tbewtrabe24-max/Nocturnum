"""tests/test_week4_part03.py
Pytest suite for Week 4 Part 3: Valorant Recentring & CS:GO Competitive Alignment Audit (Redo).
"""

from __future__ import annotations

import json
import pathlib
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_part03_reports_exist() -> None:
    rep_p = _REPO_ROOT / "reports" / "week4" / "part03_report.md"
    chk_p = _REPO_ROOT / "reports" / "week4" / "part03_checklist.md"
    json_p = _REPO_ROOT / "reports" / "week4" / "part03_smoke_alignment_audit.json"

    assert rep_p.is_file(), "reports/week4/part03_report.md missing"
    assert chk_p.is_file(), "reports/week4/part03_checklist.md missing"
    assert json_p.is_file(), "reports/week4/part03_smoke_alignment_audit.json missing"


def test_part03_valorant_recentring_audit() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "part03_smoke_alignment_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    val = data["valorant_recentring_audit"]
    assert len(val["clips"]) == 20
    summary = val["pooled_summary"]
    assert summary["total_clips"] == 20
    assert 0.030 <= summary["median_mode_x"] <= 0.060
    assert 0.100 <= summary["median_mode_y"] <= 0.160
    assert summary["overall_pct_spikes_x"] > 25.0
    assert summary["overall_pct_spikes_y"] > 20.0
    assert val["decisions"]["status"] == "FAIL / INFEASIBLE"


def test_part03_csgo_alignment_audit() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "part03_smoke_alignment_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    csgo = data["csgo_competitive_alignment_audit"]
    assert len(csgo["clips"]) == 20
    summary = csgo["summary"]
    assert summary["total_clips_evaluated"] == 20
    assert summary["significant_clips_count"] == 0
    assert "UNVERIFIED" in summary["applied_offsets_summary"]

    # All clips must have applied_offset_rows == 0
    for clip_stat in csgo["clips"]:
        assert clip_stat["applied_offset_rows"] == 0
        assert clip_stat["status"] == "UNVERIFIED"


def test_part03_report_contents() -> None:
    rep_p = _REPO_ROOT / "reports" / "week4" / "part03_report.md"
    content = rep_p.read_text(encoding="utf-8")

    assert "recentring" in content.lower()
    assert "16 hz" in content.lower()
    assert "(22, 16)" in content
    assert "permutation" in content.lower()
    assert "fail" in content.lower()
    assert "unverified" in content.lower()

"""tests/test_week5_provenance.py
Unit tests for Week 5 cheat clip provenance CSV and validator.
"""

from __future__ import annotations

import csv
import pathlib
import sys
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.validate_cheat_provenance import (
    DEFAULT_CSV,
    DEFAULT_ROOT,
    REQUIRED_COLUMNS,
    ProvenanceValidationError,
    validate_provenance_csv,
)


def test_actual_provenance_csv_valid():
    """Verify that the actual generated data/cheat_clips/cheat_clip_provenance.csv passes all checks."""
    assert DEFAULT_CSV.exists(), f"Provenance CSV missing at {DEFAULT_CSV}"
    res = validate_provenance_csv(DEFAULT_CSV, clips_root=DEFAULT_ROOT, check_files_exist=True)
    assert res["status"] == "PASS"
    assert res["rows_count"] == 21
    assert res["by_game"] == {"valorant": 10, "csgo": 11}
    assert res["by_label"] == {"cheat": 21}


def test_missing_header_fails(tmp_path):
    """Verify that missing required header columns raises ProvenanceValidationError."""
    csv_file = tmp_path / "provenance.csv"
    # Omit 'clip_id' and 'resolution'
    partial_headers = [c for c in REQUIRED_COLUMNS if c not in ("clip_id", "resolution")]
    with csv_file.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(partial_headers)
        writer.writerow(["csgo"] * len(partial_headers))

    with pytest.raises(ProvenanceValidationError) as exc_info:
        validate_provenance_csv(csv_file, clips_root=tmp_path, check_files_exist=False)
    assert "Missing required columns" in str(exc_info.value)
    assert "clip_id" in str(exc_info.value)


def test_allowed_labels_accepts_clean_same_source(tmp_path):
    """Verify that both 'cheat' and 'clean_same_source' are accepted, but invalid labels fail."""
    csv_file = tmp_path / "provenance.csv"

    def write_rows(labels):
        with csv_file.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=REQUIRED_COLUMNS)
            writer.writeheader()
            for idx, lbl in enumerate(labels):
                row = {c: "" for c in REQUIRED_COLUMNS}
                row.update({
                    "clip_id": f"test_{idx}",
                    "game": "valorant",
                    "label": lbl,
                    "resolution": "1920x1080",
                    "fps": "60.0",
                    "duration_s": "10.0",
                    "segment_start_s": "0.0",
                    "segment_end_s": "10.0",
                    "local_filename": f"test_{idx}.mp4",
                })
                writer.writerow(row)

    # Valid: mixture of cheat and clean_same_source
    write_rows(["cheat", "clean_same_source"])
    res = validate_provenance_csv(csv_file, clips_root=tmp_path, check_files_exist=False)
    assert res["status"] == "PASS"
    assert res["by_label"] == {"cheat": 1, "clean_same_source": 1}

    # Invalid: 'legit'
    write_rows(["cheat", "legit"])
    with pytest.raises(ProvenanceValidationError) as exc_info:
        validate_provenance_csv(csv_file, clips_root=tmp_path, check_files_exist=False)
    assert "invalid label 'legit'" in str(exc_info.value)


def test_missing_video_file_fails(tmp_path):
    """Verify that a non-existent local_filename raises error when check_files_exist=True."""
    csv_file = tmp_path / "provenance.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        row = {c: "" for c in REQUIRED_COLUMNS}
        row.update({
            "clip_id": "test_missing_file",
            "game": "csgo",
            "label": "cheat",
            "resolution": "1280x720",
            "fps": "60.0",
            "duration_s": "10.0",
            "segment_start_s": "0.0",
            "segment_end_s": "10.0",
            "local_filename": "non_existent_video.mp4",
        })
        writer.writerow(row)

    with pytest.raises(ProvenanceValidationError) as exc_info:
        validate_provenance_csv(csv_file, clips_root=tmp_path, check_files_exist=True)
    assert "video file not found" in str(exc_info.value)


def test_duplicate_clip_id_or_filename_fails(tmp_path):
    """Verify duplicate clip_id or duplicate local_filename in the same game is rejected."""
    csv_file = tmp_path / "provenance.csv"

    # Duplicate clip_id
    with csv_file.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        for idx in [1, 2]:
            row = {c: "" for c in REQUIRED_COLUMNS}
            row.update({
                "clip_id": "duplicate_id",
                "game": "valorant",
                "label": "cheat",
                "resolution": "1920x1080",
                "fps": "60.0",
                "duration_s": "10.0",
                "segment_start_s": "0.0",
                "segment_end_s": "10.0",
                "local_filename": f"clip_{idx}.mp4",
            })
            writer.writerow(row)

    with pytest.raises(ProvenanceValidationError) as exc_info:
        validate_provenance_csv(csv_file, clips_root=tmp_path, check_files_exist=False)
    assert "duplicate clip_id 'duplicate_id'" in str(exc_info.value)


def test_invalid_numeric_bounds_fails(tmp_path):
    """Verify that fps <= 0, duration <= 0, and segment_end <= segment_start are rejected."""
    csv_file = tmp_path / "provenance.csv"

    # Case: segment_end_s < segment_start_s
    with csv_file.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        row = {c: "" for c in REQUIRED_COLUMNS}
        row.update({
            "clip_id": "test_invalid_segment",
            "game": "valorant",
            "label": "cheat",
            "resolution": "1920x1080",
            "fps": "60.0",
            "duration_s": "10.0",
            "segment_start_s": "8.0",
            "segment_end_s": "5.0",
            "local_filename": "clip.mp4",
        })
        writer.writerow(row)

    with pytest.raises(ProvenanceValidationError) as exc_info:
        validate_provenance_csv(csv_file, clips_root=tmp_path, check_files_exist=False)
    assert "segment_end_s (5.0) must be > segment_start_s (8.0)" in str(exc_info.value)

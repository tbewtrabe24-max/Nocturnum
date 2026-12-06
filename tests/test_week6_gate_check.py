"""tests/test_week6_gate_check.py
Unit tests verifying Week 6 gate check & protected artifact invariants:
1. Provenance CSV validator executes cleanly without mutating the human-edited CSV
   (dynamic pre-run vs post-run hash check — never pinned to a static hash so future
   human edits do not break the test).
2. Expected same-source clean folders data/cheat_clips/<game>/clean remain absent, while
   data/clean_clips/<game> originals remain untouched.
3. Frozen machine artifacts (configs/week6_frozen.yaml, Week 6 models, clean and cheat
   window parquets) remain unmodified with exact row counts.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.validate_cheat_provenance import DEFAULT_CLEAN_CSV, validate_provenance_csv


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def test_provenance_validator_preserves_human_csv_hash_dynamically() -> None:
    """Compares human-edited CSV hashes before and after running the validator,
    ensuring scripts never modify human-edited CSVs without brittle static hash pins."""
    cheat_csv = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
    clean_csv = DEFAULT_CLEAN_CSV

    pre_cheat_sha = _sha256(cheat_csv)
    pre_clean_sha = _sha256(clean_csv) if clean_csv.is_file() else None

    res = validate_provenance_csv(
        cheat_csv,
        cheat_csv.parent,
        check_files_exist=True,
        companion_clean_csv=clean_csv if clean_csv.is_file() else None,
    )

    post_cheat_sha = _sha256(cheat_csv)
    post_clean_sha = _sha256(clean_csv) if clean_csv.is_file() else None

    assert pre_cheat_sha == post_cheat_sha, "Validator mutated cheat_clip_provenance.csv!"
    assert pre_clean_sha == post_clean_sha, "Validator mutated clean_clip_provenance.csv!"
    assert res["status"] == "PASS"
    assert res["total_rows"] >= 21


def test_gate_directory_state() -> None:
    assert not (_REPO_ROOT / "data" / "cheat_clips" / "csgo" / "clean").exists()
    assert not (_REPO_ROOT / "data" / "cheat_clips" / "valorant" / "clean").exists()
    assert len(list((_REPO_ROOT / "data" / "clean_clips" / "csgo").glob("*.mp4"))) >= 10
    assert len(list((_REPO_ROOT / "data" / "clean_clips" / "valorant").glob("*.mp4"))) >= 10


def test_protected_machine_artifacts_untouched_and_unmerged() -> None:
    audit_path = _REPO_ROOT / "reports" / "week6" / "gate_and_ingestion_audit.json"
    with audit_path.open("r", encoding="utf-8") as f:
        audit = json.load(f)

    for rel_path, meta in audit["protected_files_hashes"].items():
        if rel_path == "data/cheat_clips/cheat_clip_provenance.csv":
            # Human-edited CSV is checked dynamically before/after each script run, never hash-pinned
            assert (_REPO_ROOT / rel_path).is_file()
            continue
        fp = _REPO_ROOT / rel_path
        assert fp.is_file(), f"Protected file missing: {rel_path}"
        assert _sha256(fp) == meta["sha256"], f"Protected file modified: {rel_path}"

    w2 = pd.read_parquet(_REPO_ROOT / "data" / "derived" / "windows" / "windows_2s.parquet")
    w4 = pd.read_parquet(_REPO_ROOT / "data" / "derived" / "windows" / "windows_4s.parquet")
    wc2 = pd.read_parquet(_REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_2s_cheat.parquet")
    wc4 = pd.read_parquet(_REPO_ROOT / "data" / "derived" / "windows_cheat" / "windows_4s_cheat.parquet")

    assert len(w2) == 12042
    assert len(w4) == 5774
    assert len(wc2) == 275
    assert len(wc4) == 167

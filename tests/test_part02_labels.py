"""tests/test_part02_labels.py
Pytest suite for Part 2: Label loaders, schema validation, and alignment audit.
"""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.labels import (
    CSGO_EXPECTED_COLUMNS,
    VALORANT_EXPECTED_COLUMNS,
    load_csgo_labels,
    load_valorant_actions,
    parse_csgo_filename_ticks,
)
from nocturnum.paths import get_paths


def test_parse_csgo_filename_ticks() -> None:
    test_str = "g151-c-20220402212855368210429_de_dust2_round10_t_tick_99900_107913_player_76561198146323670.mp4"
    res = parse_csgo_filename_ticks(test_str)
    assert res == (99900, 107913)

    assert parse_csgo_filename_ticks("expert_1654766145.mp4") is None
    assert parse_csgo_filename_ticks("random_name_without_ticks.csv") is None


def test_load_csgo_labels_expert() -> None:
    paths = get_paths()
    expert_csvs = list(paths.raw_csgo_expert.rglob("expert_*.csv"))
    assert len(expert_csvs) > 0, "No expert CSV labels found"

    sample_csv = [c for c in expert_csvs if "1654766145" in c.name][0]
    df = load_csgo_labels(sample_csv)

    assert len(df) == 660, f"Expected 660 rows for expert_1654766145, got {len(df)}"
    assert list(df.columns) == CSGO_EXPECTED_COLUMNS
    assert (df["clockTime"] == 0).all()
    assert (df["tick"] == 0).all()
    assert df["mouse_x"].mode().iloc[0] == 22
    assert df["mouse_y"].mode().iloc[0] == 28


def test_load_csgo_labels_competitive() -> None:
    paths = get_paths()
    comp_csvs = list(paths.raw_csgo_competitive.rglob("g151*.csv"))
    assert len(comp_csvs) > 0, "No competitive CSV labels found"

    # Find the 784-row sample clip
    sample_784 = [c for c in comp_csvs if "tick_1159_8951" in c.name]
    assert len(sample_784) > 0, "Sample 784-row competitive CSV not found"
    df = load_csgo_labels(sample_784[0])

    assert len(df) == 784
    assert list(df.columns) == CSGO_EXPECTED_COLUMNS
    assert df["tick"].min() == 2687
    assert df["tick"].max() == 8951
    assert (np.diff(df["tick"].values) == 8).all()
    assert df["mouse_x"].mode().iloc[0] == 22
    assert df["mouse_y"].mode().iloc[0] == 16


def test_load_valorant_actions() -> None:
    paths = get_paths()
    val_csvs = [p for p in paths.raw_valorant.rglob("*_actions.csv") if ".cache" not in p.parts]
    assert len(val_csvs) > 0, "No Valorant action CSVs found"

    sample_1320 = [c for c in val_csvs if "1767597112187" in c.name]
    assert len(sample_1320) > 0, "Sample 1320-frame Valorant CSV not found"
    df = load_valorant_actions(sample_1320[0])

    assert len(df) == 1320
    assert list(df.columns) == VALORANT_EXPECTED_COLUMNS
    assert "MOUSE_DX" in df.columns
    assert "MOSUE_DX" not in df.columns
    assert (df["FRAME"].values == np.arange(1, 1321)).all()

    # MOUSE_DX == diff(MOUSE_X)
    mx = df["MOUSE_X"].values
    dx = df["MOUSE_DX"].values
    assert np.allclose(dx[1:], np.diff(mx), atol=1e-4)


def test_labels_audit_csv_output() -> None:
    audit_csv = _REPO_ROOT / "data" / "derived" / "labels_audit.csv"
    assert audit_csv.is_file(), "labels_audit.csv not generated"

    df = pd.read_csv(audit_csv)
    assert len(df) == 494

    # Check subset counts
    assert len(df[df["subset"] == "csgo_expert"]) == 13
    assert len(df[df["subset"] == "csgo_competitive"]) == 355
    assert len(df[df["subset"] == "valorant"]) == 126

    # Valorant assertions
    val = df[df["subset"] == "valorant"]
    assert (val["rows_equal_frames"] == True).all()
    assert (val["dx_equals_diff_mx"] == True).all()
    assert val["spike_share"].mean() > 0.40

    # Expert assertions
    exp = df[df["subset"] == "csgo_expert"]
    assert (exp["nb_label_rows"] > 0).all()
    assert (exp["tick_min"] == 0).all()
    assert (exp["clock_time_first"] == 0).all()

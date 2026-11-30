"""src/nocturnum/labels.py
Label loaders, schema validation, and filename tick parsing for Nocturnum.
"""

from __future__ import annotations

import pathlib
import re
from typing import Optional, Tuple

import pandas as pd

CSGO_EXPECTED_COLUMNS = [
    "clockTime",
    "tick",
    "w",
    "a",
    "s",
    "d",
    "mouse_x",
    "mouse_y",
    "is_fire",
    "is_scope",
    "is_jump",
    "is_crouch",
    "is_walking",
    "is_reload",
    "is_e",
    "switch",
]

VALORANT_EXPECTED_COLUMNS = [
    "FRAME",
    "W",
    "S",
    "Q",
    "E",
    "D",
    "A",
    "SHIFT",
    "CTRL",
    "SPACE",
    "MOUSE_L",
    "MOUSE_R",
    "MOUSE_X",
    "MOUSE_Y",
    "MOUSE_DX",
    "MOUSE_DY",
]


def parse_csgo_filename_ticks(path: pathlib.Path | str) -> Optional[Tuple[int, int]]:
    """Extract (start_tick, end_tick) from filename containing tick_<start>_<end>."""
    name = pathlib.Path(path).name
    m = re.search(r"tick_(\d+)_(\d+)", name)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def load_csgo_labels(path: pathlib.Path | str) -> pd.DataFrame:
    """Load CS:GO label CSV (TAB-delimited, CRLF) and validate columns & types.

    Raises:
        FileNotFoundError: if path does not exist.
        ValueError: if required columns are missing.
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CS:GO label file not found: {p}")

    df = pd.read_csv(p, sep="\t")

    missing = [c for c in CSGO_EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CS:GO label file {p.name} missing columns: {missing}")

    # Ensure correct ordering and integer dtypes
    df = df[CSGO_EXPECTED_COLUMNS].copy()
    for col in CSGO_EXPECTED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")

    return df


def load_valorant_actions(path: pathlib.Path | str) -> pd.DataFrame:
    """Load Valorant action CSV (comma-delimited), fix MOSUE_DX typo, and validate schema.

    Raises:
        FileNotFoundError: if path does not exist.
        ValueError: if required columns are missing or FRAME is malformed.
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Valorant action file not found: {p}")

    df = pd.read_csv(p)

    # Rename MOSUE_DX typo if present
    if "MOSUE_DX" in df.columns:
        df = df.rename(columns={"MOSUE_DX": "MOUSE_DX"})

    missing = [c for c in VALORANT_EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Valorant action file {p.name} missing columns: {missing}")

    df = df[VALORANT_EXPECTED_COLUMNS].copy()

    # Convert FRAME to int and check contiguity
    df["FRAME"] = pd.to_numeric(df["FRAME"], errors="coerce").astype("int64")
    for col in ["W", "S", "Q", "E", "D", "A", "SHIFT", "CTRL", "SPACE", "MOUSE_L", "MOUSE_R"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")
    for col in ["MOUSE_X", "MOUSE_Y", "MOUSE_DX", "MOUSE_DY"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float64")

    return df

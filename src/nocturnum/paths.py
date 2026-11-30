"""src/nocturnum/paths.py
Loads configs/paths.yaml and exposes typed Path objects.
Raises a clear ValueError if any required key still contains TODO_FILL_ME.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Optional

import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PATHS_YAML = _REPO_ROOT / "configs" / "paths.yaml"
_TODO_SENTINEL = "TODO_FILL_ME"


def _load_yaml() -> dict:
    if not _PATHS_YAML.exists():
        raise FileNotFoundError(
            f"configs/paths.yaml not found at {_PATHS_YAML}. "
            "Run Part 0 scaffold first."
        )
    with _PATHS_YAML.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _require(data: dict, key: str) -> pathlib.Path:
    """Return a Path for *key*, raising ValueError if it is still TODO."""
    value = data.get(key, _TODO_SENTINEL)
    if str(value).strip() == _TODO_SENTINEL:
        raise ValueError(
            f"\n\nconfigs/paths.yaml: '{key}' is still set to TODO_FILL_ME.\n"
            f"Please open  {_PATHS_YAML}\n"
            f"and replace TODO_FILL_ME with the real absolute path before continuing."
        )
    return pathlib.Path(str(value))


def _optional(data: dict, key: str) -> Optional[pathlib.Path]:
    """Return a Path for *key*, or None if it is still TODO."""
    value = data.get(key, _TODO_SENTINEL)
    if str(value).strip() == _TODO_SENTINEL:
        return None
    return pathlib.Path(str(value))


class Paths:
    """Container for all configured data paths."""

    def __init__(self) -> None:
        data = _load_yaml()
        self.raw_csgo_expert: pathlib.Path = _require(data, "raw_csgo_expert")
        self.raw_csgo_competitive: pathlib.Path = _require(data, "raw_csgo_competitive")
        self.raw_valorant: pathlib.Path = _require(data, "raw_valorant")
        self.raw_teapearce_hdf5: Optional[pathlib.Path] = _optional(
            data, "raw_teapearce_hdf5"
        )

    def __repr__(self) -> str:  # pragma: no cover
        lines = [
            f"  raw_csgo_expert      = {self.raw_csgo_expert}",
            f"  raw_csgo_competitive = {self.raw_csgo_competitive}",
            f"  raw_valorant         = {self.raw_valorant}",
            f"  raw_teapearce_hdf5   = {self.raw_teapearce_hdf5}",
        ]
        return "Paths(\n" + "\n".join(lines) + "\n)"


def get_paths() -> Paths:
    """Load and return all required paths.  Raises ValueError on TODO values."""
    return Paths()


if __name__ == "__main__":
    try:
        p = get_paths()
        print(p)
    except ValueError as exc:
        print(f"[paths.py] {exc}", file=sys.stderr)
        sys.exit(1)

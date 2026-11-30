"""tests/test_part00_scaffold.py
Part 0 scaffold verification tests.
Run with: pytest tests/test_part00_scaffold.py -v
"""

import pathlib
import sys

import pytest
import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Folder structure
# ---------------------------------------------------------------------------

REQUIRED_DIRS = [
    "configs",
    "data/raw",
    "data/derived",
    "src/nocturnum",
    "scripts",
    "notebooks",
    "reports",
    "reports/figs",
    "tests",
    "docs",
]


@pytest.mark.parametrize("folder", REQUIRED_DIRS)
def test_folder_exists(folder: str) -> None:
    p = REPO / folder
    assert p.is_dir(), f"Missing folder: {p}"


REQUIRED_GITKEEP = [
    "configs/.gitkeep",
    "data/raw/.gitkeep",
    "data/derived/.gitkeep",
    "src/nocturnum/.gitkeep",
    "scripts/.gitkeep",
    "notebooks/.gitkeep",
    "reports/.gitkeep",
    "reports/figs/.gitkeep",
    "tests/.gitkeep",
    "docs/.gitkeep",
]


@pytest.mark.parametrize("gk", REQUIRED_GITKEEP)
def test_gitkeep_exists(gk: str) -> None:
    p = REPO / gk
    assert p.exists(), f"Missing .gitkeep: {p}"


# ---------------------------------------------------------------------------
# paths.yaml has TODO_FILL_ME (intentionally, for user to fill before Part 1)
# ---------------------------------------------------------------------------

def test_paths_yaml_exists() -> None:
    p = REPO / "configs" / "paths.yaml"
    assert p.is_file(), f"configs/paths.yaml missing: {p}"


def test_paths_yaml_has_required_keys() -> None:
    p = REPO / "configs" / "paths.yaml"
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    required = [
        "raw_csgo_expert",
        "raw_csgo_competitive",
        "raw_valorant",
        "raw_teapearce_hdf5",
    ]
    for key in required:
        assert key in data, f"Key '{key}' missing from paths.yaml"


def test_paths_yaml_values_are_set() -> None:
    """Verify that configured paths are non-empty."""
    p = REPO / "configs" / "paths.yaml"
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    for key in ("raw_csgo_expert", "raw_csgo_competitive", "raw_valorant"):
        val = str(data.get(key, "")).strip()
        assert val != "", f"Path '{key}' is empty"


# ---------------------------------------------------------------------------
# paths.py raises ValueError on TODO values
# ---------------------------------------------------------------------------

def test_paths_module_raises_on_todo(monkeypatch: pytest.MonkeyPatch) -> None:
    """paths.get_paths() must raise ValueError when paths.yaml has TODO values."""
    sys.path.insert(0, str(REPO / "src"))
    from nocturnum import paths as paths_mod  # type: ignore

    monkeypatch.setattr(paths_mod, "_load_yaml", lambda: {"raw_csgo_expert": "TODO_FILL_ME"})
    with pytest.raises(ValueError, match="TODO_FILL_ME"):
        paths_mod.get_paths()


# ---------------------------------------------------------------------------
# docs files
# ---------------------------------------------------------------------------

def test_project_context_exists() -> None:
    p = REPO / "docs" / "PROJECT_CONTEXT.md"
    assert p.is_file(), "docs/PROJECT_CONTEXT.md is missing"


def test_project_context_not_empty() -> None:
    p = REPO / "docs" / "PROJECT_CONTEXT.md"
    text = p.read_text(encoding="utf-8")
    assert len(text) > 500, "PROJECT_CONTEXT.md is suspiciously short"


def test_project_context_key_numbers_present() -> None:
    """A few specific dataset numbers must appear verbatim."""
    p = REPO / "docs" / "PROJECT_CONTEXT.md"
    text = p.read_text(encoding="utf-8")
    checks = {
        "800×600": "CS:GO resolution",
        "1,703": "expert frame count 1",
        "2,843": "expert frame count 2",
        "32 fps": "CS:GO fps",
        "1920×1200": "Valorant resolution",
        "60 fps": "Valorant fps",
        "1,320": "Valorant frame count",
    }
    for needle, desc in checks.items():
        assert needle in text, f"PROJECT_CONTEXT.md missing '{needle}' ({desc})"


def test_progress_md_exists() -> None:
    p = REPO / "docs" / "PROGRESS.md"
    assert p.is_file(), "docs/PROGRESS.md is missing"


def test_progress_md_has_headings() -> None:
    p = REPO / "docs" / "PROGRESS.md"
    text = p.read_text(encoding="utf-8")
    for heading in ("Completed parts", "My decisions", "Current config values", "Unresolved issues"):
        assert heading in text, f"PROGRESS.md missing heading: '{heading}'"


# ---------------------------------------------------------------------------
# requirements.txt contains the required packages (no torch)
# ---------------------------------------------------------------------------

def test_requirements_no_torch() -> None:
    p = REPO / "requirements.txt"
    text = p.read_text(encoding="utf-8").lower()
    assert "torch" not in text, "requirements.txt must NOT include torch in Week 2"


def test_requirements_has_week2_packages() -> None:
    p = REPO / "requirements.txt"
    text = p.read_text(encoding="utf-8").lower()
    for pkg in ("numpy", "pandas", "opencv", "matplotlib", "pyyaml", "pytest", "tqdm", "pyarrow", "jupyter"):
        assert pkg in text, f"requirements.txt missing '{pkg}'"

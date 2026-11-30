"""tests/test_part01_probe.py
Pytest suite for Part 1: Video Inventory and probe module.
"""

from __future__ import annotations

import pathlib
import sys
import pytest
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

# pyrefly: ignore [missing-import]
from nocturnum.paths import get_paths
from nocturnum.probe import check_mp4_audio, find_matching_label, probe_single_video


def test_probe_single_video_keys() -> None:
    paths = get_paths()
    expert_vids = list(paths.raw_csgo_expert.rglob("expert_*.mp4"))
    assert len(expert_vids) > 0, "No expert videos found to probe"
    sample = expert_vids[0]

    rec = probe_single_video(sample, "csgo_expert", max_pts_frames=50)

    required_keys = [
        "subset",
        "clip_id",
        "video_path",
        "label_path",
        "label_pairing_method",
        "resolution_group",
        "width",
        "height",
        "fps",
        "fps_str",
        "nb_frames_metadata",
        "nb_frames_decoded",
        "duration_s",
        "codec",
        "pix_fmt",
        "has_audio",
        "pts_delta_min_s",
        "pts_delta_max_s",
    ]
    for k in required_keys:
        assert k in rec, f"Key '{k}' missing from probe result"

    assert rec["width"] == 800
    assert rec["height"] == 600
    assert rec["resolution_group"] == "800x600"
    assert rec["fps"] == 32.0
    assert rec["nb_frames_decoded"] > 0
    assert rec["has_audio"] is False


def test_audio_detection() -> None:
    paths = get_paths()
    expert_vids = list(paths.raw_csgo_expert.rglob("expert_*.mp4"))
    val_vids = [p for p in paths.raw_valorant.rglob("*.mp4") if ".cache" not in p.parts]

    if expert_vids:
        assert check_mp4_audio(expert_vids[0]) is False, "Expert video should have no audio"
    if val_vids:
        assert check_mp4_audio(val_vids[0]) is True, "Valorant video should have audio track"


def test_manifest_csv_exists_and_valid() -> None:
    manifest_path = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    if not manifest_path.exists():
        pytest.skip("manifest.csv not yet generated")

    df = pd.read_csv(manifest_path)
    assert len(df) > 0, "manifest.csv is empty"

    expected_cols = [
        "subset",
        "clip_id",
        "video_path",
        "label_path",
        "label_pairing_method",
        "resolution_group",
        "width",
        "height",
        "fps",
        "fps_str",
        "nb_frames_metadata",
        "nb_frames_decoded",
        "duration_s",
        "codec",
        "pix_fmt",
        "has_audio",
        "pts_delta_min_s",
        "pts_delta_max_s",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Column '{col}' missing from manifest.csv"

    # Verify subsets present
    subsets = df["subset"].unique().tolist()
    assert "csgo_expert" in subsets
    assert "csgo_competitive" in subsets
    assert "valorant" in subsets


def test_frame_counts_and_spacing() -> None:
    manifest_path = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    if not manifest_path.exists():
        pytest.skip("manifest.csv not yet generated")

    df = pd.read_csv(manifest_path)
    # Metadata frame count must equal decoded frame count
    diff = df[df["nb_frames_metadata"] != df["nb_frames_decoded"]]
    assert len(diff) == 0, f"{len(diff)} clips had metadata != decoded frame count"

    # Frame spacing must be constant across sampled PTS
    varying = df[df["pts_delta_min_s"] != df["pts_delta_max_s"]]
    assert len(varying) == 0, f"{len(varying)} clips had non-constant frame spacing"


def test_subset_dataset_facts() -> None:
    manifest_path = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    if not manifest_path.exists():
        pytest.skip("manifest.csv not yet generated")

    df = pd.read_csv(manifest_path)

    # csgo_expert
    exp = df[df["subset"] == "csgo_expert"]
    assert len(exp) == 13
    assert (exp["width"] == 800).all() and (exp["height"] == 600).all()
    assert (exp["fps"] == 32.0).all()
    assert (~exp["has_audio"]).all()

    # csgo_competitive
    comp = df[df["subset"] == "csgo_competitive"]
    assert len(comp) == 355
    assert (comp["width"] == 800).all() and (comp["height"] == 600).all()
    assert (comp["fps"] == 32.0).all()
    assert (comp["has_audio"]).all()

    # valorant
    val = df[df["subset"] == "valorant"]
    assert len(val) == 126
    assert (val["fps"] == 60.0).all()
    assert (val["has_audio"]).all()

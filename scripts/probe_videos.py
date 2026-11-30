"""scripts/probe_videos.py
Inventory all raw videos, extract properties, build manifest.csv,
and report differences against DATASET FACTS.
Implements label pairing union: (a) meta.csv, (b) exact stem, (c) normalized-name.
"""

from __future__ import annotations

import pathlib
import re
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import pandas as pd
from tqdm import tqdm

from nocturnum.paths import get_paths
from nocturnum.probe import check_mp4_audio, probe_single_video


def extract_csgo_comp_key(name: str) -> tuple[str, str, str, str] | None:
    """Extract (match_prefix, round_id, side, player_id) from filename."""
    m = re.match(r"(g151-[a-z]-\d+_de_dust2)_(round\d+)_([a-z]+)_tick_\d+_\d+_(player_\d+)", name)
    if m:
        return (m.group(1), m.group(2), m.group(3), m.group(4))
    return None


def index_csgo_competitive_labels(csgo_root: pathlib.Path, comp_vids: list[pathlib.Path]) -> tuple[
    dict[str, tuple[pathlib.Path, str]],
    dict[str, int],
]:
    """Pair CS:GO competitive clips using union of:
    (a) meta.csv pairs
    (b) exact stem matches
    (c) normalized-name match on prefix and round id
    """
    counts = {"meta_csv": 0, "exact_stem": 0, "normalized_name": 0, "unlabeled": 0}
    paired: dict[str, tuple[pathlib.Path, str]] = {}

    # Gather all CSVs in labels folder
    all_csvs = {f.name: f for f in csgo_root.rglob("*.csv") if not f.name.startswith(".")}

    # (a) meta.csv
    meta_csv = csgo_root / "meta.csv"
    meta_pairs: dict[str, pathlib.Path] = {}
    if meta_csv.exists():
        with meta_csv.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    v_name = pathlib.Path(parts[0]).name
                    l_rel = pathlib.Path(parts[1])
                    l_path = csgo_root / l_rel
                    if not l_path.exists():
                        alt = csgo_root / "labels" / l_rel
                        if alt.exists():
                            l_path = alt
                    if l_path.exists():
                        meta_pairs[v_name] = l_path

    # Build normalized name index
    norm_csv_index: dict[tuple[str, str, str, str], list[pathlib.Path]] = {}
    for name, p in all_csvs.items():
        k = extract_csgo_comp_key(name)
        if k:
            norm_csv_index.setdefault(k, []).append(p)

    # Resolve pairings for each competitive video
    for v in comp_vids:
        v_name = v.name
        # Check (a) meta.csv
        if v_name in meta_pairs:
            paired[v_name] = (meta_pairs[v_name], "meta_csv")
            counts["meta_csv"] += 1
            continue

        # Check (b) exact stem
        stem_csv = f"{v.stem}.csv"
        if stem_csv in all_csvs:
            paired[v_name] = (all_csvs[stem_csv], "exact_stem")
            counts["exact_stem"] += 1
            continue

        # Check (c) normalized name
        k = extract_csgo_comp_key(v_name)
        if k and k in norm_csv_index and len(norm_csv_index[k]) == 1:
            paired[v_name] = (norm_csv_index[k][0], "normalized_name")
            counts["normalized_name"] += 1
            continue

        # Unlabeled
        counts["unlabeled"] += 1

    return paired, counts


def build_manifest() -> pd.DataFrame:
    paths = get_paths()
    derived_dir = _REPO_ROOT / "data" / "derived"
    derived_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = derived_dir / "manifest.csv"

    # Index CS:GO expert labels
    expert_csvs = {f.name: f for f in paths.raw_csgo_expert.rglob("*.csv") if f.name.startswith("expert_")}

    # Collect competitive video paths
    comp_vids = []
    if paths.raw_csgo_competitive.exists():
        for v in sorted(paths.raw_csgo_competitive.rglob("*.mp4")):
            if not v.name.startswith("expert_") and not v.name.startswith("."):
                comp_vids.append(v)

    # Index competitive pairings
    comp_paired, comp_counts = index_csgo_competitive_labels(paths.raw_csgo_competitive, comp_vids)

    print("\n--- CS:GO Competitive Label Pairing Results ---")
    print(f"  (a) meta.csv pairs:           {comp_counts['meta_csv']}")
    print(f"  (b) exact stem matches:       {comp_counts['exact_stem']}")
    print(f"  (c) normalized-name matches:  {comp_counts['normalized_name']}")
    print(f"  Total resolved labeled pairs: {len(comp_paired)} / {len(comp_vids)}")
    print(f"  Unlabeled clips (baseline):   {comp_counts['unlabeled']}")

    # Collect all video items
    items_to_probe: list[tuple[str, pathlib.Path, pathlib.Path | None, str]] = []

    # 1. csgo_expert
    if paths.raw_csgo_expert.exists():
        for v in sorted(paths.raw_csgo_expert.rglob("*.mp4")):
            if v.name.startswith("expert_"):
                csv_file = expert_csvs.get(f"{v.stem}.csv")
                method = "csgo_expert_stem" if csv_file else "unlabeled"
                items_to_probe.append(("csgo_expert", v, csv_file, method))

    # 2. csgo_competitive
    for v in comp_vids:
        if v.name in comp_paired:
            l_path, method = comp_paired[v.name]
            items_to_probe.append(("csgo_competitive", v, l_path, method))
        else:
            items_to_probe.append(("csgo_competitive", v, None, "unlabeled"))

    # 3. valorant
    if paths.raw_valorant.exists():
        for v in sorted(paths.raw_valorant.rglob("*.mp4")):
            if ".cache" not in v.parts and not v.name.startswith("."):
                candidate = v.parent / f"{v.stem}_actions.csv"
                l_path = candidate if candidate.exists() else None
                method = "valorant_action" if l_path else "unlabeled"
                items_to_probe.append(("valorant", v, l_path, method))

    print(f"\nTotal videos to probe: {len(items_to_probe)}")

    records = []
    for subset, v_path, l_path, method in tqdm(items_to_probe, desc="Probing videos"):
        rec = probe_single_video(
            video_path=v_path,
            subset=subset,
            label_path=l_path,
            label_pairing_method=method,
        )
        records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(manifest_csv, index=False)
    print(f"\nManifest saved to {manifest_csv} ({len(df)} rows).")
    return df


def analyze_manifest(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("VIDEO INVENTORY SUMMARY BY SUBSET")
    print("=" * 80)

    for subset, grp in df.groupby("subset"):
        print(f"\nSubset: {subset} (total: {len(grp)} videos)")
        print(f"  Resolution groups: {grp['resolution_group'].value_counts().to_dict()}")
        print(f"  FPS values: {grp['fps'].unique().tolist()}")
        print(f"  Codecs: {grp['codec'].unique().tolist()}")
        print(f"  Audio tracks present: {grp['has_audio'].value_counts().to_dict()}")
        print(f"  Frames decoded (min/max): {grp['nb_frames_decoded'].min()} / {grp['nb_frames_decoded'].max()}")
        print(f"  Label pairings: {grp['label_pairing_method'].value_counts().to_dict()}")
        labeled_count = (grp["label_path"] != "unlabeled").sum()
        print(f"  Labeled clips: {labeled_count} / {len(grp)}")

    print("\n" + "=" * 80)
    print("FLAGGED DISCREPANCIES")
    print("=" * 80)

    meta_diff = df[df["nb_frames_metadata"] != df["nb_frames_decoded"]]
    if len(meta_diff) > 0:
        print(f"[FLAG] {len(meta_diff)} videos have nb_frames_metadata != nb_frames_decoded.")
    else:
        print("[OK] nb_frames_metadata equals nb_frames_decoded for all videos.")

    non_const = df[df["pts_delta_min_s"] != df["pts_delta_max_s"]]
    if len(non_const) > 0:
        print(f"[FLAG] {len(non_const)} videos have non-constant frame spacing.")
    else:
        print("[OK] Frame spacing is strictly constant across the initial 500 frames for all videos.")


if __name__ == "__main__":
    df = build_manifest()
    analyze_manifest(df)

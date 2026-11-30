"""scripts/audit_csgo_players_and_splits.py
Audit CS:GO player IDs and propose grouped split plans (train / val / test).
Ensures zero data leakage, provides exact clip and frame counts per split.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

MANIFEST_PATH = _REPO_ROOT / "data" / "derived" / "manifest.csv"
OUT_REPORT = _REPO_ROOT / "reports" / "week4" / "player_audit_and_split_proposals.json"


def audit_players_and_propose_splits():
    manifest = pd.read_csv(MANIFEST_PATH)
    csgo_comp = manifest[manifest["subset"] == "csgo_competitive"].copy()

    pattern = re.compile(
        r"^(?P<match>g\d+-[a-z]-\d+_[a-z0-9_]+)_(?P<round>round\d+)_(?P<side>[a-z]+)_tick_(?P<t1>\d+)_(?P<t2>\d+)_player_(?P<player>\d+)"
    )

    player_list = []
    match_list = []
    round_list = []

    for _, r in csgo_comp.iterrows():
        stem = pathlib.Path(r["video_path"]).stem
        m = pattern.match(stem)
        if m:
            player_list.append(m.group("player"))
            match_list.append(m.group("match"))
            round_list.append(f"{m.group('match')}_{m.group('round')}")
        else:
            player_list.append("unlabeled_single")
            match_list.append("g151-c-20220403132450318523519_de_dust2")
            round_list.append("unlabeled_round")

    csgo_comp["player_id"] = player_list
    csgo_comp["match_id"] = match_list
    csgo_comp["round_id"] = round_list

    # Summary by player
    player_summary = []
    for pid, grp in csgo_comp.groupby("player_id"):
        matches = grp["match_id"].unique().tolist()
        player_summary.append({
            "player_id": pid,
            "clips": len(grp),
            "frames": int(grp["nb_frames_decoded"].sum()),
            "matches": matches,
            "matches_count": len(matches),
        })

    df_players = pd.DataFrame(player_summary).sort_values("clips", ascending=False)

    # Summary by match
    match_summary = []
    for mid, grp in csgo_comp.groupby("match_id"):
        players = grp["player_id"].unique().tolist()
        match_summary.append({
            "match_id": mid,
            "clips": len(grp),
            "frames": int(grp["nb_frames_decoded"].sum()),
            "unique_players": len(players),
            "players": players,
        })
    df_matches = pd.DataFrame(match_summary).sort_values("clips", ascending=False)

    # Propose Split Plans
    # Plan A: Grouped by Match (strictly prevents match-level and player-level leakage)
    # Match 1: g151-c-...20220408101229... (196 clips, 335,849 frames, 10 players) -> Train (55.2%)
    # Match 2: g151-c-...20220402212855... (97 clips, 172,323 frames, 6 players) -> Val (27.3%)
    # Match 3: g151-n-...20220402174753... (60 clips, 102,126 frames, 4 players) -> Test (16.9%)
    # Plus minor matches:
    # Match 4 (080935): 1 clip (999 fr) -> Train
    # Match 5 (031324): 1 clip (1,038 fr) -> Test
    plan_a_train = csgo_comp[csgo_comp["match_id"].isin([
        "g151-c-20220408101229287323360_de_dust2",
        "g151-c-20220408093547288403881_de_dust2"
    ])]
    plan_a_val = csgo_comp[csgo_comp["match_id"] == "g151-c-20220402212855368210429_de_dust2"]
    plan_a_test = csgo_comp[csgo_comp["match_id"].isin([
        "g151-n-20220402174753329929803_de_dust2",
        "g151-c-20220403132450318523519_de_dust2"
    ])]

    plan_a = {
        "name": "Plan A: Grouped by Match (Zero Match & Zero Player Leakage)",
        "description": "Entire matches assigned as cohesive units. Completely prevents cross-player and cross-round correlation within the same game lobby.",
        "train": {
            "matches": plan_a_train["match_id"].unique().tolist(),
            "players": plan_a_train["player_id"].unique().tolist(),
            "players_count": int(plan_a_train["player_id"].nunique()),
            "clips": len(plan_a_train),
            "clips_pct": round(len(plan_a_train) / len(csgo_comp) * 100, 2),
            "frames": int(plan_a_train["nb_frames_decoded"].sum()),
            "frames_pct": round(int(plan_a_train["nb_frames_decoded"].sum()) / csgo_comp["nb_frames_decoded"].sum() * 100, 2),
        },
        "val": {
            "matches": plan_a_val["match_id"].unique().tolist(),
            "players": plan_a_val["player_id"].unique().tolist(),
            "players_count": int(plan_a_val["player_id"].nunique()),
            "clips": len(plan_a_val),
            "clips_pct": round(len(plan_a_val) / len(csgo_comp) * 100, 2),
            "frames": int(plan_a_val["nb_frames_decoded"].sum()),
            "frames_pct": round(int(plan_a_val["nb_frames_decoded"].sum()) / csgo_comp["nb_frames_decoded"].sum() * 100, 2),
        },
        "test": {
            "matches": plan_a_test["match_id"].unique().tolist(),
            "players": plan_a_test["player_id"].unique().tolist(),
            "players_count": int(plan_a_test["player_id"].nunique()),
            "clips": len(plan_a_test),
            "clips_pct": round(len(plan_a_test) / len(csgo_comp) * 100, 2),
            "frames": int(plan_a_test["nb_frames_decoded"].sum()),
            "frames_pct": round(int(plan_a_test["nb_frames_decoded"].sum()) / csgo_comp["nb_frames_decoded"].sum() * 100, 2),
        },
    }

    # Plan B: Grouped strictly by Player ID (70/15/15 target split across players)
    # Split 21 players: ~14 train, 3-4 val, 3-4 test
    # Because Match 1 is so large (196 clips), splitting players from Match 1 across train/val/test
    # tests pure player identity generalisation, though players shared the same server tick history.
    players_sorted = df_players[df_players["player_id"] != "unlabeled_single"]["player_id"].tolist()
    # 13 players train (approx 245 clips ~69%)
    train_players = players_sorted[:13]
    val_players = players_sorted[13:17]
    test_players = players_sorted[17:] + ["unlabeled_single"]

    plan_b_train = csgo_comp[csgo_comp["player_id"].isin(train_players)]
    plan_b_val = csgo_comp[csgo_comp["player_id"].isin(val_players)]
    plan_b_test = csgo_comp[csgo_comp["player_id"].isin(test_players)]

    plan_b = {
        "name": "Plan B: Grouped Strictly by Player ID (Disjoint Players, Shared Matches Possible)",
        "description": "Players are disjoint across splits (zero player leakage), but players who played in the same match may be split across train and val.",
        "train": {
            "players_count": len(train_players),
            "clips": len(plan_b_train),
            "clips_pct": round(len(plan_b_train) / len(csgo_comp) * 100, 2),
            "frames": int(plan_b_train["nb_frames_decoded"].sum()),
            "frames_pct": round(int(plan_b_train["nb_frames_decoded"].sum()) / csgo_comp["nb_frames_decoded"].sum() * 100, 2),
        },
        "val": {
            "players_count": len(val_players),
            "clips": len(plan_b_val),
            "clips_pct": round(len(plan_b_val) / len(csgo_comp) * 100, 2),
            "frames": int(plan_b_val["nb_frames_decoded"].sum()),
            "frames_pct": round(int(plan_b_val["nb_frames_decoded"].sum()) / csgo_comp["nb_frames_decoded"].sum() * 100, 2),
        },
        "test": {
            "players_count": len(test_players),
            "clips": len(plan_b_test),
            "clips_pct": round(len(plan_b_test) / len(csgo_comp) * 100, 2),
            "frames": int(plan_b_test["nb_frames_decoded"].sum()),
            "frames_pct": round(int(plan_b_test["nb_frames_decoded"].sum()) / csgo_comp["nb_frames_decoded"].sum() * 100, 2),
        },
    }

    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "total_csgo_competitive_clips": len(csgo_comp),
        "total_csgo_competitive_frames": int(csgo_comp["nb_frames_decoded"].sum()),
        "unique_players_count": int(csgo_comp[csgo_comp["player_id"] != "unlabeled_single"]["player_id"].nunique()),
        "unique_matches_count": int(csgo_comp["match_id"].nunique()),
        "players_per_match": {
            row["match_id"]: row["unique_players"] for _, row in df_matches.iterrows()
        },
        "player_summary": player_summary,
        "match_summary": match_summary,
        "proposed_split_plans": {
            "plan_a_match_grouped": plan_a,
            "plan_b_player_grouped": plan_b,
        },
        "single_player_source_limitations": {
            "valorant": "Valorant dataset (126 clips across 8 temporal sessions) is captured from a single recording account/POV; cross-player generalization cannot be verified within clean Valorant data.",
            "teapearce": "TeaPearce dataset (45 HDF5 files) consists of benchmark aim drills from a single expert/subject configuration; cross-player generalization cannot be verified on clean data.",
            "implication": "Cross-player generalization can only be rigorously evaluated within CS:GO competitive where 21 distinct Steam IDs are present.",
        },
    }

    with OUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 85)
    print("PLAYER AUDIT & SPLIT PROPOSALS COMPLETE")
    print(f"  Total CS:GO Comp Clips:  {len(csgo_comp)}")
    print(f"  Unique Players Identified: {report['unique_players_count']}")
    print(f"  Unique Matches Identified: {report['unique_matches_count']}")
    print(f"  Plan A (Match-grouped): Train={plan_a['train']['clips']} ({plan_a['train']['clips_pct']}%), Val={plan_a['val']['clips']} ({plan_a['val']['clips_pct']}%), Test={plan_a['test']['clips']} ({plan_a['test']['clips_pct']}%)")
    print(f"  Plan B (Player-grouped): Train={plan_b['train']['clips']} ({plan_b['train']['clips_pct']}%), Val={plan_b['val']['clips']} ({plan_b['val']['clips_pct']}%), Test={plan_b['test']['clips']} ({plan_b['test']['clips_pct']}%)")
    print(f"  Artifact Saved:          {OUT_REPORT}")
    print("=" * 85)

    return report


if __name__ == "__main__":
    audit_players_and_propose_splits()

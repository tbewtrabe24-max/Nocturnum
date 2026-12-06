"""scripts/validate_cheat_provenance.py
Validates Nocturnum provenance CSVs (data/cheat_clips/cheat_clip_provenance.csv
and data/clean_clips/clean_clip_provenance.csv) and evaluates Week 6 Gate Step 3 readiness.

Checks:
  1. Required columns presence in header (standard 22-column cheat/same-source schema
     or 13-column clean_external schema).
  2. Allowed values:
     - game in ['csgo', 'valorant']
     - label in ['cheat', 'clean_same_source', 'clean_external']
     - resolution matches WxH pattern
     - fps > 0, duration_s > 0 (and segment bounds / bitrate_kbps > 0 when present)
  3. Physical file existence on disk (<clips_root>/<game>/<local_filename>).
  4. Duplicates (unique clip_id, unique local_filename per game).
  5. Human-filled column status (empty vs annotated) for user audit.
  6. Week 6 Gate Step 3 readiness check:
     - Gate (a): Per game, at least N independent clean groups
       (default N = 5 for Valorant, N = 4 for CS:GO, configurable), where each counted
       clean group has a valid creator_channel or an explicit 'unknown_*' identifier.
       Same-creator pairs are counted and reported separately as informational only
       (NOT required for Gate a).
     - Gate (b): Every cheat and clean row has a valid creator identifier
       (empty strings, bare 'unknown', and platform names such as 'cs2tracker' or
       'youtube' are NOT valid).
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_CSV = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
DEFAULT_ROOT = _REPO_ROOT / "data" / "cheat_clips"
DEFAULT_CLEAN_CSV = _REPO_ROOT / "data" / "clean_clips" / "clean_clip_provenance.csv"
DEFAULT_CLEAN_ROOT = _REPO_ROOT / "data" / "clean_clips"

DEFAULT_MIN_CLEAN_GROUPS: dict[str, int] = {
    "valorant": 5,
    "csgo": 4,
}

REQUIRED_COLUMNS = [
    "clip_id",
    "game",
    "label",
    "source_platform",
    "source_url",
    "creator_channel",
    "upload_date",
    "claimed_cheat_type",
    "cheat_strength",
    "label_evidence",
    "menu_or_overlay_visible",
    "esp_visible",
    "resolution",
    "fps",
    "duration_s",
    "segment_start_s",
    "segment_end_s",
    "map_or_mode",
    "local_filename",
    "permission_or_terms_note",
    "date_collected",
    "notes",
]

CLEAN_EXTERNAL_REQUIRED_COLUMNS = [
    "clip_id",
    "game",
    "label",
    "source_video",
    "source_url",
    "creator_channel",
    "resolution",
    "fps",
    "bitrate_kbps",
    "duration_s",
    "local_filename",
    "review_status",
    "notes",
]

ALLOWED_GAMES = {"csgo", "valorant"}
ALLOWED_LABELS = {"cheat", "clean_same_source", "clean_external"}
CLEAN_LABELS = {"clean_same_source", "clean_external"}

HUMAN_COLUMNS = [
    "source_platform",
    "source_url",
    "creator_channel",
    "upload_date",
    "claimed_cheat_type",
    "cheat_strength",
    "label_evidence",
    "menu_or_overlay_visible",
    "esp_visible",
    "map_or_mode",
    "permission_or_terms_note",
    "notes",
]

AMBIGUOUS_CREATOR_PLACEHOLDERS = {"unknown", "n/a", "na", "none", "null", "tbd", "?"}
KNOWN_PLATFORM_NAMES = {
    "cs2tracker",
    "cs2tracker.gg",
    "youtube",
    "youtu.be",
    "reddit",
    "twitch",
    "tiktok",
    "twitter",
    "x",
    "bilibili",
    "medal",
    "streamable",
    "faceit",
    "steam",
    "snapyt",
}
EXPLICIT_UNKNOWN_RE = re.compile(r"^unknown_[a-z0-9_]+$", re.IGNORECASE)


class ProvenanceValidationError(Exception):
    """Raised when provenance CSV fails validation constraints."""


def is_valid_gate_creator_value(
    creator_val: str,
    source_platform: str = "",
) -> tuple[bool, str]:
    """Checks whether creator_channel satisfies Gate Condition (b):
    must be a non-empty creator handle (not bare 'unknown' and not a platform name
    such as 'cs2tracker' or 'youtube') OR an explicit 'unknown_*' identifier."""
    val = (creator_val or "").strip()
    plat = (source_platform or "").strip()
    if not val:
        return False, "empty creator_channel"
    low = val.lower()
    if low in AMBIGUOUS_CREATOR_PLACEHOLDERS:
        return False, f"ambiguous placeholder '{val}'; use explicit 'unknown_*'"
    if low.startswith("unknown_"):
        if EXPLICIT_UNKNOWN_RE.match(val):
            return True, "explicit_unknown"
        return False, f"malformed explicit unknown token '{val}'; expected 'unknown_<id>'"
    if low in KNOWN_PLATFORM_NAMES or (plat and low == plat.lower()):
        return (
            False,
            f"platform name '{val}' is not a valid creator; "
            f"use actual creator or explicit 'unknown_{re.sub(r'[^a-z0-9]+', '_', low).strip('_')}'",
        )
    return True, "creator"


def evaluate_gate_from_rows(
    rows: list[dict],
    min_clean_groups: dict[str, int] | None = None,
) -> dict:
    """Evaluates Week 6 Gate Step 3 sub-conditions (a) and (b) across provenance rows.

    Gate (a): Per game, at least N independent clean groups (default N=5 Valorant,
              N=4 CS:GO), each having a valid creator_channel or explicit 'unknown_*'.
              Same-creator pairs are counted and reported separately (not required).
    Gate (b): Every cheat and clean row has a valid creator identifier.
    """
    thresholds = dict(DEFAULT_MIN_CLEAN_GROUPS)
    if min_clean_groups:
        for k, v in min_clean_groups.items():
            thresholds[k.lower()] = int(v)

    invalid_creator_rows: list[dict] = []
    invalid_cheat_rows: list[dict] = []
    invalid_clean_rows: list[dict] = []

    valid_cheat_count = 0
    total_cheat_count = 0
    valid_clean_count = 0
    total_clean_count = 0

    valid_clean_groups_by_game: dict[str, set[str]] = {g: set() for g in ALLOWED_GAMES}
    raw_clean_source_videos_by_game: dict[str, set[str]] = {g: set() for g in ALLOWED_GAMES}
    known_cheat_creators_by_game: dict[str, set[str]] = {g: set() for g in ALLOWED_GAMES}
    known_clean_creators_by_game: dict[str, set[str]] = {g: set() for g in ALLOWED_GAMES}

    for r in rows:
        cid = (r.get("clip_id") or "").strip()
        game = (r.get("game") or "").strip().lower()
        label = (r.get("label") or "").strip().lower()
        creator = (r.get("creator_channel") or "").strip()
        plat = (r.get("source_platform") or "").strip()
        src_vid = (r.get("source_video") or "").strip()

        ok_creator, kind_or_reason = is_valid_gate_creator_value(creator, plat)
        entry = {
            "clip_id": cid,
            "game": game,
            "label": label,
            "creator_channel": creator,
            "reason": kind_or_reason,
        }

        if label == "cheat":
            total_cheat_count += 1
            if ok_creator:
                valid_cheat_count += 1
                if game in ALLOWED_GAMES and kind_or_reason == "creator":
                    known_cheat_creators_by_game[game].add(creator)
            else:
                invalid_cheat_rows.append(entry)
                invalid_creator_rows.append(entry)
        elif label in CLEAN_LABELS:
            total_clean_count += 1
            if game in ALLOWED_GAMES and src_vid:
                raw_clean_source_videos_by_game[game].add(src_vid)
            if ok_creator:
                valid_clean_count += 1
                if game in ALLOWED_GAMES:
                    # Independent group key: creator_channel (or source_video if multiple clips share one unknown_* video)
                    valid_clean_groups_by_game[game].add(creator)
                    if kind_or_reason == "creator":
                        known_clean_creators_by_game[game].add(creator)
            else:
                invalid_clean_rows.append(entry)
                invalid_creator_rows.append(entry)
        else:
            if not ok_creator:
                invalid_creator_rows.append(entry)

    # Gate (a): per-game clean group counts against thresholds
    cond_a_per_game: dict[str, dict] = {}
    cond_a_failures: list[str] = []
    for g in sorted(ALLOWED_GAMES):
        req_n = thresholds[g]
        valid_grps = sorted(valid_clean_groups_by_game[g])
        paired_creators = sorted(
            known_cheat_creators_by_game[g] & known_clean_creators_by_game[g]
        )
        met_g = len(valid_grps) >= req_n
        cond_a_per_game[g] = {
            "required_n": req_n,
            "valid_clean_groups_count": len(valid_grps),
            "valid_clean_groups": valid_grps,
            "raw_source_videos_count": len(raw_clean_source_videos_by_game[g]),
            "same_creator_pairs_count": len(paired_creators),
            "same_creator_pairs": paired_creators,
            "status": "MET" if met_g else "NOT MET",
        }
        if not met_g:
            cond_a_failures.append(
                f"{g}: {len(valid_grps)}/{req_n} valid independent clean groups "
                f"(same-creator pairs={len(paired_creators)}, informational only)"
            )

    cond_a_met = len(cond_a_failures) == 0
    cond_b_met = len(rows) > 0 and len(invalid_creator_rows) == 0
    cond_b_failures = [
        f"{item['clip_id']} ({item['label']}, creator='{item['creator_channel']}'): {item['reason']}"
        for item in invalid_creator_rows
    ]
    gate_met = cond_a_met and cond_b_met

    return {
        "gate_condition_a": "MET" if cond_a_met else "NOT MET",
        "gate_condition_b": "MET" if cond_b_met else "NOT MET",
        "gate_status": "MET" if gate_met else "NOT MET",
        "min_clean_groups_thresholds": thresholds,
        "condition_a_by_game": cond_a_per_game,
        "condition_a_reasons": cond_a_failures,
        "condition_b_summary": {
            "total_rows": len(rows),
            "valid_total": valid_cheat_count + valid_clean_count,
            "cheat_valid": valid_cheat_count,
            "cheat_total": total_cheat_count,
            "cheat_invalid_ids": [x["clip_id"] for x in invalid_cheat_rows],
            "clean_valid": valid_clean_count,
            "clean_total": total_clean_count,
            "clean_invalid_ids": [x["clip_id"] for x in invalid_clean_rows],
            "invalid_rows": invalid_creator_rows,
        },
        "condition_b_reasons": cond_b_failures,
    }


def _load_and_validate_single_csv(
    csv_path: pathlib.Path,
    clips_root: pathlib.Path,
    check_files_exist: bool,
) -> tuple[list[dict], dict]:
    if not csv_path.is_file():
        raise ProvenanceValidationError(f"Provenance CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        fieldnames = reader.fieldnames or []

        is_clean_external_schema = (
            "source_video" in fieldnames or "bitrate_kbps" in fieldnames
        ) and "segment_start_s" not in fieldnames

        req_cols = (
            CLEAN_EXTERNAL_REQUIRED_COLUMNS
            if is_clean_external_schema
            else REQUIRED_COLUMNS
        )
        missing_cols = [c for c in req_cols if c not in fieldnames]
        if missing_cols:
            raise ProvenanceValidationError(
                f"Missing required columns in CSV header: {missing_cols}"
            )

        rows = list(reader)

    if len(rows) == 0:
        raise ProvenanceValidationError("Provenance CSV is empty (0 rows).")

    errors: list[str] = []
    warnings: list[str] = []

    seen_clip_ids = set()
    seen_files_by_game: dict[str, set[str]] = {g: set() for g in ALLOWED_GAMES}
    seen_labels: dict[str, int] = {lbl: 0 for lbl in ALLOWED_LABELS}
    tracked_human_cols = [c for c in HUMAN_COLUMNS if c in fieldnames]
    human_fill_stats = {col: 0 for col in tracked_human_cols}

    for line_num, r in enumerate(rows, start=2):
        cid = (r.get("clip_id") or "").strip()
        game = (r.get("game") or "").strip().lower()
        label = (r.get("label") or "").strip().lower()
        res = (r.get("resolution") or "").strip()
        fps_str = (r.get("fps") or "").strip()
        dur_str = (r.get("duration_s") or "").strip()
        fname = (r.get("local_filename") or "").strip()

        if not cid:
            errors.append(f"Row {line_num}: empty clip_id")
        elif cid in seen_clip_ids:
            errors.append(f"Row {line_num}: duplicate clip_id '{cid}'")
        else:
            seen_clip_ids.add(cid)

        if game not in ALLOWED_GAMES:
            errors.append(
                f"Row {line_num} ({cid}): invalid game '{game}'. Must be one of {sorted(ALLOWED_GAMES)}"
            )

        if label not in ALLOWED_LABELS:
            errors.append(
                f"Row {line_num} ({cid}): invalid label '{label}'. Must be one of {sorted(ALLOWED_LABELS)}"
            )
        else:
            seen_labels[label] += 1
            if is_clean_external_schema and label != "clean_external":
                errors.append(
                    f"Row {line_num} ({cid}): clean_clip_provenance schema expects label 'clean_external', got '{label}'"
                )

        if not re.match(r"^\d+x\d+$", res):
            errors.append(
                f"Row {line_num} ({cid}): invalid resolution '{res}'. Expected format 'WxH' (e.g. 1920x1080)"
            )

        try:
            fps_val = float(fps_str)
            if fps_val <= 0:
                errors.append(f"Row {line_num} ({cid}): fps must be > 0, got {fps_val}")
        except ValueError:
            errors.append(f"Row {line_num} ({cid}): non-numeric fps '{fps_str}'")

        dur_val = None
        try:
            dur_val = float(dur_str)
            if dur_val <= 0:
                errors.append(
                    f"Row {line_num} ({cid}): duration_s must be > 0, got {dur_val}"
                )
        except ValueError:
            errors.append(
                f"Row {line_num} ({cid}): non-numeric duration_s '{dur_str}'"
            )

        if is_clean_external_schema:
            br_str = (r.get("bitrate_kbps") or "").strip()
            try:
                br_val = float(br_str)
                if br_val <= 0:
                    errors.append(
                        f"Row {line_num} ({cid}): bitrate_kbps must be > 0, got {br_val}"
                    )
            except ValueError:
                errors.append(
                    f"Row {line_num} ({cid}): non-numeric bitrate_kbps '{br_str}'"
                )
            src_vid = (r.get("source_video") or "").strip()
            if not src_vid:
                errors.append(f"Row {line_num} ({cid}): empty source_video")
        else:
            start_str = (r.get("segment_start_s") or "").strip()
            end_str = (r.get("segment_end_s") or "").strip()
            try:
                s_start = float(start_str)
                s_end = float(end_str)
                if s_start < 0:
                    errors.append(
                        f"Row {line_num} ({cid}): segment_start_s must be >= 0, got {s_start}"
                    )
                if s_end <= s_start:
                    errors.append(
                        f"Row {line_num} ({cid}): segment_end_s ({s_end}) must be > segment_start_s ({s_start})"
                    )
                if dur_val is not None and s_end > (dur_val + 0.5):
                    errors.append(
                        f"Row {line_num} ({cid}): segment_end_s ({s_end}) exceeds duration_s ({dur_val})"
                    )
            except ValueError:
                errors.append(
                    f"Row {line_num} ({cid}): non-numeric segment range ('{start_str}', '{end_str}')"
                )

        if not fname:
            errors.append(f"Row {line_num} ({cid}): empty local_filename")
        else:
            if game in seen_files_by_game:
                if fname in seen_files_by_game[game]:
                    errors.append(
                        f"Row {line_num} ({cid}): duplicate local_filename '{fname}' in game '{game}'"
                    )
                seen_files_by_game[game].add(fname)

            if check_files_exist and game in ALLOWED_GAMES:
                candidates = [clips_root / game / fname]
                if label == "clean_same_source":
                    candidates.insert(0, clips_root / game / "clean" / fname)
                if not any(p.is_file() for p in candidates):
                    errors.append(
                        f"Row {line_num} ({cid}): video file not found at {candidates[0]}"
                    )

        for hc in tracked_human_cols:
            val = (r.get(hc) or "").strip()
            if val:
                human_fill_stats[hc] += 1

    total_rows = len(rows)
    empty_human_cols = [c for c, count in human_fill_stats.items() if count == 0]
    partially_filled_cols = [
        c for c, count in human_fill_stats.items() if 0 < count < total_rows
    ]

    if empty_human_cols:
        warnings.append(
            f"Columns awaiting user annotation (100% empty): {empty_human_cols}"
        )
    if partially_filled_cols:
        warnings.append(f"Columns partially filled: {partially_filled_cols}")

    meta = {
        "schema_type": "clean_external" if is_clean_external_schema else "standard",
        "csv_path": str(csv_path),
        "total_rows": total_rows,
        "rows_count": total_rows,
        "games_breakdown": {g: len(files) for g, files in seen_files_by_game.items()},
        "by_game": {g: len(files) for g, files in seen_files_by_game.items()},
        "labels_breakdown": {
            lbl: count for lbl, count in seen_labels.items() if count > 0
        },
        "by_label": {lbl: count for lbl, count in seen_labels.items() if count > 0},
        "errors": errors,
        "warnings": warnings,
        "human_fill_stats": {
            c: f"{count}/{total_rows}" for c, count in human_fill_stats.items()
        },
        "empty_human_columns": empty_human_cols,
    }
    return rows, meta


def validate_provenance_csv(
    csv_path: pathlib.Path | str,
    clips_root: pathlib.Path | str | None = None,
    check_files_exist: bool = True,
    require_gate_met: bool = False,
    min_clean_groups: dict[str, int] | None = None,
    companion_clean_csv: pathlib.Path | str | None = None,
    companion_clean_root: pathlib.Path | str | None = None,
) -> dict:
    csv_path = pathlib.Path(csv_path)
    clips_root = pathlib.Path(clips_root) if clips_root is not None else csv_path.parent

    rows, meta = _load_and_validate_single_csv(csv_path, clips_root, check_files_exist)
    errors = list(meta["errors"])
    warnings = list(meta["warnings"])

    combined_rows = list(rows)
    if companion_clean_csv is not None:
        comp_path = pathlib.Path(companion_clean_csv)
        comp_root = (
            pathlib.Path(companion_clean_root)
            if companion_clean_root is not None
            else comp_path.parent
        )
        comp_rows, comp_meta = _load_and_validate_single_csv(
            comp_path, comp_root, check_files_exist
        )
        errors.extend(comp_meta["errors"])
        combined_rows.extend(comp_rows)

    gate_eval = evaluate_gate_from_rows(combined_rows, min_clean_groups=min_clean_groups)
    if gate_eval["gate_status"] != "MET":
        warnings.append(
            f"Gate status is NOT MET (Condition a: {gate_eval['gate_condition_a']}, "
            f"Condition b: {gate_eval['gate_condition_b']})."
        )

    if require_gate_met and gate_eval["gate_status"] != "MET":
        all_gate_reasons = (
            gate_eval["condition_a_reasons"] + gate_eval["condition_b_reasons"]
        )
        errors.extend([f"Gate requirement unmet: {msg}" for msg in all_gate_reasons])

    if errors:
        raise ProvenanceValidationError(
            f"Provenance validation failed with {len(errors)} error(s):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    return {
        "status": "PASS",
        **meta,
        "errors": errors,
        "warnings": warnings,
        **gate_eval,
    }


def format_gate_subconditions_report(res: dict) -> str:
    """Formats explicit status of Gate Sub-Condition (a) and Gate Sub-Condition (b)."""
    lines = []
    lines.append(f"Gate Status Overall: {res['gate_status']}")
    lines.append(f"  Sub-Condition (a) [Independent Clean Groups vs N]: {res['gate_condition_a']}")
    for g in ("csgo", "valorant"):
        info = res["condition_a_by_game"][g]
        lines.append(
            f"    - {g:8}: {info['valid_clean_groups_count']}/{info['required_n']} valid clean groups "
            f"({info['status']}) | raw_source_videos={info['raw_source_videos_count']} | "
            f"same-creator pairs={info['same_creator_pairs_count']} (informational, not required)"
        )
    b = res["condition_b_summary"]
    lines.append(f"  Sub-Condition (b) [Valid Creator on Every Row]: {res['gate_condition_b']}")
    lines.append(
        f"    - cheat rows valid : {b['cheat_valid']}/{b['cheat_total']} "
        f"(invalid: {b['cheat_invalid_ids']})"
    )
    if b["clean_total"] > 0:
        lines.append(
            f"    - clean rows valid : {b['clean_valid']}/{b['clean_total']} "
            f"(invalid count: {len(b['clean_invalid_ids'])})"
        )
    for inv in b["invalid_rows"]:
        lines.append(
            f"      * INVALID {inv['clip_id']} [{inv['label']}]: "
            f"creator_channel='{inv['creator_channel']}' -> {inv['reason']}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Validate Nocturnum clip provenance CSV and Week 6 Gate Step 3 readiness."
    )
    parser.add_argument(
        "--csv", type=pathlib.Path, default=DEFAULT_CSV, help="Path to provenance CSV"
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=None,
        help="Root path containing <game>/ video subfolders (defaults to CSV parent)",
    )
    parser.add_argument(
        "--clean-csv",
        type=pathlib.Path,
        default=None,
        help="Optional companion clean_clip_provenance.csv for joint gate evaluation",
    )
    parser.add_argument(
        "--min-clean-valorant",
        type=int,
        default=DEFAULT_MIN_CLEAN_GROUPS["valorant"],
        help="Minimum independent clean groups required for Valorant (default: 5)",
    )
    parser.add_argument(
        "--min-clean-csgo",
        type=int,
        default=DEFAULT_MIN_CLEAN_GROUPS["csgo"],
        help="Minimum independent clean groups required for CS:GO (default: 4)",
    )
    parser.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Skip checking if video files exist on disk",
    )
    parser.add_argument(
        "--require-gate-met",
        action="store_true",
        help="Fail with exit code 1 unless Gate Conditions (a) and (b) are both MET",
    )
    args = parser.parse_args()

    # If running default cheat CSV and DEFAULT_CLEAN_CSV exists, include companion clean CSV unless overridden
    comp_clean = args.clean_csv
    if comp_clean is None and args.csv.resolve() == DEFAULT_CSV.resolve() and DEFAULT_CLEAN_CSV.is_file():
        comp_clean = DEFAULT_CLEAN_CSV

    try:
        res = validate_provenance_csv(
            args.csv,
            args.root,
            check_files_exist=not args.skip_file_check,
            require_gate_met=args.require_gate_met,
            min_clean_groups={
                "valorant": args.min_clean_valorant,
                "csgo": args.min_clean_csgo,
            },
            companion_clean_csv=comp_clean,
        )
        print("=" * 72)
        print("PROVENANCE CSV VALIDATION: PASS")
        print("=" * 72)
        print(f"File: {res['csv_path']}")
        if comp_clean is not None:
            print(f"Companion Clean CSV: {comp_clean}")
        print(f"Schema: {res['schema_type']}")
        print(f"Total Rows (primary CSV): {res['total_rows']}")
        print(f"By Game: {res['games_breakdown']}")
        print(f"By Label: {res['labels_breakdown']}")
        print("\n" + format_gate_subconditions_report(res))
        print("\nHuman-Fill Status (primary CSV):")
        for col, stat in res["human_fill_stats"].items():
            print(f"  - {col:25}: {stat}")
        if res["warnings"]:
            print("\nWarnings / Notes:")
            for w in res["warnings"]:
                print(f"  [NOTE] {w}")
        sys.exit(0)
    except ProvenanceValidationError as e:
        print("=" * 72, file=sys.stderr)
        print("PROVENANCE CSV VALIDATION: FAIL", file=sys.stderr)
        print("=" * 72, file=sys.stderr)
        print(str(e), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

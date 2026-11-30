"""scripts/validate_cheat_provenance.py
Validates data/cheat_clips/cheat_clip_provenance.csv.

Checks:
  1. Required columns presence in header.
  2. Allowed values:
     - game in ['csgo', 'valorant']
     - label in ['cheat', 'clean_same_source']
     - resolution matches WxH pattern
     - fps > 0, duration_s > 0, 0 <= segment_start_s < segment_end_s <= duration_s
  3. Physical file existence on disk (data/cheat_clips/<game>/<local_filename>).
  4. Duplicates (unique clip_id, unique local_filename per game).
  5. Reports human-filled column status (empty vs annotated) for user audit.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_CSV = _REPO_ROOT / "data" / "cheat_clips" / "cheat_clip_provenance.csv"
DEFAULT_ROOT = _REPO_ROOT / "data" / "cheat_clips"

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

ALLOWED_GAMES = {"csgo", "valorant"}
ALLOWED_LABELS = {"cheat", "clean_same_source"}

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


class ProvenanceValidationError(Exception):
    """Raised when provenance CSV fails validation constraints."""
    pass


def validate_provenance_csv(
    csv_path: pathlib.Path | str,
    clips_root: pathlib.Path | str | None = None,
    check_files_exist: bool = True,
) -> dict:
    csv_path = pathlib.Path(csv_path)
    if clips_root is None:
        clips_root = csv_path.parent
    else:
        clips_root = pathlib.Path(clips_root)

    if not csv_path.is_file():
        raise ProvenanceValidationError(f"Provenance CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        fieldnames = reader.fieldnames or []

        # Check required columns
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        if missing_cols:
            raise ProvenanceValidationError(f"Missing required columns in CSV header: {missing_cols}")

        rows = list(reader)

    if len(rows) == 0:
        raise ProvenanceValidationError("Provenance CSV is empty (0 rows).")

    errors: list[str] = []
    warnings: list[str] = []

    seen_clip_ids = set()
    seen_files_by_game: dict[str, set[str]] = {g: set() for g in ALLOWED_GAMES}
    seen_labels: dict[str, int] = {lbl: 0 for lbl in ALLOWED_LABELS}
    human_fill_stats = {col: 0 for col in HUMAN_COLUMNS}

    for line_num, r in enumerate(rows, start=2):
        cid = (r.get("clip_id") or "").strip()
        game = (r.get("game") or "").strip().lower()
        label = (r.get("label") or "").strip().lower()
        res = (r.get("resolution") or "").strip()
        fps_str = (r.get("fps") or "").strip()
        dur_str = (r.get("duration_s") or "").strip()
        start_str = (r.get("segment_start_s") or "").strip()
        end_str = (r.get("segment_end_s") or "").strip()
        fname = (r.get("local_filename") or "").strip()

        # 1. clip_id check
        if not cid:
            errors.append(f"Row {line_num}: empty clip_id")
        elif cid in seen_clip_ids:
            errors.append(f"Row {line_num}: duplicate clip_id '{cid}'")
        else:
            seen_clip_ids.add(cid)

        # 2. game check
        if game not in ALLOWED_GAMES:
            errors.append(f"Row {line_num} ({cid}): invalid game '{game}'. Must be one of {sorted(ALLOWED_GAMES)}")

        # 3. label check (allows 'cheat' and 'clean_same_source')
        if label not in ALLOWED_LABELS:
            errors.append(f"Row {line_num} ({cid}): invalid label '{label}'. Must be one of {sorted(ALLOWED_LABELS)}")
        else:
            seen_labels[label] += 1

        # 4. resolution check
        if not re.match(r"^\d+x\d+$", res):
            errors.append(f"Row {line_num} ({cid}): invalid resolution '{res}'. Expected format 'WxH' (e.g. 1920x1080)")

        # 5. fps check
        try:
            fps_val = float(fps_str)
            if fps_val <= 0:
                errors.append(f"Row {line_num} ({cid}): fps must be > 0, got {fps_val}")
        except ValueError:
            errors.append(f"Row {line_num} ({cid}): non-numeric fps '{fps_str}'")

        # 6. duration check
        dur_val = None
        try:
            dur_val = float(dur_str)
            if dur_val <= 0:
                errors.append(f"Row {line_num} ({cid}): duration_s must be > 0, got {dur_val}")
        except ValueError:
            errors.append(f"Row {line_num} ({cid}): non-numeric duration_s '{dur_str}'")

        # 7. segment start/end check
        try:
            s_start = float(start_str)
            s_end = float(end_str)
            if s_start < 0:
                errors.append(f"Row {line_num} ({cid}): segment_start_s must be >= 0, got {s_start}")
            if s_end <= s_start:
                errors.append(f"Row {line_num} ({cid}): segment_end_s ({s_end}) must be > segment_start_s ({s_start})")
            if dur_val is not None and s_end > (dur_val + 0.5):
                errors.append(f"Row {line_num} ({cid}): segment_end_s ({s_end}) exceeds duration_s ({dur_val})")
        except ValueError:
            errors.append(f"Row {line_num} ({cid}): non-numeric segment range ('{start_str}', '{end_str}')")

        # 8. local_filename & file existence
        if not fname:
            errors.append(f"Row {line_num} ({cid}): empty local_filename")
        else:
            if game in seen_files_by_game:
                if fname in seen_files_by_game[game]:
                    errors.append(f"Row {line_num} ({cid}): duplicate local_filename '{fname}' in game '{game}'")
                seen_files_by_game[game].add(fname)

            if check_files_exist and game in ALLOWED_GAMES:
                target_video = clips_root / game / fname
                if not target_video.is_file():
                    errors.append(f"Row {line_num} ({cid}): video file not found at {target_video}")

        # 9. Track human-filled columns
        for hc in HUMAN_COLUMNS:
            val = (r.get(hc) or "").strip()
            if val:
                human_fill_stats[hc] += 1

    total_rows = len(rows)
    empty_human_cols = [c for c, count in human_fill_stats.items() if count == 0]
    partially_filled_cols = [c for c, count in human_fill_stats.items() if 0 < count < total_rows]

    if empty_human_cols:
        warnings.append(f"Columns awaiting user annotation (100% empty): {empty_human_cols}")
    if partially_filled_cols:
        warnings.append(f"Columns partially filled: {partially_filled_cols}")

    if errors:
        raise ProvenanceValidationError(
            f"Provenance validation failed with {len(errors)} error(s):\n" + "\n".join(f"  - {e}" for e in errors)
        )

    return {
        "status": "PASS",
        "csv_path": str(csv_path),
        "total_rows": total_rows,
        "rows_count": total_rows,
        "games_breakdown": {g: len(files) for g, files in seen_files_by_game.items()},
        "by_game": {g: len(files) for g, files in seen_files_by_game.items()},
        "labels_breakdown": {lbl: count for lbl, count in seen_labels.items() if count > 0},
        "by_label": {lbl: count for lbl, count in seen_labels.items() if count > 0},
        "errors": errors,
        "warnings": warnings,
        "human_fill_stats": {c: f"{count}/{total_rows}" for c, count in human_fill_stats.items()},
        "empty_human_columns": empty_human_cols,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate Nocturnum cheat clip provenance CSV.")
    parser.add_argument("--csv", type=pathlib.Path, default=DEFAULT_CSV, help="Path to provenance CSV")
    parser.add_argument("--root", type=pathlib.Path, default=DEFAULT_ROOT, help="Root path containing video subfolders")
    parser.add_argument("--skip-file-check", action="store_true", help="Skip checking if video files exist on disk")
    args = parser.parse_args()

    try:
        res = validate_provenance_csv(args.csv, args.root, check_files_exist=not args.skip_file_check)
        print("=" * 70)
        print("PROVENANCE CSV VALIDATION: PASS")
        print("=" * 70)
        print(f"File: {res['csv_path']}")
        print(f"Total Rows: {res['total_rows']}")
        print(f"By Game: {res['games_breakdown']}")
        print("\nHuman-Fill Status (Columns pending user annotation):")
        for col, stat in res['human_fill_stats'].items():
            print(f"  - {col:25}: {stat}")
        if res['warnings']:
            print("\nWarnings / Notes:")
            for w in res['warnings']:
                print(f"  [NOTE] {w}")
        sys.exit(0)
    except ProvenanceValidationError as e:
        print("=" * 70, file=sys.stderr)
        print("PROVENANCE CSV VALIDATION: FAIL", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        print(str(e), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

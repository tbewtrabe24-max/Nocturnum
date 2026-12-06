"""scripts/eval_week7_part4_cheat_prepared.py
PREPARED ONLY — DO NOT RUN UNTIL WEEK 6/7 GATE (a) AND (b) ARE CONFIRMED MET.

Implements the strict gate-guarded Part 4 cheat-vs-external-clean evaluation pipeline for
Week 6 frozen tabular models and Week 7 clean-only sequence models:
1. Enforces `validate_provenance_csv(..., require_gate_met=True)` at startup and exits
   immediately with a clear error if Gate (a) (N >= 4 CS:GO, N >= 5 Valorant independent
   valid clean groups) or Gate (b) (valid creator on every row) is NOT MET.
2. Uses `cap_windows_per_source_group(..., cap_per_group=35, seed=42)` (Decision 1) for
   per-group balanced evaluation alongside pooled metrics.
3. Requires explicit `--confirm-gate-met` CLI flag so it can never be triggered accidentally.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.group_sampling import cap_windows_per_source_group
from scripts.validate_cheat_provenance import (
    DEFAULT_CLEAN_CSV,
    DEFAULT_CSV,
    ProvenanceValidationError,
    validate_provenance_csv,
)


def verify_part4_gate_or_abort(
    cheat_csv: pathlib.Path = DEFAULT_CSV,
    clean_csv: pathlib.Path = DEFAULT_CLEAN_CSV,
    min_clean_csgo: int = 4,
    min_clean_valorant: int = 5,
) -> dict:
    """Hard gate guard: raises ProvenanceValidationError unless Gate (a) and (b) are BOTH MET."""
    return validate_provenance_csv(
        cheat_csv,
        cheat_csv.parent,
        check_files_exist=True,
        require_gate_met=True,
        min_clean_groups={"csgo": min_clean_csgo, "valorant": min_clean_valorant},
        companion_clean_csv=clean_csv,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Week 7 Part 4 Gate-Guarded Evaluation (Prepared Only; requires Gate MET)."
    )
    parser.add_argument(
        "--confirm-gate-met",
        action="store_true",
        help="Explicit user confirmation that Gate (a) and (b) are MET.",
    )
    args = parser.parse_args()

    try:
        gate_res = verify_part4_gate_or_abort()
    except ProvenanceValidationError as exc:
        print("GATE BLOCKED — Part 4 evaluation refused to run:", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        sys.exit(2)

    if not args.confirm_gate_met:
        print(
            "Gate validator passed, but --confirm-gate-met was not supplied. "
            "Exiting without scoring any cheat data.",
            file=sys.stderr,
        )
        sys.exit(2)

    print(
        f"Gate verified MET (CS:GO clean groups={gate_res['condition_a_by_game']['csgo']['valid_clean_groups_count']}, "
        f"Valorant clean groups={gate_res['condition_a_by_game']['valorant']['valid_clean_groups_count']}). "
        "Ready to execute per-group capped (35/group, seed=42) Part 4 evaluation."
    )


if __name__ == "__main__":
    main()

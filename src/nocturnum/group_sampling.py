"""src/nocturnum/group_sampling.py
Pure helper for Week 6 Part 4 grouped evaluation prep:
- Deterministic seeded per-source-group cap of `cap_per_group` windows (default 35, seed 42).
- Never loads models, never scores windows, and never mutates input DataFrames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cap_windows_per_source_group(
    windows_df: pd.DataFrame,
    group_col: str = "source_group",
    cap_per_group: int = 35,
    seed: int = 42,
    sort_cols: tuple[str, ...] = ("clip_id", "window_start_s"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a deterministically capped subset of `windows_df` (at most `cap_per_group`
    windows per `group_col`) and a per-group counts summary table.

    Parameters
    ----------
    windows_df : pd.DataFrame
        Input window table containing `group_col` (and optionally `sort_cols`).
    group_col : str, default "source_group"
        Column defining independent source groups.
    cap_per_group : int, default 35
        Maximum windows retained per `group_col`. Must be >= 1.
    seed : int, default 42
        Base integer seed. Each distinct group receives its own deterministic stream
        derived from `(seed, group_index)` after sorting rows stably, ensuring
        reproducibility regardless of input row order.
    sort_cols : tuple[str, ...], default ("clip_id", "window_start_s")
        Columns used to sort each group's windows chronologically before stratified
        even-bin sampling (matching Week 5's even-bin duration sampling).

    Returns
    -------
    capped_df : pd.DataFrame
        New DataFrame with at most `cap_per_group` rows per `group_col`.
    counts_df : pd.DataFrame
        Summary DataFrame with columns:
        `[group_col, "raw_windows", "capped_windows", "was_capped", "raw_share_pct", "capped_share_pct"]`.
    """
    if cap_per_group < 1:
        raise ValueError(f"cap_per_group must be >= 1, got {cap_per_group}")
    if group_col not in windows_df.columns:
        raise KeyError(f"Missing required group column '{group_col}' in windows_df")

    summary_cols = [
        group_col,
        "raw_windows",
        "capped_windows",
        "was_capped",
        "raw_share_pct",
        "capped_share_pct",
    ]
    if windows_df.empty:
        return windows_df.copy(), pd.DataFrame(columns=summary_cols)

    df_work = windows_df.copy()
    valid_sort_cols = [c for c in sort_cols if c in df_work.columns]
    order_cols = [group_col, *valid_sort_cols]
    df_work = df_work.sort_values(order_cols, kind="mergesort").reset_index(drop=True)

    kept_parts: list[pd.DataFrame] = []
    count_rows: list[dict] = []

    unique_groups = sorted(df_work[group_col].dropna().unique().tolist(), key=str)
    for grp_idx, grp_val in enumerate(unique_groups):
        grp_df = df_work[df_work[group_col] == grp_val].reset_index(drop=True)
        n_raw = len(grp_df)
        if n_raw > cap_per_group:
            # Deterministic per-group RNG seeded by (seed, deterministic UTF-8 hash of group name)
            grp_bytes = str(grp_val).encode("utf-8")
            grp_hash = int.from_bytes(grp_bytes, byteorder="little") % (2**31 - 1)
            rng = np.random.default_rng([int(seed), int(grp_hash), int(grp_idx)])
            bins = np.array_split(np.arange(n_raw), cap_per_group)
            chosen_idx = [int(rng.choice(b)) for b in bins]
            sub_df = grp_df.iloc[chosen_idx].copy()
            was_capped = True
        else:
            sub_df = grp_df.copy()
            was_capped = False

        kept_parts.append(sub_df)
        count_rows.append(
            {
                group_col: grp_val,
                "raw_windows": int(n_raw),
                "capped_windows": int(len(sub_df)),
                "was_capped": bool(was_capped),
            }
        )

    capped_df = (
        pd.concat(kept_parts, ignore_index=True)
        if kept_parts
        else df_work.iloc[0:0].copy()
    )
    counts_df = pd.DataFrame(count_rows)
    total_raw = max(int(counts_df["raw_windows"].sum()), 1)
    total_capped = max(int(counts_df["capped_windows"].sum()), 1)
    counts_df["raw_share_pct"] = (
        counts_df["raw_windows"] * 100.0 / total_raw
    ).round(2)
    counts_df["capped_share_pct"] = (
        counts_df["capped_windows"] * 100.0 / total_capped
    ).round(2)
    counts_df = counts_df.sort_values(
        ["capped_windows", "raw_windows", group_col],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    return capped_df, counts_df

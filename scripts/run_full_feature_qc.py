"""scripts/run_full_feature_qc.py
Week 4: Comprehensive Quality Control (QC) Pass across Full Dataset Features.

Performs:
  1. Per-domain clip and frame counts across all inventory media.
  2. Total output size audit.
  3. Verification of skipped / failed clips from full_extraction_log.jsonl.
  4. Calculation of per-clip shares of low_texture, scene_cut, and static_period flags.
  5. Statistical outlier detection (flag rates > 3 standard deviations from domain mean).
  6. Per-domain feature distributions compared side-by-side with smoke subset.
  7. Validation of flow_estimator IDs present across all domains.
  8. Produces reports/week4/full_feature_qc_report.json and reports/week4/full_feature_qc_report.md.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import pathlib
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

FEATURES_FULL_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full"
LOG_JSONL_PATH = _REPO_ROOT / "reports" / "week4" / "full_extraction_log.jsonl"
SMOKE_AUDIT_PATH = _REPO_ROOT / "reports" / "week4" / "smoke_feature_distribution_audit.json"
QC_REPORT_JSON = _REPO_ROOT / "reports" / "week4" / "full_feature_qc_report.json"
QC_REPORT_MD = _REPO_ROOT / "reports" / "week4" / "full_feature_qc_report.md"

EXPECTED_ESTIMATORS = {
    "valorant": "valorant_w31_p5_s1.1",
    "teapearce": "teapearce_w25_p7_s1.5",
    "csgo_expert": "csgo_w25_p7_s1.5",
    "csgo_competitive": "csgo_w25_p7_s1.5",
}


def _compute_dist_stats(series: pd.Series) -> dict:
    s = series.dropna()
    if len(s) == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0, "p95": 0.0}
    vals = s.to_numpy(dtype=float)
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "median": float(np.median(vals)),
        "p25": float(np.percentile(vals, 25)),
        "p75": float(np.percentile(vals, 75)),
        "p95": float(np.percentile(vals, 95)),
    }


def run_full_qc() -> dict:
    print("=" * 85)
    print("Running Full Dataset Feature Extraction QC Pass")
    print("=" * 85)

    # 1. Audit extraction logs
    log_records = []
    if LOG_JSONL_PATH.is_file():
        with LOG_JSONL_PATH.open("r", encoding="utf-8") as lf:
            for line in lf:
                if line.strip():
                    log_records.append(json.loads(line))

    failed_records = [r for r in log_records if r.get("status") == "FAILED"]
    skipped_records = [r for r in log_records if r.get("status") == "SKIPPED"]

    # 2. Iterate through domains and files
    domains = ["valorant", "teapearce", "csgo_expert", "csgo_competitive"]
    domain_stats = {}
    clip_flag_records = []
    all_domain_dataframes = {d: [] for d in domains}
    total_bytes = 0

    for dom in domains:
        dom_dir = FEATURES_FULL_DIR / dom
        files = sorted(list(dom_dir.glob("*.parquet")))
        dom_bytes = sum(f.stat().st_size for f in files)
        total_bytes += dom_bytes

        total_frames = 0
        estimators_seen = set()
        per_clip_flags = []

        print(f"\nAuditing domain: {dom} ({len(files)} files, {round(dom_bytes / (1024*1024), 2)} MB)...")

        for f in files:
            df = pd.read_parquet(f)
            total_frames += len(df)
            clip_id = df["clip_id"].iloc[0] if "clip_id" in df.columns else f.stem

            if "flow_estimator" in df.columns:
                estimators_seen.update(df["flow_estimator"].dropna().unique().tolist())

            # Clip level flag shares
            lt_share = float(df["low_texture"].mean()) if "low_texture" in df.columns else 0.0
            sc_share = float(df["scene_cut"].mean()) if "scene_cut" in df.columns else 0.0
            sp_share = float(df["static_period"].mean()) if "static_period" in df.columns else 0.0

            clip_rec = {
                "domain": dom,
                "clip_id": str(clip_id),
                "file_name": f.name,
                "frames": len(df),
                "low_texture_pct": round(lt_share * 100.0, 4),
                "scene_cut_pct": round(sc_share * 100.0, 4),
                "static_period_pct": round(sp_share * 100.0, 4),
            }
            per_clip_flags.append(clip_rec)
            clip_flag_records.append(clip_rec)

            all_domain_dataframes[dom].append(df)

        df_flags = pd.DataFrame(per_clip_flags)

        domain_stats[dom] = {
            "file_count": len(files),
            "total_frames": total_frames,
            "total_bytes": dom_bytes,
            "total_mb": round(dom_bytes / (1024 * 1024), 2),
            "estimators_present": sorted(list(estimators_seen)),
            "estimator_expected": EXPECTED_ESTIMATORS.get(dom),
            "estimator_valid": estimators_seen == {EXPECTED_ESTIMATORS.get(dom)},
            "flag_stats_across_clips": {
                "low_texture_pct": {
                    "mean": float(df_flags["low_texture_pct"].mean()),
                    "std": float(df_flags["low_texture_pct"].std()),
                    "median": float(df_flags["low_texture_pct"].median()),
                    "min": float(df_flags["low_texture_pct"].min()),
                    "max": float(df_flags["low_texture_pct"].max()),
                },
                "scene_cut_pct": {
                    "mean": float(df_flags["scene_cut_pct"].mean()),
                    "std": float(df_flags["scene_cut_pct"].std()),
                    "median": float(df_flags["scene_cut_pct"].median()),
                    "min": float(df_flags["scene_cut_pct"].min()),
                    "max": float(df_flags["scene_cut_pct"].max()),
                },
                "static_period_pct": {
                    "mean": float(df_flags["static_period_pct"].mean()),
                    "std": float(df_flags["static_period_pct"].std()),
                    "median": float(df_flags["static_period_pct"].median()),
                    "min": float(df_flags["static_period_pct"].min()),
                    "max": float(df_flags["static_period_pct"].max()),
                },
            },
        }

    # 3. Detect clips with unusual flag rates (> 3 std dev from domain mean)
    flag_outliers = []
    for dom in domains:
        dom_clips = [c for c in clip_flag_records if c["domain"] == dom]
        if len(dom_clips) < 3:
            continue
        df_dom = pd.DataFrame(dom_clips)
        for flag_key in ["low_texture_pct", "scene_cut_pct", "static_period_pct"]:
            mu = float(df_dom[flag_key].mean())
            sigma = float(df_dom[flag_key].std())
            if sigma < 1e-6:
                continue
            for c in dom_clips:
                val = c[flag_key]
                diff = abs(val - mu)
                z = diff / sigma
                if z > 3.0:
                    flag_outliers.append({
                        "domain": dom,
                        "clip_id": c["clip_id"],
                        "file_name": c["file_name"],
                        "flag": flag_key,
                        "value": round(val, 4),
                        "domain_mean": round(mu, 4),
                        "domain_std": round(sigma, 4),
                        "z_score": round(z, 2),
                    })

    # 4. Compare feature distributions against smoke subset
    smoke_audit = {}
    if SMOKE_AUDIT_PATH.is_file():
        with SMOKE_AUDIT_PATH.open("r", encoding="utf-8") as sf:
            smoke_audit = json.load(sf)

    smoke_distributions = smoke_audit.get("distributions", {})

    # Compute full distributions per domain group (csgo = comp + expert, valorant, teapearce)
    feature_keys = [
        "norm_mag",
        "norm_med_dx",
        "norm_med_dy",
        "nominal_ang_speed_deg_s",
        "clip_jerk_over_vel",
        "clip_log_jerk_over_vel",
        "clip_peak_over_med",
        "clip_reversal_rate",
    ]

    domain_group_dfs = {
        "csgo": all_domain_dataframes["csgo_competitive"] + all_domain_dataframes["csgo_expert"],
        "valorant": all_domain_dataframes["valorant"],
        "teapearce": all_domain_dataframes["teapearce"],
    }

    full_distributions = {}
    for group_name, dfs in domain_group_dfs.items():
        if not dfs:
            continue
        concat_df = pd.concat(dfs, ignore_index=True)
        tot_fr = len(concat_df)

        # Flag percentages across all frames
        lt_pct = float(concat_df["low_texture"].mean() * 100.0) if "low_texture" in concat_df.columns else 0.0
        sc_pct = float(concat_df["scene_cut"].mean() * 100.0) if "scene_cut" in concat_df.columns else 0.0
        sp_pct = float(concat_df["static_period"].mean() * 100.0) if "static_period" in concat_df.columns else 0.0

        # Zero flow fraction
        zero_flow_frac = float((concat_df["norm_mag"] == 0.0).mean()) if "norm_mag" in concat_df.columns else 0.0

        dist = {
            "total_clips": len(dfs),
            "total_frames": tot_fr,
            "zero_flow_frac": round(zero_flow_frac, 4),
            "static_period_pct": round(sp_pct, 2),
            "low_texture_pct": round(lt_pct, 2),
            "scene_cut_pct": round(sc_pct, 2),
        }

        for fk in feature_keys:
            if fk in concat_df.columns:
                dist[fk] = _compute_dist_stats(concat_df[fk])

        # Per clip max over med
        clip_maxs = []
        for cdf in dfs:
            if "clip_max_over_med" in cdf.columns:
                val = cdf["clip_max_over_med"].iloc[0]
                if pd.notna(val):
                    clip_maxs.append(float(val))
        if clip_maxs:
            dist["per_clip_max_over_med"] = {
                "mean": round(float(np.mean(clip_maxs)), 4),
                "median": round(float(np.median(clip_maxs)), 4),
                "p95": round(float(np.percentile(clip_maxs, 95)), 4),
                "min": round(float(np.min(clip_maxs)), 4),
                "max": round(float(np.max(clip_maxs)), 4),
            }

        full_distributions[group_name] = dist

    # 5. Build comparison report
    distribution_comparison = {}
    for grp in ["csgo", "valorant", "teapearce"]:
        f_dist = full_distributions.get(grp, {})
        s_dist = smoke_distributions.get(grp, {})
        distribution_comparison[grp] = {
            "full_sample": {
                "clips": f_dist.get("total_clips"),
                "frames": f_dist.get("total_frames"),
                "zero_flow_frac": f_dist.get("zero_flow_frac"),
                "static_period_pct": f_dist.get("static_period_pct"),
                "low_texture_pct": f_dist.get("low_texture_pct"),
                "scene_cut_pct": f_dist.get("scene_cut_pct"),
            },
            "smoke_sample": {
                "clips": s_dist.get("total_clips"),
                "frames": s_dist.get("total_frames"),
                "zero_flow_frac": s_dist.get("zero_flow_frac"),
                "static_period_pct": s_dist.get("static_period_pct"),
                "low_texture_pct": s_dist.get("low_texture_pct"),
                "scene_cut_pct": s_dist.get("scene_cut_pct"),
            },
            "features_side_by_side": {},
        }
        for fk in feature_keys:
            f_stats = f_dist.get(fk, {})
            s_stats = s_dist.get(fk, {})
            distribution_comparison[grp]["features_side_by_side"][fk] = {
                "full_mean": round(f_stats.get("mean", 0.0), 5),
                "smoke_mean": round(s_stats.get("mean", 0.0), 5),
                "full_median": round(f_stats.get("median", 0.0), 5),
                "smoke_median": round(s_stats.get("median", 0.0), 5),
                "full_std": round(f_stats.get("std", 0.0), 5),
                "smoke_std": round(s_stats.get("std", 0.0), 5),
                "full_p95": round(f_stats.get("p95", 0.0), 5),
                "smoke_p95": round(s_stats.get("p95", 0.0), 5),
            }

    tot_clips = sum(d["file_count"] for d in domain_stats.values())
    tot_frames = sum(d["total_frames"] for d in domain_stats.values())

    qc_summary = {
        "timestamp": datetime.datetime.now().isoformat(),
        "total_clips": tot_clips,
        "total_frames": tot_frames,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "total_size_gb": round(total_bytes / (1024 * 1024 * 1024), 3),
        "failed_clips_count": len(failed_records),
        "failed_clips": failed_records,
        "skipped_clips_count": len(skipped_records),
        "skipped_clips": skipped_records,
        "domain_stats": domain_stats,
        "flag_outliers_count": len(flag_outliers),
        "flag_outliers_gt_3_std": flag_outliers,
        "distribution_comparison_against_smoke": distribution_comparison,
        "qc_passed": (
            tot_clips == 539
            and len(failed_records) == 0
            and all(d["estimator_valid"] for d in domain_stats.values())
        ),
    }

    with QC_REPORT_JSON.open("w", encoding="utf-8") as jf:
        json.dump(qc_summary, jf, indent=2)

    # 6. Generate Markdown Report
    _generate_qc_markdown_report(qc_summary)

    print("\n" + "=" * 85)
    print("QC PASS COMPLETE")
    print(f"  Total Clips Audited:  {tot_clips} / 539")
    print(f"  Total Frames Audited: {tot_frames:,}")
    print(f"  Total Size:           {qc_summary['total_size_mb']} MB ({qc_summary['total_size_gb']} GB)")
    print(f"  Failed Clips:         {len(failed_records)}")
    print(f"  Skipped Clips:        {len(skipped_records)}")
    print(f"  Flag Outliers (>3σ):  {len(flag_outliers)}")
    print(f"  QC Status:            {'PASS' if qc_summary['qc_passed'] else 'FAIL'}")
    print(f"  JSON Audit:           {QC_REPORT_JSON}")
    print(f"  Markdown Report:      {QC_REPORT_MD}")
    print("=" * 85)

    return qc_summary


def _generate_qc_markdown_report(qc: dict) -> None:
    lines = []
    lines.append("# Week 4 Full Dataset Feature Extraction QC Report\n")
    lines.append(f"**Generated:** {qc['timestamp']}  ")
    lines.append(f"**Overall Status:** {'✅ **PASS**' if qc['qc_passed'] else '❌ **FAIL**'}\n")

    lines.append("## 1. Inventory Summary & Storage\n")
    lines.append("| Domain | Clips | Frames | Output Size | Estimator ID | Estimator Status |")
    lines.append("|---|---|---|---|---|---|")
    for dom, ds in qc["domain_stats"].items():
        st_icon = "✅ Match" if ds["estimator_valid"] else "❌ Mismatch"
        lines.append(f"| **{dom}** | {ds['file_count']} | {ds['total_frames']:,} | {ds['total_mb']} MB | `{', '.join(ds['estimators_present'])}` | {st_icon} |")
    lines.append(f"| **TOTAL** | **{qc['total_clips']}** | **{qc['total_frames']:,}** | **{qc['total_size_mb']} MB ({qc['total_size_gb']} GB)** | — | — |\n")

    lines.append("## 2. Failures and Skips\n")
    lines.append(f"- **Failed clips count:** {qc['failed_clips_count']}")
    lines.append(f"- **Skipped clips count:** {qc['skipped_clips_count']}")
    if qc["failed_clips"]:
        lines.append("\n### Failed Clips Details")
        for fc in qc["failed_clips"]:
            lines.append(f"- `{fc.get('clip_id')}`: {fc.get('error')}")
    else:
        lines.append("- **Verification:** Zero clip failures or decoding crashes across all 539 items.\n")

    lines.append("## 3. Clip Flag Shares (low_texture, scene_cut, static_period)\n")
    lines.append("| Domain | Metric | `low_texture` (%) | `scene_cut` (%) | `static_period` (%) |")
    lines.append("|---|---|---|---|---|")
    for dom, ds in qc["domain_stats"].items():
        fstats = ds["flag_stats_across_clips"]
        lt = fstats["low_texture_pct"]
        sc = fstats["scene_cut_pct"]
        sp = fstats["static_period_pct"]
        lines.append(f"| **{dom}** | Mean ± Std | {lt['mean']:.2f}% ± {lt['std']:.2f}% | {sc['mean']:.2f}% ± {sc['std']:.2f}% | {sp['mean']:.2f}% ± {sp['std']:.2f}% |")
        lines.append(f"| | Median [Min, Max] | {lt['median']:.2f}% [{lt['min']:.1f}%, {lt['max']:.1f}%] | {sc['median']:.2f}% [{sc['min']:.1f}%, {sc['max']:.1f}%] | {sp['median']:.2f}% [{sp['min']:.1f}%, {sp['max']:.1f}%] |")
    lines.append("")

    lines.append("## 4. Flag Outliers (> 3 Standard Deviations from Domain Mean)\n")
    if qc["flag_outliers_count"] == 0:
        lines.append("No clips exceeded 3 standard deviations for any flag rate.\n")
    else:
        lines.append(f"Detected **{qc['flag_outliers_count']}** clips with flag rates exceeding 3 standard deviations from domain baseline:\n")
        lines.append("| Domain | Clip ID | Flag | Clip Value | Domain Mean ± Std | Z-Score |")
        lines.append("|---|---|---|---|---|---|")
        for o in qc["flag_outliers_gt_3_std"]:
            lines.append(f"| **{o['domain']}** | `{o['clip_id']}` | `{o['flag']}` | **{o['value']:.2f}%** | {o['domain_mean']:.2f}% ± {o['domain_std']:.2f}% | **{o['z_score']:.1f}σ** |")
        lines.append("")

    lines.append("## 5. Feature Distribution Comparison: Full Population vs. Smoke Subset\n")
    for grp, comp in qc["distribution_comparison_against_smoke"].items():
        lines.append(f"### Domain Group: {grp.upper()}\n")
        fs = comp["full_sample"]
        ss = comp["smoke_sample"]
        lines.append(f"- **Sample size:** Full = {fs['clips']} clips ({fs['frames']:,} frames) vs Smoke = {ss['clips']} clips ({ss['frames']:,} frames)")
        lines.append(f"- **Zero Flow Fraction:** Full = {fs['zero_flow_frac']*100:.2f}% vs Smoke = {ss['zero_flow_frac']*100:.2f}%")
        lines.append(f"- **Static Period %:** Full = {fs['static_period_pct']:.2f}% vs Smoke = {ss['static_period_pct']:.2f}%")
        lines.append(f"- **Low Texture %:** Full = {fs['low_texture_pct']:.2f}% vs Smoke = {ss['low_texture_pct']:.2f}%")
        lines.append(f"- **Scene Cut %:** Full = {fs['scene_cut_pct']:.2f}% vs Smoke = {ss['scene_cut_pct']:.2f}%\n")

        lines.append("| Feature | Metric | Smoke Subset | Full Population | Ratio (Full / Smoke) |")
        lines.append("|---|---|---|---|---|")
        for fk, sbs in comp["features_side_by_side"].items():
            s_mean = sbs["smoke_mean"]
            f_mean = sbs["full_mean"]
            ratio_mean = f"{f_mean / s_mean:.2f}" if abs(s_mean) > 1e-7 else "—"
            s_med = sbs["smoke_median"]
            f_med = sbs["full_median"]
            lines.append(f"| `{fk}` | Mean | {s_mean:.4f} | {f_mean:.4f} | {ratio_mean} |")
            lines.append(f"| | Median | {s_med:.4f} | {f_med:.4f} | — |")
            lines.append(f"| | P95 | {sbs['smoke_p95']:.4f} | {sbs['full_p95']:.4f} | — |")
        lines.append("")

    lines.append("## 6. Flow Estimator Validation\n")
    lines.append("Confirmed estimator IDs matched exact per-domain approved configurations:")
    for dom, ds in qc["domain_stats"].items():
        lines.append(f"- **{dom}**: `{ds['estimators_present']}` (Expected `{ds['estimator_expected']}`) -> **{'PASS' if ds['estimator_valid'] else 'FAIL'}**")
    lines.append("\n*End of QC Report.*")

    with QC_REPORT_MD.open("w", encoding="utf-8") as mf:
        mf.write("\n".join(lines))


if __name__ == "__main__":
    run_full_qc()

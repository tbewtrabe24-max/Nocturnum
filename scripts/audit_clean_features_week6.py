"""scripts/audit_clean_features_week6.py
Comprehensive feature audit on clean window dataset for Week 6 Part 1.
Analyzes per-domain missingness, constant features, correlation clusters,
and train/val/test distribution drift.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from nocturnum.features import (
    MODEL_INPUT_FEATURES,
    MODEL_INPUT_KINEMATIC_FEATURES,
    MODEL_INPUT_TARGET_FEATURES,
    FORBIDDEN_DOMAIN_COLUMNS,
)

def run_feature_audit():
    repo_root = Path(__file__).resolve().parent.parent
    clean_2s_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    clean_4s_path = repo_root / "data" / "derived" / "windows" / "windows_4s.parquet"
    out_json = repo_root / "reports" / "week6" / "feature_audit_clean.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    df_2s = pd.read_parquet(clean_2s_path)
    df_4s = pd.read_parquet(clean_4s_path)

    domains = ["csgo_competitive", "valorant", "teapearce"]
    eval_only_domains = ["csgo_expert"]

    audit_report = {
        "dataset_2s_path": str(clean_2s_path),
        "total_windows_2s": len(df_2s),
        "total_windows_4s": len(df_4s),
        "canonical_features_count": len(MODEL_INPUT_FEATURES),
        "kinematic_features_count": len(MODEL_INPUT_KINEMATIC_FEATURES),
        "target_features_count": len(MODEL_INPUT_TARGET_FEATURES),
        "domains": {}
    }

    # Split breakdown
    split_crosstab = pd.crosstab(df_2s["domain"], df_2s["default_split"]).to_dict()
    audit_report["split_counts_2s"] = split_crosstab

    for dom in domains + eval_only_domains:
        dom_df = df_2s[df_2s["domain"] == dom].copy()
        splits = dom_df["default_split"].unique().tolist()
        
        dom_summary = {
            "total_windows": len(dom_df),
            "splits": {s: int((dom_df["default_split"] == s).sum()) for s in splits},
            "missingness": {},
            "constant_or_near_constant": [],
            "correlation_clusters_train": [],
            "distribution_drift": {}
        }

        # 1. Missingness per feature across entire domain and per split
        for feat in MODEL_INPUT_FEATURES:
            total_missing = int(dom_df[feat].isna().sum())
            missing_pct = round(100.0 * total_missing / len(dom_df), 2)
            dom_summary["missingness"][feat] = {
                "total_missing": total_missing,
                "pct_missing": missing_pct,
                "by_split": {
                    s: {
                        "missing": int(dom_df[dom_df["default_split"] == s][feat].isna().sum()),
                        "pct": round(100.0 * dom_df[dom_df["default_split"] == s][feat].isna().sum() / max(1, (dom_df["default_split"] == s).sum()), 2)
                    }
                    for s in splits
                }
            }

        # 2. Constant / Near-constant features (checked on train if present, else on full domain)
        train_df = dom_df[dom_df["default_split"] == "train"] if "train" in splits else dom_df
        for feat in MODEL_INPUT_FEATURES:
            vals = train_df[feat].dropna()
            if len(vals) == 0:
                dom_summary["constant_or_near_constant"].append({
                    "feature": feat,
                    "reason": "all_nan",
                    "std": 0.0,
                    "unique_count": 0
                })
            else:
                std_val = float(vals.std())
                n_uniq = int(vals.nunique())
                if std_val < 1e-6 or n_uniq <= 1:
                    dom_summary["constant_or_near_constant"].append({
                        "feature": feat,
                        "reason": "constant_or_zero_variance",
                        "std": std_val,
                        "unique_count": n_uniq
                    })

        # 3. Correlation clusters on clean train (Pearson |r| > 0.90)
        if "train" in splits and len(train_df) > 50:
            # Kinematic features have 0 missing values
            kin_train = train_df[MODEL_INPUT_KINEMATIC_FEATURES].dropna()
            corr_mat = kin_train.corr().abs()
            high_corr_pairs = []
            cols = kin_train.columns
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    r_val = float(corr_mat.iloc[i, j])
                    if r_val > 0.90:
                        high_corr_pairs.append({
                            "feature_a": cols[i],
                            "feature_b": cols[j],
                            "abs_pearson_r": round(r_val, 4)
                        })
            dom_summary["correlation_clusters_train"] = sorted(high_corr_pairs, key=lambda x: -x["abs_pearson_r"])

        # 4. Distribution drift between train vs val and train vs test
        if "train" in splits and "val" in splits and "test" in splits:
            val_df = dom_df[dom_df["default_split"] == "val"]
            test_df = dom_df[dom_df["default_split"] == "test"]
            drift_res = {}
            for feat in MODEL_INPUT_FEATURES:
                train_vals = train_df[feat].dropna().values
                val_vals = val_df[feat].dropna().values
                test_vals = test_df[feat].dropna().values

                stat_val, p_val = (float(ks_2samp(train_vals, val_vals).statistic), float(ks_2samp(train_vals, val_vals).pvalue)) if len(train_vals) > 0 and len(val_vals) > 0 else (0.0, 1.0)
                stat_test, p_test = (float(ks_2samp(train_vals, test_vals).statistic), float(ks_2samp(train_vals, test_vals).pvalue)) if len(train_vals) > 0 and len(test_vals) > 0 else (0.0, 1.0)

                train_mean = float(np.mean(train_vals)) if len(train_vals) > 0 else 0.0
                train_std = float(np.std(train_vals)) if len(train_vals) > 0 else 1.0
                val_mean = float(np.mean(val_vals)) if len(val_vals) > 0 else 0.0
                test_mean = float(np.mean(test_vals)) if len(test_vals) > 0 else 0.0

                drift_res[feat] = {
                    "train_mean": round(train_mean, 4),
                    "train_std": round(train_std, 4),
                    "val_ks_stat": round(stat_val, 4),
                    "val_ks_p": round(p_val, 4),
                    "val_drift_flag": stat_val > 0.15,
                    "test_ks_stat": round(stat_test, 4),
                    "test_ks_p": round(p_test, 4),
                    "test_drift_flag": stat_test > 0.15,
                }
            dom_summary["distribution_drift"] = drift_res

        audit_report["domains"][dom] = dom_summary

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print(f"Feature audit completed and saved to {out_json}")
    return audit_report

if __name__ == "__main__":
    run_feature_audit()

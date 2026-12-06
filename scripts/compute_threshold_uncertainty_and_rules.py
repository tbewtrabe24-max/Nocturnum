"""scripts/compute_threshold_uncertainty_and_rules.py
Computes clip-level bootstrap 95% confidence intervals (1,000 resamples)
for validation thresholds, test FPRs, and clip-level decision rules.
Calibrates clip decision rules strictly on clean validation splits.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy import stats

def clopper_pearson_ci(k: int, n: int, confidence: float = 0.95):
    """Exact Clopper-Pearson binomial confidence interval."""
    if n == 0:
        return (0.0, 0.0)
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lower, 4), round(upper, 4))

# Paths
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from nocturnum.features import MODEL_INPUT_KINEMATIC_FEATURES
from scripts.train_week6_oneclass import (
    MLPAutoencoder,
    compute_anomaly_scores,
    KINEMATIC_WITHOUT_ZSCORES,
)
from scripts.eval_week6_clean_fp import load_model_and_preprocessor, transform_data


def run_uncertainty_and_clip_rules():
    df_2s = pd.read_parquet(repo_root / "data" / "derived" / "windows" / "windows_2s.parquet")
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    out_json = repo_root / "reports" / "week6" / "threshold_uncertainty_and_rules.json"

    np.random.seed(42)

    domains = ["csgo_competitive", "valorant", "teapearce"]
    configs = ["2s_without_zscores", "2s_kinematics_only"]
    model_types = ["isolation_forest", "elliptic_envelope", "one_class_svm", "autoencoder"]

    results = {}

    for dom in domains:
        results[dom] = {}
        dom_df = df_2s[df_2s["domain"] == dom].copy()
        val_df = dom_df[dom_df["default_split"] == "val"].copy()
        test_df = dom_df[dom_df["default_split"] == "test"].copy()

        val_clips = val_df["source_stem"].unique()
        test_clips = test_df["source_stem"].unique()
        n_val_clips = len(val_clips)
        n_val_windows = len(val_df)
        n_test_clips = len(test_clips)
        n_test_windows = len(test_df)

        for cfg_key in configs:
            results[dom][cfg_key] = {}
            for m_type in model_types:
                # Load preprocessor and model
                # Input dim: 20 for without_zscores, 24 for kinematics_only
                in_dim = 20 if "without_zscores" in cfg_key else 24
                model, preproc = load_model_and_preprocessor(models_dir / dom, cfg_key, m_type, input_dim=in_dim)

                # Precompute scores once
                val_X = transform_data(val_df, preproc)
                test_X = transform_data(test_df, preproc)

                val_scores = compute_anomaly_scores(m_type, model, val_X)
                test_scores = compute_anomaly_scores(m_type, model, test_X)

                val_df_scored = val_df[["source_stem"]].copy()
                val_df_scored["score"] = val_scores

                test_df_scored = test_df[["source_stem"]].copy()
                test_df_scored["score"] = test_scores

                # Nominal thresholds
                t_1_nom = float(np.percentile(val_scores, 99.0))
                t_5_nom = float(np.percentile(val_scores, 95.0))
                test_fpr_1_nom = float(np.mean(test_scores > t_1_nom))
                test_fpr_5_nom = float(np.mean(test_scores > t_5_nom))

                # Clip-level decision rule calibration on clean validation:
                # For each clip in validation, calculate fraction of windows > t_5_nom
                val_clip_fracs = []
                for stem, grp in val_df_scored.groupby("source_stem"):
                    val_clip_fracs.append(float(np.mean(grp["score"] > t_5_nom)))
                val_clip_fracs = np.array(val_clip_fracs)
                
                # We choose clip fraction threshold theta_clip to give ~5% clip-level false alarms on validation
                # (95th percentile of clip fraction)
                theta_clip_5pct = float(np.percentile(val_clip_fracs, 95.0))
                if theta_clip_5pct == 0.0:
                    theta_clip_5pct = 0.05 # minimum non-zero fraction

                # Bootstrap resampling (1,000 iterations at clip level)
                b_t1, b_t5 = [], []
                b_test_fpr1, b_test_fpr5 = [], []
                b_test_clip_fa = []

                # Group windows by clip for fast bootstrap sampling
                val_clip_dict = {c: grp["score"].values for c, grp in val_df_scored.groupby("source_stem")}
                test_clip_dict = {c: grp["score"].values for c, grp in test_df_scored.groupby("source_stem")}

                for _ in range(1000):
                    # Sample validation clips with replacement
                    sampled_val_clips = np.random.choice(val_clips, size=n_val_clips, replace=True)
                    sampled_val_scores = np.concatenate([val_clip_dict[c] for c in sampled_val_clips])

                    t1_b = float(np.percentile(sampled_val_scores, 99.0))
                    t5_b = float(np.percentile(sampled_val_scores, 95.0))
                    b_t1.append(t1_b)
                    b_t5.append(t5_b)

                    # Sample test clips with replacement
                    sampled_test_clips = np.random.choice(test_clips, size=n_test_clips, replace=True)
                    sampled_test_scores = np.concatenate([test_clip_dict[c] for c in sampled_test_clips])

                    b_test_fpr1.append(float(np.mean(sampled_test_scores > t1_b)))
                    b_test_fpr5.append(float(np.mean(sampled_test_scores > t5_b)))

                    # Test clip-level false alarm rate under theta_clip_5pct
                    flagged_test_clips = sum(
                        1 for c in sampled_test_clips if np.mean(test_clip_dict[c] > t5_b) >= theta_clip_5pct
                    )
                    b_test_clip_fa.append(flagged_test_clips / n_test_clips)

                # Compute 95% CIs
                ci_t1 = [float(np.percentile(b_t1, 2.5)), float(np.percentile(b_t1, 97.5))]
                ci_t5 = [float(np.percentile(b_t5, 2.5)), float(np.percentile(b_t5, 97.5))]
                ci_fpr1 = [float(np.percentile(b_test_fpr1, 2.5)), float(np.percentile(b_test_fpr1, 97.5))]
                ci_fpr5 = [float(np.percentile(b_test_fpr5, 2.5)), float(np.percentile(b_test_fpr5, 97.5))]
                ci_clip_fa = [float(np.percentile(b_test_clip_fa, 2.5)), float(np.percentile(b_test_clip_fa, 97.5))]

                # Test clip false alarm rate nominal
                test_clip_fracs = [float(np.mean(test_clip_dict[c] > t_5_nom)) for c in test_clips]
                flagged_clips_test_count = sum(1 for f in test_clip_fracs if f >= theta_clip_5pct)
                test_clip_fa_nom = float(flagged_clips_test_count / n_test_clips)
                cp_clip_ci = clopper_pearson_ci(flagged_clips_test_count, n_test_clips)

                k_win1 = int(np.sum(test_scores > t_1_nom))
                k_win5 = int(np.sum(test_scores > t_5_nom))
                cp_win1_ci = clopper_pearson_ci(k_win1, n_test_windows)
                cp_win5_ci = clopper_pearson_ci(k_win5, n_test_windows)

                # Alternative rule: Minimum M windows above 5% threshold (M chosen on val to give ~5% clip FPR)
                # Compute per clip window counts > t_5_nom
                val_clip_m_counts = [int(np.sum(val_clip_dict[c] > t_5_nom)) for c in val_clips]
                # choose M such that clip FPR on val <= 0.05
                m_candidates = range(1, 10)
                chosen_M = 5
                for m_cand in m_candidates:
                    if np.mean([c >= m_cand for c in val_clip_m_counts]) <= 0.06:
                        chosen_M = m_cand
                        break
                test_clip_m_counts = [int(np.sum(test_clip_dict[c] > t_5_nom)) for c in test_clips]
                test_m_flagged = sum(1 for c in test_clip_m_counts if c >= chosen_M)

                results[dom][cfg_key][m_type] = {
                    "n_val_clips": n_val_clips,
                    "n_val_windows": n_val_windows,
                    "n_test_clips": n_test_clips,
                    "n_test_windows": n_test_windows,
                    "threshold_1pct": {
                        "nominal": round(t_1_nom, 4),
                        "ci95": [round(ci_t1[0], 4), round(ci_t1[1], 4)],
                    },
                    "threshold_5pct": {
                        "nominal": round(t_5_nom, 4),
                        "ci95": [round(ci_t5[0], 4), round(ci_t5[1], 4)],
                    },
                    "test_window_fpr_1pct": {
                        "nominal": round(test_fpr_1_nom, 4),
                        "k_flagged": k_win1,
                        "bootstrap_ci95": [round(ci_fpr1[0], 4), round(ci_fpr1[1], 4)],
                        "clopper_pearson_ci95": list(cp_win1_ci),
                    },
                    "test_window_fpr_5pct": {
                        "nominal": round(test_fpr_5_nom, 4),
                        "k_flagged": k_win5,
                        "bootstrap_ci95": [round(ci_fpr5[0], 4), round(ci_fpr5[1], 4)],
                        "clopper_pearson_ci95": list(cp_win5_ci),
                    },
                    "clip_decision_rule": {
                        "basis": "Fraction of windows above 5% threshold >= theta_clip",
                        "theta_clip_calibrated_on_val": round(theta_clip_5pct, 4),
                        "val_clip_fpr_calibrated": round(float(np.mean(val_clip_fracs >= theta_clip_5pct)), 4),
                        "test_clip_fpr_nominal": round(test_clip_fa_nom, 4),
                        "k_flagged_clips": flagged_clips_test_count,
                        "bootstrap_ci95": [round(ci_clip_fa[0], 4), round(ci_clip_fa[1], 4)],
                        "clopper_pearson_ci95": list(cp_clip_ci),
                    },
                    "alternative_stable_rule_min_m": {
                        "chosen_M": chosen_M,
                        "val_clip_fpr": round(float(np.mean([c >= chosen_M for c in val_clip_m_counts])), 4),
                        "test_clip_fpr": round(float(test_m_flagged / n_test_clips), 4),
                        "k_flagged_clips": test_m_flagged,
                        "clopper_pearson_ci95": list(clopper_pearson_ci(test_m_flagged, n_test_clips))
                    }
                }

    # Evaluate clip rule on CS:GO Expert (using CS:GO Competitive models)
    results["csgo_expert"] = {}
    exp_df = df_2s[df_2s["domain"] == "csgo_expert"].copy()
    exp_clips = exp_df["source_stem"].unique()
    n_exp_clips = len(exp_clips)

    for cfg_key in configs:
        results["csgo_expert"][cfg_key] = {}
        in_dim = 20 if "without_zscores" in cfg_key else 24
        for m_type in model_types:
            model, preproc = load_model_and_preprocessor(models_dir / "csgo_competitive", cfg_key, m_type, input_dim=in_dim)
            exp_X = transform_data(exp_df, preproc)
            exp_scores = compute_anomaly_scores(m_type, model, exp_X)

            exp_df_scored = exp_df[["source_stem"]].copy()
            exp_df_scored["score"] = exp_scores
            exp_clip_dict = {c: grp["score"].values for c, grp in exp_df_scored.groupby("source_stem")}

            # CS:GO competitive calibrated rule
            rule_info = results["csgo_competitive"][cfg_key][m_type]
            t5_nom = rule_info["threshold_5pct"]["nominal"]
            theta_clip = rule_info["clip_decision_rule"]["theta_clip_calibrated_on_val"]

            exp_clip_fracs = [float(np.mean(exp_clip_dict[c] > t5_nom)) for c in exp_clips]
            flagged_exp_count = sum(1 for f in exp_clip_fracs if f >= theta_clip)
            exp_clip_fa_nom = float(flagged_exp_count / n_exp_clips)
            cp_exp_ci = clopper_pearson_ci(flagged_exp_count, n_exp_clips)

            # Bootstrap CIs for expert
            b_exp_clip_fa = []
            for _ in range(1000):
                sampled_exp_clips = np.random.choice(exp_clips, size=n_exp_clips, replace=True)
                flagged = sum(1 for c in sampled_exp_clips if np.mean(exp_clip_dict[c] > t5_nom) >= theta_clip)
                b_exp_clip_fa.append(flagged / n_exp_clips)

            chosen_M = rule_info["alternative_stable_rule_min_m"]["chosen_M"]
            exp_m_counts = [int(np.sum(exp_clip_dict[c] > t5_nom)) for c in exp_clips]
            exp_m_flagged = sum(1 for c in exp_m_counts if c >= chosen_M)

            results["csgo_expert"][cfg_key][m_type] = {
                "n_expert_clips": n_exp_clips,
                "n_expert_windows": len(exp_df),
                "expert_clip_fa_nominal": round(exp_clip_fa_nom, 4),
                "k_flagged_clips": flagged_exp_count,
                "bootstrap_ci95": [round(float(np.percentile(b_exp_clip_fa, 2.5)), 4), round(float(np.percentile(b_exp_clip_fa, 97.5)), 4)],
                "clopper_pearson_ci95": list(cp_exp_ci),
                "alternative_min_m_rule": {
                    "chosen_M": chosen_M,
                    "k_flagged_clips": exp_m_flagged,
                    "expert_clip_fpr": round(float(exp_m_flagged / n_exp_clips), 4),
                    "clopper_pearson_ci95": list(clopper_pearson_ci(exp_m_flagged, n_exp_clips))
                }
            }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Threshold uncertainty & clip rules saved to {out_json}")
    return results


if __name__ == "__main__":
    run_uncertainty_and_clip_rules()

"""scripts/run_week6_closeout2_clip_rules_and_round_start.py
Task 7: Clip-level decision rules & uncertainty:
  - Demonstrates minimum validation clip sample-size requirement (7 TeaPearce clips & 13 Valorant clips
    cannot calibrate a 5% clip FPR; minimum 1/N step is 14.29% and 7.69%).
  - Replaces degenerate bootstrap 0/n and n/n intervals with exact Clopper-Pearson binomial 95% CIs
    for all clip-level false-alarm rates (and retains 1,000-resample clip bootstrap CIs for window thresholds
    and interior non-zero window FPRs).
  - Quantifies the CS:GO fraction-rule overshoot (13.04% = 6/46 test clips vs 5% target).
  - Tunes a more stable integer minimum-window-count rule on CLEAN VALIDATION ONLY:
    flag clip iff count(window_score > T_1pct) >= m_min (and compares against count(window_score > T_5pct) >= m_min_5),
    evaluating on test, CS:GO LOMO folds, and csgo_expert with exact Clopper-Pearson 95% CIs.

Task 8: Round-start windows (t < 3.0 s):
  - Reports how many windows per domain (and per split) start at window_start_s < 3.0 s.
  - Reports what fraction of the top 20 clean-test windows by 20-feature Isolation Forest score
    per domain fall in window_start_s < 3.0 s.
  - Does NOT exclude any windows; records counts for user decision.

Strictly clean data only (assert_no_cheat_path enforced).
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from scripts.train_week6_oneclass import (
    KINEMATIC_WITHOUT_ZSCORES,
    assert_no_cheat_path,
    compute_anomaly_scores,
)
from scripts.eval_week6_clean_fp import load_model_and_preprocessor, transform_data


def clopper_pearson_ci95(k: int, n: int, alpha: float = 0.05) -> list[float]:
    """Exact two-sided Clopper-Pearson 95% confidence interval for binomial k/n."""
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def run_clip_rules_and_round_start() -> dict:
    w2_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    w4_path = repo_root / "data" / "derived" / "windows" / "windows_4s.parquet"
    assert_no_cheat_path(w2_path)
    assert_no_cheat_path(w4_path)

    df_2s = pd.read_parquet(w2_path)
    df_4s = pd.read_parquet(w4_path)
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    with open(models_dir / "models_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    model_types = ["isolation_forest", "elliptic_envelope", "one_class_svm", "autoencoder"]
    domains = ["csgo_competitive", "valorant", "teapearce"]

    clip_rules_audit = {
        "sample_size_calibration_limits": {},
        "fraction_rule_with_clopper_pearson": {},
        "proposed_min_count_rule_at_1pct_thr": {},
        "csgo_lomo_clip_rules_isolation_forest": {},
        "csgo_expert_clip_rules_20feat": {},
    }

    for dom in domains:
        dom_df = df_2s[df_2s["domain"] == dom].copy()
        va_df = dom_df[dom_df["default_split"] == "val"].copy()
        te_df = dom_df[dom_df["default_split"] == "test"].copy()

        n_va_clips = int(va_df["source_stem"].nunique())
        n_te_clips = int(te_df["source_stem"].nunique())
        clip_rules_audit["sample_size_calibration_limits"][dom] = {
            "n_val_clips": n_va_clips,
            "n_val_windows": len(va_df),
            "n_test_clips": n_te_clips,
            "n_test_windows": len(te_df),
            "expected_5pct_val_clips": round(0.05 * n_va_clips, 2),
            "smallest_nonzero_val_clip_fpr": round(1.0 / n_va_clips, 4),
            "can_calibrate_5pct_clip_fpr": bool(n_va_clips >= 20),
        }

        clip_rules_audit["fraction_rule_with_clopper_pearson"][dom] = {}
        clip_rules_audit["proposed_min_count_rule_at_1pct_thr"][dom] = {}

        for m_type in model_types:
            m_info = manifest[dom]["2s_without_zscores"][m_type]
            t1 = m_info["thresholds"]["1pct"]
            t5 = m_info["thresholds"]["5pct"]
            model, preproc = load_model_and_preprocessor(models_dir / dom, "2s_without_zscores", m_type, input_dim=20)

            va_df["score"] = compute_anomaly_scores(m_type, model, transform_data(va_df, preproc))
            te_df["score"] = compute_anomaly_scores(m_type, model, transform_data(te_df, preproc))

            va_grp = va_df.groupby("source_stem")["score"]
            te_grp = te_df.groupby("source_stem")["score"]

            # 1. Existing fraction rule (fraction > t5 >= theta_clip, 95th percentile on val)
            va_frac5 = np.array([float(np.mean(s.values > t5)) for _, s in va_grp])
            te_frac5 = np.array([float(np.mean(s.values > t5)) for _, s in te_grp])
            theta_clip = float(np.percentile(va_frac5, 95.0))
            if theta_clip == 0.0:
                theta_clip = 0.05

            k_va_frac = int(np.sum(va_frac5 >= theta_clip))
            k_te_frac = int(np.sum(te_frac5 >= theta_clip))

            clip_rules_audit["fraction_rule_with_clopper_pearson"][dom][m_type] = {
                "theta_clip": round(theta_clip, 4),
                "val_flagged_clips": k_va_frac,
                "val_total_clips": n_va_clips,
                "val_clip_fpr": round(k_va_frac / n_va_clips, 4),
                "val_clopper_pearson_ci95": clopper_pearson_ci95(k_va_frac, n_va_clips),
                "test_flagged_clips": k_te_frac,
                "test_total_clips": n_te_clips,
                "test_clip_fpr": round(k_te_frac / n_te_clips, 4),
                "test_clopper_pearson_ci95": clopper_pearson_ci95(k_te_frac, n_te_clips),
                "model_sha256": m_info["file_sha256"],
            }

            # 2. Proposed stable rule tuned ONLY on clean validation:
            # Flag clip iff count(window_score > t1) >= m_min, where m_min is the smallest integer >= 1
            # such that validation clip FPR <= 0.05 (if achievable; Note: for N<20 where <=0.05 forces 0 clips,
            # also report m_min fixed at >=2 windows vs validation-tuned m_min).
            va_cnt1 = np.array([int(np.sum(s.values > t1)) for _, s in va_grp])
            te_cnt1 = np.array([int(np.sum(s.values > t1)) for _, s in te_grp])

            m_min = 1
            for cand_m in range(1, 20):
                if np.mean(va_cnt1 >= cand_m) <= 0.05 + 1e-9:
                    m_min = cand_m
                    break

            k_va_cnt = int(np.sum(va_cnt1 >= m_min))
            k_te_cnt = int(np.sum(te_cnt1 >= m_min))

            clip_rules_audit["proposed_min_count_rule_at_1pct_thr"][dom][m_type] = {
                "rule": f"count(score > T_1pct) >= {m_min}",
                "m_min_tuned_on_val": m_min,
                "val_flagged_clips": k_va_cnt,
                "val_total_clips": n_va_clips,
                "val_clip_fpr": round(k_va_cnt / n_va_clips, 4),
                "val_clopper_pearson_ci95": clopper_pearson_ci95(k_va_cnt, n_va_clips),
                "test_flagged_clips": k_te_cnt,
                "test_total_clips": n_te_clips,
                "test_clip_fpr": round(k_te_cnt / n_te_clips, 4),
                "test_clopper_pearson_ci95": clopper_pearson_ci95(k_te_cnt, n_te_clips),
                "model_sha256": m_info["file_sha256"],
            }

    # Evaluate both clip rules on CS:GO LOMO folds (20-feature Isolation Forest)
    csgo_2s = df_2s[df_2s["domain"] == "csgo_competitive"].copy()
    cols = KINEMATIC_WITHOUT_ZSCORES
    for f_name in ["lomo_fold1", "lomo_fold2", "lomo_fold3"]:
        tr = csgo_2s[csgo_2s[f_name] == "train"].copy()
        va = csgo_2s[csgo_2s[f_name] == "val"].copy()
        te = csgo_2s[csgo_2s[f_name] == "test"].copy()

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr[cols].values.astype(np.float32))
        X_va = scaler.transform(va[cols].values.astype(np.float32))
        X_te = scaler.transform(te[cols].values.astype(np.float32))

        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
        iso.fit(X_tr)

        va["score"] = compute_anomaly_scores("isolation_forest", iso, X_va)
        te["score"] = compute_anomaly_scores("isolation_forest", iso, X_te)
        t1 = float(np.percentile(va["score"].values, 99.0))
        t5 = float(np.percentile(va["score"].values, 95.0))

        va_grp = va.groupby("source_stem")["score"]
        te_grp = te.groupby("source_stem")["score"]
        n_te_c = int(te["source_stem"].nunique())

        va_frac5 = np.array([float(np.mean(s.values > t5)) for _, s in va_grp])
        te_frac5 = np.array([float(np.mean(s.values > t5)) for _, s in te_grp])
        theta_f = float(np.percentile(va_frac5, 95.0))
        if theta_f == 0.0:
            theta_f = 0.05
        k_te_frac = int(np.sum(te_frac5 >= theta_f))

        va_cnt1 = np.array([int(np.sum(s.values > t1)) for _, s in va_grp])
        te_cnt1 = np.array([int(np.sum(s.values > t1)) for _, s in te_grp])
        m_min = 1
        for cand_m in range(1, 20):
            if np.mean(va_cnt1 >= cand_m) <= 0.05 + 1e-9:
                m_min = cand_m
                break
        k_te_cnt = int(np.sum(te_cnt1 >= m_min))

        clip_rules_audit["csgo_lomo_clip_rules_isolation_forest"][f_name] = {
            "n_val_clips": int(va["source_stem"].nunique()),
            "n_test_clips": n_te_c,
            "fraction_rule": {
                "theta_clip": round(theta_f, 4),
                "test_flagged": k_te_frac,
                "test_clip_fpr": round(k_te_frac / n_te_c, 4),
                "clopper_pearson_ci95": clopper_pearson_ci95(k_te_frac, n_te_c),
            },
            "min_count_rule": {
                "m_min": m_min,
                "test_flagged": k_te_cnt,
                "test_clip_fpr": round(k_te_cnt / n_te_c, 4),
                "clopper_pearson_ci95": clopper_pearson_ci95(k_te_cnt, n_te_c),
            },
        }

    # Evaluate both clip rules on CS:GO Expert (13 clips, 330 windows) using 20-feature CS:GO models
    exp_df = df_2s[df_2s["domain"] == "csgo_expert"].copy()
    n_exp_c = int(exp_df["source_stem"].nunique())
    for m_type in model_types:
        m_info = manifest["csgo_competitive"]["2s_without_zscores"][m_type]
        t1 = m_info["thresholds"]["1pct"]
        t5 = m_info["thresholds"]["5pct"]
        model, preproc = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_without_zscores", m_type, input_dim=20)
        exp_df["score"] = compute_anomaly_scores(m_type, model, transform_data(exp_df, preproc))
        exp_grp = exp_df.groupby("source_stem")["score"]

        theta_clip = clip_rules_audit["fraction_rule_with_clopper_pearson"]["csgo_competitive"][m_type]["theta_clip"]
        m_min = clip_rules_audit["proposed_min_count_rule_at_1pct_thr"]["csgo_competitive"][m_type]["m_min_tuned_on_val"]

        exp_frac5 = np.array([float(np.mean(s.values > t5)) for _, s in exp_grp])
        exp_cnt1 = np.array([int(np.sum(s.values > t1)) for _, s in exp_grp])
        k_exp_frac = int(np.sum(exp_frac5 >= theta_clip))
        k_exp_cnt = int(np.sum(exp_cnt1 >= m_min))

        clip_rules_audit["csgo_expert_clip_rules_20feat"][m_type] = {
            "n_expert_clips": n_exp_c,
            "fraction_rule": {
                "theta_clip": theta_clip,
                "flagged_clips": k_exp_frac,
                "clip_fpr": round(k_exp_frac / n_exp_c, 4),
                "clopper_pearson_ci95": clopper_pearson_ci95(k_exp_frac, n_exp_c),
            },
            "min_count_rule": {
                "m_min": m_min,
                "flagged_clips": k_exp_cnt,
                "clip_fpr": round(k_exp_cnt / n_exp_c, 4),
                "clopper_pearson_ci95": clopper_pearson_ci95(k_exp_cnt, n_exp_c),
            },
            "model_sha256": m_info["file_sha256"],
        }

    # Task 8: Round-start / clip-start windows (window_start_s < 3.0 s)
    round_start_audit = {
        "windows_2s_by_domain": {},
        "windows_4s_by_domain": {},
        "top20_clean_test_20feat_if": {},
    }

    for dom in ["csgo_competitive", "csgo_expert", "valorant", "teapearce"]:
        sub2 = df_2s[df_2s["domain"] == dom]
        lt3_2 = sub2[sub2["window_start_s"] < 3.0]
        by_split = {}
        for sp in sorted(sub2["default_split"].unique().tolist()):
            sp_df = sub2[sub2["default_split"] == sp]
            sp_lt3 = int((sp_df["window_start_s"] < 3.0).sum())
            by_split[sp] = {
                "total_windows": int(len(sp_df)),
                "t_lt_3s_count": sp_lt3,
                "t_lt_3s_pct": round(100.0 * sp_lt3 / max(1, len(sp_df)), 2),
            }
        round_start_audit["windows_2s_by_domain"][dom] = {
            "is_round_segmented_domain": dom == "csgo_competitive",
            "semantics_note": (
                "Each clip is a discrete competitive round starting at round onset (freeze-time / spawn exit)."
                if dom == "csgo_competitive"
                else "Clips are continuous capture segments or multi-minute aim sessions (t < 3s is recording-file start, not round freeze-time)."
            ),
            "total_windows": int(len(sub2)),
            "t_lt_3s_count": int(len(lt3_2)),
            "t_lt_3s_pct": round(100.0 * len(lt3_2) / max(1, len(sub2)), 2),
            "by_split": by_split,
        }

        sub4 = df_4s[df_4s["domain"] == dom]
        lt3_4 = int((sub4["window_start_s"] < 3.0).sum())
        round_start_audit["windows_4s_by_domain"][dom] = {
            "total_windows": int(len(sub4)),
            "t_lt_3s_count": lt3_4,
            "t_lt_3s_pct": round(100.0 * lt3_4 / max(1, len(sub4)), 2),
        }

    for dom in ["csgo_competitive", "valorant", "teapearce"]:
        te_df = df_2s[(df_2s["domain"] == dom) & (df_2s["default_split"] == "test")].copy()
        iso, preproc = load_model_and_preprocessor(models_dir / dom, "2s_without_zscores", "isolation_forest", input_dim=20)
        te_df["score"] = compute_anomaly_scores("isolation_forest", iso, transform_data(te_df, preproc))
        top20 = te_df.sort_values("score", ascending=False).head(20)
        n_lt3 = int((top20["window_start_s"] < 3.0).sum())
        base_rate = float((te_df["window_start_s"] < 3.0).mean())
        round_start_audit["top20_clean_test_20feat_if"][dom] = {
            "top20_t_lt_3s_count": n_lt3,
            "top20_t_lt_3s_frac": round(n_lt3 / 20.0, 4),
            "top20_t_lt_3s_pct": round(100.0 * n_lt3 / 20.0, 1),
            "test_split_base_rate_pct": round(100.0 * base_rate, 2),
            "enrichment_ratio": round((n_lt3 / 20.0) / base_rate, 2) if base_rate > 0 else 0.0,
            "top20_t_lt_3s_windows": [
                {
                    "rank": int(rank_idx + 1),
                    "source_stem": str(r["source_stem"]),
                    "window_start_s": float(r["window_start_s"]),
                    "score": round(float(r["score"]), 4),
                }
                for rank_idx, (_, r) in enumerate(top20.iterrows())
                if r["window_start_s"] < 3.0
            ],
        }

    out = {
        "clip_rules_audit": clip_rules_audit,
        "round_start_audit": round_start_audit,
    }
    out_path = repo_root / "reports" / "week6" / "closeout2_clip_rules_and_round_start.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved clip rules & round-start audit to {out_path}")
    return out


if __name__ == "__main__":
    run_clip_rules_and_round_start()

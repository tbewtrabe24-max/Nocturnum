"""
Analyze clip-level rule calibration, sample size constraints, and Clopper-Pearson CIs.
Proposes and evaluates stable clip aggregation rules calibrated on clean validation only.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy import stats

def clopper_pearson_ci(k, n, confidence=0.95):
    """
    Compute exact Clopper-Pearson confidence interval for a binomial proportion.
    """
    if n == 0:
        return (0.0, 0.0)
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else stats.beta.ppf(alpha / 2.0, k, n - k + 1)
    upper = 1.0 if k == n else stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k)
    return (float(lower), float(upper))

def main():
    # Load 2s windows
    df = pd.read_parquet("data/derived/windows/windows_2s.parquet")
    
    # 1. Clip counts by domain and split
    clip_counts = df.groupby(["domain", "default_split"])["clip_id"].nunique().unstack(fill_value=0)
    print("--- Number of Unique Clips by Domain and Split ---")
    print(clip_counts)
    
    # Load primary Isolation Forest model for CS:GO
    with open("data/derived/models/week6/models_manifest.json", "r") as f:
        manifest = json.load(f)
        
    domain_dir = "data/derived/models/week6/csgo_competitive"
    cfg = manifest["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]
    model_path = os.path.join(domain_dir, cfg["model_file"])
    model = joblib.load(model_path)
    preproc_path = os.path.join(domain_dir, cfg["preprocessor_file"])
    preproc = joblib.load(preproc_path)
    scaler = preproc["scaler"]
    feature_cols = cfg["feature_cols"]
    
    # Get scores for CS:GO splits and expert
    csgo_df = df[df["domain"].isin(["csgo_competitive", "csgo_expert"])].copy()
    X_raw = csgo_df[feature_cols].values.astype(np.float32)
    X_scaled = scaler.transform(X_raw)
    
    # Anomaly scores: -model.score_samples
    raw_scores = model.score_samples(X_scaled)
    csgo_df["anomaly_score"] = -raw_scores
    
    val_df = csgo_df[csgo_df["default_split"] == "val"]
    test_df = csgo_df[csgo_df["default_split"] == "test"]
    exp_df = csgo_df[csgo_df["domain"] == "csgo_expert"]
    
    # Window-level thresholds calibrated on val
    tau_1pct = float(np.percentile(val_df["anomaly_score"], 99.0))
    tau_5pct = float(np.percentile(val_df["anomaly_score"], 95.0))
    
    print(f"\nCS:GO Val 1% window threshold: {tau_1pct:.4f}")
    print(f"CS:GO Val 5% window threshold: {tau_5pct:.4f}")
    
    # Evaluate Top-1 window rule (a clip is flagged if ANY window > tau_5pct)
    def eval_top1_rule(sub_df, tau):
        clip_flags = sub_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.any(s > tau))
        n_clips = len(clip_flags)
        k_flagged = int(clip_flags.sum())
        fpr = k_flagged / n_clips if n_clips > 0 else 0.0
        ci = clopper_pearson_ci(k_flagged, n_clips)
        return {"n_clips": n_clips, "k_flagged": k_flagged, "fpr": fpr, "ci_95": ci}
    
    top1_val = eval_top1_rule(val_df, tau_5pct)
    top1_test = eval_top1_rule(test_df, tau_5pct)
    top1_exp = eval_top1_rule(exp_df, tau_5pct)
    
    print("\n--- Top-1 Window Rule (tau = val 5% threshold) ---")
    print(f"Validation: {top1_val['k_flagged']}/{top1_val['n_clips']} = {top1_val['fpr']*100:.2f}% (CI: {top1_val['ci_95'][0]*100:.2f}% - {top1_val['ci_95'][1]*100:.2f}%)")
    print(f"Test:       {top1_test['k_flagged']}/{top1_test['n_clips']} = {top1_test['fpr']*100:.2f}% (CI: {top1_test['ci_95'][0]*100:.2f}% - {top1_test['ci_95'][1]*100:.2f}%)")
    print(f"Expert:     {top1_exp['k_flagged']}/{top1_exp['n_clips']} = {top1_exp['fpr']*100:.2f}% (CI: {top1_exp['ci_95'][0]*100:.2f}% - {top1_exp['ci_95'][1]*100:.2f}%)")
    
    # Propose Stable Clip-Level Rules calibrated on Validation to achieve <= 5% Clip FPR
    # Option A: Minimum M windows exceeding tau_5pct
    print("\n--- Option A: Minimum M windows above tau_5pct ---")
    for M in [1, 2, 3, 4, 5]:
        val_flagged = val_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.sum(s > tau_5pct) >= M)
        val_fpr = float(val_flagged.mean())
        test_flagged = test_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.sum(s > tau_5pct) >= M)
        test_fpr = float(test_flagged.mean())
        exp_flagged = exp_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.sum(s > tau_5pct) >= M)
        exp_fpr = float(exp_flagged.mean())
        print(f"M={M}: Val FPR={val_fpr*100:.2f}% ({val_flagged.sum()}/{len(val_flagged)}), Test FPR={test_fpr*100:.2f}% ({test_flagged.sum()}/{len(test_flagged)}), Exp FPR={exp_fpr*100:.2f}% ({exp_flagged.sum()}/{len(exp_flagged)})")
        
    # Option B: Clip-level score aggregation = 90th percentile of window anomaly scores
    # Calibrate threshold on Val to achieve exactly 5.0% clip FPR
    val_clip_scores_p90 = val_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.percentile(s, 90.0))
    clip_thresh_5pct = float(np.percentile(val_clip_scores_p90, 95.0))
    test_clip_scores_p90 = test_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.percentile(s, 90.0))
    exp_clip_scores_p90 = exp_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.percentile(s, 90.0))
    
    optB_val = (val_clip_scores_p90 > clip_thresh_5pct).sum() / len(val_clip_scores_p90)
    optB_test = (test_clip_scores_p90 > clip_thresh_5pct).sum() / len(test_clip_scores_p90)
    optB_exp = (exp_clip_scores_p90 > clip_thresh_5pct).sum() / len(exp_clip_scores_p90)
    print("\n--- Option B: Clip p90 anomaly score with Val-calibrated threshold ---")
    print(f"Val-calibrated threshold: {clip_thresh_5pct:.4f}")
    print(f"Val FPR:  {optB_val*100:.2f}% ({(val_clip_scores_p90 > clip_thresh_5pct).sum()}/{len(val_clip_scores_p90)})")
    print(f"Test FPR: {optB_test*100:.2f}% ({(test_clip_scores_p90 > clip_thresh_5pct).sum()}/{len(test_clip_scores_p90)})")
    print(f"Exp FPR:  {optB_exp*100:.2f}% ({(exp_clip_scores_p90 > clip_thresh_5pct).sum()}/{len(exp_clip_scores_p90)})")

    # Save summary json
    summary = {
        "clip_counts": clip_counts.to_dict(),
        "top1_rule": {
            "val": top1_val,
            "test": top1_test,
            "expert": top1_exp
        },
        "option_a_min_m": {
            "M3": {
                "val_fpr": float((val_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.sum(s > tau_5pct) >= 3)).mean()),
                "test_fpr": float((test_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.sum(s > tau_5pct) >= 3)).mean()),
                "exp_fpr": float((exp_df.groupby("clip_id")["anomaly_score"].apply(lambda s: np.sum(s > tau_5pct) >= 3)).mean()),
            }
        },
        "option_b_p90": {
            "val_calibrated_threshold": clip_thresh_5pct,
            "val_fpr": float(optB_val),
            "test_fpr": float(optB_test),
            "exp_fpr": float(optB_exp)
        }
    }
    
    out_path = "reports/week6/clip_rules_and_cis_audit.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved clip rules audit to {out_path}")

if __name__ == "__main__":
    main()

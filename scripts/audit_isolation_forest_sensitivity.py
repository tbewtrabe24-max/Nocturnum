"""
Audit Isolation Forest sensitivity on CS:GO Expert vs Clean Validation.
1. Report IF anomaly score distribution (median, p25, p75, p95, p99) for expert vs clean val.
2. For expert windows, replace each feature in turn with clean-train median and report mean score change (delta score) to show which features drive IF behavior.
3. Determine whether IF is insensitive to acceleration/jerk features.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd

def main():
    manifest_path = "data/derived/models/week6/models_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        
    cfg = manifest["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]
    features = cfg["feature_cols"]
    model_path = os.path.join("data/derived/models/week6/csgo_competitive", cfg["model_file"])
    print(f"Loaded {len(features)} features from {manifest_path} for CS:GO Isolation Forest ({model_path}).")
    
    # Load dataset
    df = pd.read_parquet("data/derived/windows/windows_2s.parquet")
    csgo_val = df[(df["domain"] == "csgo_competitive") & (df["default_split"] == "val")].copy()
    csgo_train = df[(df["domain"] == "csgo_competitive") & (df["default_split"] == "train")].copy()
    csgo_expert = df[df["domain"] == "csgo_expert"].copy()
    
    # Load model
    model = joblib.load(model_path)
    
    X_train = csgo_train[features].values
    X_val = csgo_val[features].values
    X_expert = csgo_expert[features].values
    
    # Isolation forest anomaly score: in sklearn, score_samples returns opposite of anomaly score (higher = normal, lower = anomalous).
    # In Nocturnum, anomaly score is typically -score_samples(X) so higher = anomalous.
    val_scores = -model.score_samples(X_val)
    expert_scores = -model.score_samples(X_expert)
    
    def get_quantiles(arr):
        return {
            "count": int(len(arr)),
            "min": float(np.min(arr)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr))
        }
        
    val_dist = get_quantiles(val_scores)
    expert_dist = get_quantiles(expert_scores)
    
    # Train medians
    train_medians = np.median(X_train, axis=0)
    
    # Feature perturbation test on expert windows
    # Replace feature j with train_medians[j] and see change in score: delta = perturbed_score - base_score
    # A negative delta means that the original feature value made the score more anomalous.
    # A positive delta means that setting it to median made it more anomalous.
    base_expert_scores = expert_scores
    feature_impacts = []
    
    for j, feat_name in enumerate(features):
        X_perturbed = X_expert.copy()
        X_perturbed[:, j] = train_medians[j]
        perturbed_scores = -model.score_samples(X_perturbed)
        score_diff = perturbed_scores - base_expert_scores # if base is high and perturbed is lower, diff < 0 (i.e. feature was pushing anomaly up)
        
        feature_impacts.append({
            "feature": feat_name,
            "mean_score_diff": float(np.mean(score_diff)),
            "abs_mean_score_diff": float(np.mean(np.abs(score_diff))),
            "median_score_diff": float(np.median(score_diff)),
            "expert_mean": float(np.mean(X_expert[:, j])),
            "train_median": float(train_medians[j])
        })
        
    # Sort by absolute impact
    feature_impacts = sorted(feature_impacts, key=lambda x: x["abs_mean_score_diff"], reverse=True)
    
    results = {
        "val_score_dist": val_dist,
        "expert_score_dist": expert_dist,
        "feature_perturbation_impact": feature_impacts
    }
    
    out_path = "reports/week6/if_sensitivity_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved IF sensitivity audit to {out_path}")
    
    print("\nScore Distributions:")
    print("Val:", val_dist)
    print("Expert:", expert_dist)
    print("\nTop 10 Feature Impacts on Expert (Perturbation to Train Median):")
    for item in feature_impacts[:10]:
        print(f"  {item['feature']:<30}: abs_mean_diff = {item['abs_mean_score_diff']:.6f}, mean_diff = {item['mean_score_diff']:.6f}")

if __name__ == "__main__":
    main()

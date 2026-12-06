"""
Audit round-start windows across domains.
1. Report how many windows per domain start in the first 3s of a round/clip (window_start_s < 3.0).
2. Report what fraction of top-20 clean-test windows by anomaly score are in that period for each model in CS:GO (and across domains).
3. Do not exclude; provide exact counts as a decision point.
"""
import json
import joblib
import numpy as np
import pandas as pd

def main():
    df = pd.read_parquet("data/derived/windows/windows_2s.parquet")
    manifest_path = "data/derived/models/week6/models_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        
    domain_dir = "data/derived/models/week6/csgo_competitive"
    cfg = manifest["csgo_competitive"]["2s_without_zscores"]
    features = cfg["isolation_forest"]["feature_cols"]
    preproc = joblib.load(f"{domain_dir}/{cfg['isolation_forest']['preprocessor_file']}")
    scaler = preproc["scaler"]
    
    # Domain breakdown of windows starting in first 3s
    domain_counts = {}
    for dom in ["csgo_competitive", "csgo_expert", "valorant", "teapearce"]:
        sub = df[df["domain"] == dom]
        total_w = len(sub)
        early_w = int((sub["window_start_s"] < 3.0).sum())
        frac = early_w / total_w if total_w > 0 else 0.0
        domain_counts[dom] = {
            "total_windows": total_w,
            "early_windows_lt_3s": early_w,
            "early_fraction": float(frac)
        }
        
    # Top-20 clean-test windows by anomaly score for CS:GO models
    csgo_test = df[(df["domain"] == "csgo_competitive") & (df["default_split"] == "test")].copy()
    X_test_scaled = scaler.transform(csgo_test[features].values.astype(np.float32))
    
    models = {
        "isolation_forest": joblib.load(f"{domain_dir}/{cfg['isolation_forest']['model_file']}"),
        "elliptic_envelope": joblib.load(f"{domain_dir}/{cfg['elliptic_envelope']['model_file']}"),
        "one_class_svm": joblib.load(f"{domain_dir}/{cfg['one_class_svm']['model_file']}")
    }
    
    top20_results = {}
    for model_name, model in models.items():
        if model_name == "isolation_forest":
            scores = -model.score_samples(X_test_scaled)
        elif model_name == "elliptic_envelope":
            # Mahalanobis distance
            scores = model.mahalanobis(X_test_scaled)
        elif model_name == "one_class_svm":
            # negative decision function
            scores = -model.decision_function(X_test_scaled)
            
        csgo_test["score"] = scores
        top20 = csgo_test.sort_values(by="score", ascending=False).head(20)
        early_in_top20 = int((top20["window_start_s"] < 3.0).sum())
        top20_results[model_name] = {
            "top20_early_count": early_in_top20,
            "top20_early_fraction": float(early_in_top20 / 20.0),
            "top20_window_starts": [float(x) for x in top20["window_start_s"].tolist()[:5]]
        }
        
    results = {
        "domain_early_counts": domain_counts,
        "csgo_clean_test_top20_early_fraction": top20_results
    }
    
    out_path = "reports/week6/round_start_windows_audit.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved round-start windows audit to {out_path}")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()

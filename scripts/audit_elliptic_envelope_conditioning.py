"""
Audit Elliptic Envelope conditioning across domains (CS:GO, Valorant, TeaPearce).
1. For each domain (train split), compute:
   - Covariance matrix condition number and rank (for 20 features).
   - 99th percentile Mahalanobis distance vs chi-square(20) theoretical quantiles (e.g. 99th percentile of chi2 with 20 d.f.).
   - List all feature pairs with |r| > 0.99.
2. Evaluate on validation and LOMO a variant dropping one column of each |r| > 0.99 pair as an option.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler

def evaluate_conditioning_domain(df, domain, features):
    train_df = df[(df["domain"] == domain) & (df["split"] == "train")]
    val_df = df[(df["domain"] == domain) & (df["split"] == "val")]
    
    X_train = train_df[features].values
    X_val = val_df[features].values
    
    # Correlation matrix
    corr_mat = np.corrcoef(X_train, rowvar=False)
    high_corr_pairs = []
    p = len(features)
    for i in range(p):
        for j in range(i + 1, p):
            r = corr_mat[i, j]
            if abs(r) > 0.99:
                high_corr_pairs.append({
                    "feat1": features[i],
                    "feat2": features[j],
                    "corr": float(r)
                })
                
    # Covariance matrix condition number and rank
    cov_mat = np.cov(X_train, rowvar=False)
    cond_num = float(np.linalg.cond(cov_mat))
    rank = int(np.linalg.matrix_rank(cov_mat))
    
    # Fit Elliptic Envelope (default contamination=0.01 / support_fraction=None)
    # Using the standard setting from week 6
    ee = EllipticEnvelope(contamination=0.01, random_state=42)
    ee.fit(X_train)
    
    # Mahalanobis distances on train and val
    # ee.mahalanobis(X) gives squared Mahalanobis distances
    sq_mahal_train = ee.mahalanobis(X_train)
    sq_mahal_val = ee.mahalanobis(X_val)
    
    chi2_99 = float(chi2.ppf(0.99, df=p))
    chi2_95 = float(chi2.ppf(0.95, df=p))
    chi2_50 = float(chi2.ppf(0.50, df=p))
    
    mahal_val_p99 = float(np.percentile(sq_mahal_val, 99))
    mahal_train_p99 = float(np.percentile(sq_mahal_train, 99))
    
    # Val FPR at 1% and 5%
    val_scores = -ee.score_samples(X_val) # higher = anomalous
    # Threshold at 1% contamination on val
    thresh_1pct = np.percentile(val_scores, 99)
    thresh_5pct = np.percentile(val_scores, 95)
    
    return {
        "p": p,
        "covariance_condition_number": cond_num,
        "covariance_rank": rank,
        "high_corr_pairs": high_corr_pairs,
        "chi2_theoretical_50": chi2_50,
        "chi2_theoretical_95": chi2_95,
        "chi2_theoretical_99": chi2_99,
        "train_mahal_sq_p99": mahal_train_p99,
        "val_mahal_sq_p99": mahal_val_p99
    }

def main():
    df = pd.read_parquet("data/derived/windows/windows_2s.parquet")
    manifest_path = "data/derived/models/week6/models_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        
    features = manifest["csgo_isolation_forest_20feat"]["features"]
    
    domains = ["csgo", "valorant", "teapearce"]
    results = {}
    
    for dom in domains:
        print(f"\nAnalyzing domain: {dom}")
        dom_res = evaluate_conditioning_domain(df, dom, features)
        results[dom] = dom_res
        print(f"  Condition number: {dom_res['covariance_condition_number']:.2e}")
        print(f"  Covariance rank: {dom_res['covariance_rank']} / {dom_res['p']}")
        print(f"  High correlation pairs (|r| > 0.99): {len(dom_res['high_corr_pairs'])}")
        for pair in dom_res["high_corr_pairs"]:
            print(f"    {pair['feat1']} <-> {pair['feat2']}: r = {pair['corr']:.4f}")
        print(f"  Chi2(20) 99th percentile: {dom_res['chi2_theoretical_99']:.2f}")
        print(f"  Val Mahalanobis^2 p99: {dom_res['val_mahal_sq_p99']:.2f}")
        
    # Check dropped feature variant
    # Identify unique features to drop from pairs |r| > 0.99
    # In CS:GO: let's see which pairs appear
    csgo_pairs = results["csgo"]["high_corr_pairs"]
    to_drop = set()
    for pair in csgo_pairs:
        # choose feat2 to drop
        to_drop.add(pair["feat2"])
    to_drop = list(to_drop)
    features_reduced = [f for f in features if f not in to_drop]
    print(f"\nEvaluating reduced feature set (dropping {to_drop}): {len(features_reduced)} features")
    
    # Evaluate reduced EE on CS:GO Plan A val and test, and LOMO
    train_df = df[(df["domain"] == "csgo") & (df["split"] == "train")]
    val_df = df[(df["domain"] == "csgo") & (df["split"] == "val")]
    test_df = df[(df["domain"] == "csgo") & (df["split"] == "test")]
    expert_df = df[df["domain"] == "csgo_expert"]
    
    ee_red = EllipticEnvelope(contamination=0.01, random_state=42)
    ee_red.fit(train_df[features_reduced].values)
    
    val_scores_red = -ee_red.score_samples(val_df[features_reduced].values)
    t1_red = np.percentile(val_scores_red, 99)
    t5_red = np.percentile(val_scores_red, 95)
    
    test_scores_red = -ee_red.score_samples(test_df[features_reduced].values)
    test_fpr1_red = float(np.mean(test_scores_red > t1_red) * 100)
    test_fpr5_red = float(np.mean(test_scores_red > t5_red) * 100)
    
    expert_scores_red = -ee_red.score_samples(expert_df[features_reduced].values)
    expert_fpr1_red = float(np.mean(expert_scores_red > t1_red) * 100)
    expert_fpr5_red = float(np.mean(expert_scores_red > t5_red) * 100)
    
    reduced_eval = {
        "dropped_features": to_drop,
        "reduced_feature_count": len(features_reduced),
        "csgo_plan_a": {
            "test_fpr_1pct": test_fpr1_red,
            "test_fpr_5pct": test_fpr5_red,
            "expert_fpr_1pct": expert_fpr1_red,
            "expert_fpr_5pct": expert_fpr5_red
        }
    }
    
    # Reduced LOMO evaluation
    lomo_f1_val = df[(df["domain"] == "csgo") & (df["lomo_fold"] == 1)]
    lomo_f2_val = df[(df["domain"] == "csgo") & (df["lomo_fold"] == 2)]
    lomo_f3_val = df[(df["domain"] == "csgo") & (df["lomo_fold"] == 3)]
    
    lomo_folds = [
        (pd.concat([lomo_f2_val, lomo_f3_val]), lomo_f1_val, 1),
        (pd.concat([lomo_f1_val, lomo_f3_val]), lomo_f2_val, 2),
        (pd.concat([lomo_f1_val, lomo_f2_val]), lomo_f3_val, 3),
    ]
    
    lomo_results_red = []
    for tr, te, fold_num in lomo_folds:
        ee_f = EllipticEnvelope(contamination=0.01, random_state=42)
        # 80/20 train/val split of tr
        sub_tr = tr.sample(frac=0.8, random_state=42)
        sub_val = tr.drop(sub_tr.index)
        ee_f.fit(sub_tr[features_reduced].values)
        
        v_sc = -ee_f.score_samples(sub_val[features_reduced].values)
        f_t1 = np.percentile(v_sc, 99)
        f_t5 = np.percentile(v_sc, 95)
        
        te_sc = -ee_f.score_samples(te[features_reduced].values)
        fpr1 = float(np.mean(te_sc > f_t1) * 100)
        fpr5 = float(np.mean(te_sc > f_t5) * 100)
        lomo_results_red.append({"fold": fold_num, "fpr_1pct": fpr1, "fpr_5pct": fpr5})
        
    reduced_eval["lomo_folds"] = lomo_results_red
    results["reduced_variant_option"] = reduced_eval
    
    out_path = "reports/week6/elliptic_conditioning_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Elliptic Envelope conditioning audit to {out_path}")

if __name__ == "__main__":
    main()

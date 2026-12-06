"""scripts/run_lomo_20feat_evaluation.py
Runs Leave-One-Match-Out (LOMO) Cross-Validation on CS:GO Competitive
strictly using the frozen 20-feature without_zscores feature set.
Applies a consistent documented architecture rule for Autoencoder across all folds.
Evaluates 3 seeds for Autoencoder.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from scripts.train_week6_oneclass import (
    MLPAutoencoder,
    compute_anomaly_scores,
    train_autoencoder,
    KINEMATIC_WITHOUT_ZSCORES,
    assert_no_cheat_path,
)
from scripts.eval_week6_clean_fp import evaluate_set

def run_lomo_20feat():
    clean_2s_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    assert_no_cheat_path(clean_2s_path)
    df_2s = pd.read_parquet(clean_2s_path)
    csgo_2s = df_2s[df_2s["domain"] == "csgo_competitive"].copy()

    folds = ["lomo_fold1", "lomo_fold2", "lomo_fold3"]
    cols = KINEMATIC_WITHOUT_ZSCORES
    assert len(cols) == 20

    results = {
        "feature_set": "2s_without_zscores",
        "feature_count": 20,
        "features": cols,
        "folds": {},
        "models": {},
    }

    # 1. Isolation Forest, Elliptic Envelope, One-Class SVM
    for m_type in ["isolation_forest", "elliptic_envelope", "one_class_svm"]:
        fold_res = []
        for f_name in folds:
            train_df = csgo_2s[csgo_2s[f_name] == "train"]
            val_df = csgo_2s[csgo_2s[f_name] == "val"]
            test_df = csgo_2s[csgo_2s[f_name] == "test"]

            scaler = StandardScaler()
            X_train = scaler.fit_transform(train_df[cols].values.astype(np.float32))
            X_val = scaler.transform(val_df[cols].values.astype(np.float32))
            X_test = scaler.transform(test_df[cols].values.astype(np.float32))

            if m_type == "isolation_forest":
                m = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
                m.fit(X_train)
            elif m_type == "elliptic_envelope":
                m = EllipticEnvelope(contamination=0.05, random_state=42)
                m.fit(X_train)
            elif m_type == "one_class_svm":
                m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
                m.fit(X_train)

            val_scores = compute_anomaly_scores(m_type, m, X_val)
            t1 = float(np.percentile(val_scores, 99.0))
            t5 = float(np.percentile(val_scores, 95.0))

            res = evaluate_set(m_type, m, X_test, t1, t5)
            res.pop("scores")
            res["val_threshold_1pct"] = t1
            res["val_threshold_5pct"] = t5
            fold_res.append(res)

        fpr1_vals = [r["fpr_1pct"] for r in fold_res]
        fpr5_vals = [r["fpr_5pct"] for r in fold_res]

        results["models"][m_type] = {
            "folds": {folds[i]: fold_res[i] for i in range(3)},
            "mean_fpr_1pct": float(np.mean(fpr1_vals)),
            "min_fpr_1pct": float(np.min(fpr1_vals)),
            "max_fpr_1pct": float(np.max(fpr1_vals)),
            "mean_fpr_5pct": float(np.mean(fpr5_vals)),
            "min_fpr_5pct": float(np.min(fpr5_vals)),
            "max_fpr_5pct": float(np.max(fpr5_vals)),
        }

    # 2. Feature Autoencoder across 3 seeds with documented architecture rule:
    # Rule: Fixed architecture matching frozen configuration (hidden_dim=32, latent_dim=16) across all folds.
    ae_seeds = [42, 101, 777]
    ae_results_by_seed = {}

    for s in ae_seeds:
        fold_res_ae = []
        for f_name in folds:
            train_df = csgo_2s[csgo_2s[f_name] == "train"]
            val_df = csgo_2s[csgo_2s[f_name] == "val"]
            test_df = csgo_2s[csgo_2s[f_name] == "test"]

            scaler = StandardScaler()
            X_train = scaler.fit_transform(train_df[cols].values.astype(np.float32))
            X_val = scaler.transform(val_df[cols].values.astype(np.float32))
            X_test = scaler.transform(test_df[cols].values.astype(np.float32))

            m, val_loss = train_autoencoder(X_train, X_val, hidden_dim=32, latent_dim=16, seed=s)
            val_scores = compute_anomaly_scores("autoencoder", m, X_val)
            t1 = float(np.percentile(val_scores, 99.0))
            t5 = float(np.percentile(val_scores, 95.0))

            res = evaluate_set("autoencoder", m, X_test, t1, t5)
            res.pop("scores")
            res["val_loss"] = val_loss
            res["val_threshold_1pct"] = t1
            res["val_threshold_5pct"] = t5
            fold_res_ae.append(res)

        fpr1_vals = [r["fpr_1pct"] for r in fold_res_ae]
        fpr5_vals = [r["fpr_5pct"] for r in fold_res_ae]

        ae_results_by_seed[str(s)] = {
            "folds": {folds[i]: fold_res_ae[i] for i in range(3)},
            "mean_fpr_1pct": float(np.mean(fpr1_vals)),
            "min_fpr_1pct": float(np.min(fpr1_vals)),
            "max_fpr_1pct": float(np.max(fpr1_vals)),
            "mean_fpr_5pct": float(np.mean(fpr5_vals)),
            "min_fpr_5pct": float(np.min(fpr5_vals)),
            "max_fpr_5pct": float(np.max(fpr5_vals)),
        }

    results["models"]["autoencoder_architecture_rule"] = "Fixed hidden_dim=32, latent_dim=16 (frozen candidate config) across all folds."
    results["models"]["autoencoder_seeds"] = ae_results_by_seed

    # Overall autoencoder summary across seeds
    all_ae_fpr1 = [ae_results_by_seed[str(s)]["mean_fpr_1pct"] for s in ae_seeds]
    all_ae_fpr5 = [ae_results_by_seed[str(s)]["mean_fpr_5pct"] for s in ae_seeds]
    results["models"]["autoencoder"] = {
        "mean_fpr_1pct_across_seeds": float(np.mean(all_ae_fpr1)),
        "range_fpr_1pct_across_seeds": [float(np.min(all_ae_fpr1)), float(np.max(all_ae_fpr1))],
        "mean_fpr_5pct_across_seeds": float(np.mean(all_ae_fpr5)),
        "range_fpr_5pct_across_seeds": [float(np.min(all_ae_fpr5)), float(np.max(all_ae_fpr5))],
    }

    out_p = repo_root / "reports" / "week6" / "lomo_20feat_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"LOMO 20-feature evaluation completed and saved to {out_p}")
    return results

if __name__ == "__main__":
    run_lomo_20feat()

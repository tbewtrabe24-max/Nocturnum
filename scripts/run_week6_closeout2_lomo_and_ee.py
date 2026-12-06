"""scripts/run_week6_closeout2_lomo_and_ee.py
1. Enriches models_manifest.json with exact feature_cols, config_key, and SHA-256 hashes
   from the existing saved artifacts (no retraining of saved models or threshold changes).
2. Verifies CS:GO Elliptic Envelope 20-feat vs 24-feat flagged window index overlap and
   computes 20-feat scores on the old 6 outlier windows for complete old-vs-new reporting.
3. Runs CS:GO Leave-One-Match-Out (LOMO) cross-validation with the 20-feature without_zscores
   set for all 4 model families using the identical architecture-selection rule for the
   autoencoder in every fold, across 3 seeds (42, 101, 2024).
4. Audits Elliptic Envelope conditioning per domain (condition number, rank, 99th-percentile
   Mahalanobis D^2 vs chi-square(20), |r| > 0.99 pairs) and evaluates a de-collinearized
   variant on validation and CS:GO LOMO only.
Strictly clean data only (enforced via assert_no_cheat_path).
"""

from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from scripts.train_week6_oneclass import (
    KINEMATIC_WITHOUT_ZSCORES,
    MLPAutoencoder,
    assert_no_cheat_path,
    compute_anomaly_scores,
)
from scripts.eval_week6_clean_fp import (
    evaluate_set,
    load_model_and_preprocessor,
    transform_data,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def train_autoencoder_seeded(
    X_train: np.ndarray,
    X_val: np.ndarray,
    hidden_dim: int,
    latent_dim: int,
    seed: int = 42,
):
    """Train MLPAutoencoder with deterministic CPU/GPU generator seeding."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = X_train.shape[1]
    model = MLPAutoencoder(in_dim, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_tensor = torch.tensor(X_train, dtype=torch.float32)
    val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=64,
        shuffle=True,
        generator=gen,
    )

    best_val_loss = float("inf")
    best_state = None
    patience = 8
    patience_counter = 0

    model.train()
    for _ in range(60):
        for batch in train_loader:
            x_b = batch[0].to(device)
            optimizer.zero_grad()
            out = model(x_b)
            loss = criterion(out, x_b)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(val_tensor)
            val_loss = criterion(val_out, val_tensor).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
        model.train()

    model.load_state_dict(best_state)
    model.eval()
    return model, float(best_val_loss)


def enrich_manifest_and_check_overlap(df_2s: pd.DataFrame, models_dir: Path) -> dict:
    manifest_path = models_dir / "models_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    for dom, cfgs in manifest.items():
        dom_dir = models_dir / dom
        for cfg_key, models in cfgs.items():
            preproc_path = dom_dir / f"preprocessor_{cfg_key}.joblib"
            preproc_sha = sha256_file(preproc_path)
            bundle = joblib.load(preproc_path)
            feat_cols = list(bundle["feature_cols"])
            feat_cfg = str(bundle["feature_config"])
            win_dur = str(bundle["window_duration"])

            for m_type, m_info in models.items():
                fname = m_info.get("model_file") or m_info.get("weights_file")
                m_path = dom_dir / fname
                m_info["config_key"] = cfg_key
                m_info["window_duration"] = win_dur
                m_info["feature_config"] = feat_cfg
                m_info["feature_count"] = len(feat_cols)
                m_info["feature_cols"] = feat_cols
                m_info["file_sha256"] = sha256_file(m_path)
                m_info["preprocessor_file"] = preproc_path.name
                m_info["preprocessor_sha256"] = preproc_sha

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Check exact flagged-window overlap for CS:GO Elliptic Envelope (20-feat vs 24-feat)
    csgo_test = df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "test")].copy().reset_index(drop=True)
    ee24, p24 = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_kinematics_only", "elliptic_envelope", input_dim=24)
    ee20, p20 = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_without_zscores", "elliptic_envelope", input_dim=20)

    s24 = compute_anomaly_scores("elliptic_envelope", ee24, transform_data(csgo_test, p24))
    s20 = compute_anomaly_scores("elliptic_envelope", ee20, transform_data(csgo_test, p20))

    t1_24 = manifest["csgo_competitive"]["2s_kinematics_only"]["elliptic_envelope"]["thresholds"]["1pct"]
    t5_24 = manifest["csgo_competitive"]["2s_kinematics_only"]["elliptic_envelope"]["thresholds"]["5pct"]
    t1_20 = manifest["csgo_competitive"]["2s_without_zscores"]["elliptic_envelope"]["thresholds"]["1pct"]
    t5_20 = manifest["csgo_competitive"]["2s_without_zscores"]["elliptic_envelope"]["thresholds"]["5pct"]

    idx1_24 = set(np.where(s24 > t1_24)[0].tolist())
    idx1_20 = set(np.where(s20 > t1_20)[0].tolist())
    idx5_24 = set(np.where(s24 > t5_24)[0].tolist())
    idx5_20 = set(np.where(s20 > t5_20)[0].tolist())

    # Also score the exact 6 old outlier windows under both 24-feat and 20-feat Isolation Forest
    iso24, ip24 = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_kinematics_only", "isolation_forest", input_dim=24)
    iso20, ip20 = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_without_zscores", "isolation_forest", input_dim=20)

    csgo_test["if24"] = compute_anomaly_scores("isolation_forest", iso24, transform_data(csgo_test, ip24))
    csgo_test["if20"] = compute_anomaly_scores("isolation_forest", iso20, transform_data(csgo_test, ip20))

    exp_df = df_2s[df_2s["domain"] == "csgo_expert"].copy().reset_index(drop=True)
    exp_df["if24"] = compute_anomaly_scores("isolation_forest", iso24, transform_data(exp_df, ip24))
    exp_df["if20"] = compute_anomaly_scores("isolation_forest", iso20, transform_data(exp_df, ip20))

    old_windows_check = []
    for set_name, sub_df, stem, w_start in [
        ("clean_test", csgo_test, "g151-n-20220402174753329929803_de_dust2_round11_t_tick_73011_81014_player_76561199050197969", 42.031),
        ("clean_test", csgo_test, "g151-n-20220402174753329929803_de_dust2_round4_t_tick_23746_28669_player_76561198351739380", 0.031),
        ("clean_test", csgo_test, "g151-n-20220402174753329929803_de_dust2_round4_t_tick_23746_28669_player_76561198351739380", 6.031),
        ("clean_test", csgo_test, "g151-n-20220402174753329929803_de_dust2_round1_t_tick_1158_8928_player_76561198351739380", 9.031),
        ("csgo_expert", exp_df, "expert_1654838173", 79.031),
        ("csgo_expert", exp_df, "expert_1654838173", 80.031),
        ("csgo_expert", exp_df, "expert_1654837692", 37.031),
        ("csgo_expert", exp_df, "expert_1654767635", 9.031),
    ]:
        matched = sub_df[(sub_df["source_stem"] == stem) & (np.isclose(sub_df["window_start_s"], w_start, atol=0.05))]
        if len(matched) == 1:
            r = matched.iloc[0]
            rank24 = int((sub_df["if24"] > r["if24"]).sum() + 1)
            rank20 = int((sub_df["if20"] > r["if20"]).sum() + 1)
            old_windows_check.append({
                "set": set_name,
                "source_stem": stem,
                "window_start_s": float(r["window_start_s"]),
                "score_24feat": round(float(r["if24"]), 4),
                "rank_24feat": rank24,
                "score_20feat": round(float(r["if20"]), 4),
                "rank_20feat": rank20,
            })

    return {
        "csgo_ee_20_vs_24_check": {
            "exact_pearson_r": float(np.corrcoef(s24, s20)[0, 1]),
            "exact_spearman_rho": float(pd.Series(s24).corr(pd.Series(s20), method="spearman")),
            "max_abs_score_diff": float(np.max(np.abs(s24 - s20))),
            "flagged_1pct_count_24": len(idx1_24),
            "flagged_1pct_count_20": len(idx1_20),
            "flagged_1pct_shared_indices": len(idx1_24 & idx1_20),
            "flagged_1pct_only_24": sorted(list(idx1_24 - idx1_20)),
            "flagged_1pct_only_20": sorted(list(idx1_20 - idx1_24)),
            "flagged_5pct_count_24": len(idx5_24),
            "flagged_5pct_count_20": len(idx5_20),
            "flagged_5pct_shared_indices": len(idx5_24 & idx5_20),
            "flagged_5pct_only_24": sorted(list(idx5_24 - idx5_20)),
            "flagged_5pct_only_20": sorted(list(idx5_20 - idx5_24)),
            "ee24_sha256": manifest["csgo_competitive"]["2s_kinematics_only"]["elliptic_envelope"]["file_sha256"],
            "ee20_sha256": manifest["csgo_competitive"]["2s_without_zscores"]["elliptic_envelope"]["file_sha256"],
        },
        "outlier_windows_24_vs_20_comparison": old_windows_check,
    }


def run_lomo_20feat(df_2s: pd.DataFrame) -> dict:
    csgo_2s = df_2s[df_2s["domain"] == "csgo_competitive"].copy()
    folds = ["lomo_fold1", "lomo_fold2", "lomo_fold3"]
    cols = KINEMATIC_WITHOUT_ZSCORES

    lomo_res = {
        "feature_set": "2s_without_zscores",
        "feature_count": len(cols),
        "models": {},
        "autoencoder_3seed_detail": {},
    }

    for m_type in ["isolation_forest", "elliptic_envelope", "one_class_svm"]:
        fold_dict = {}
        for f_name in folds:
            tr = csgo_2s[csgo_2s[f_name] == "train"]
            va = csgo_2s[csgo_2s[f_name] == "val"]
            te = csgo_2s[csgo_2s[f_name] == "test"]

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(tr[cols].values.astype(np.float32))
            X_va = scaler.transform(va[cols].values.astype(np.float32))
            X_te = scaler.transform(te[cols].values.astype(np.float32))

            if m_type == "isolation_forest":
                m = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
            elif m_type == "elliptic_envelope":
                m = EllipticEnvelope(contamination=0.05, random_state=42)
            elif m_type == "one_class_svm":
                m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
            m.fit(X_tr)

            va_scores = compute_anomaly_scores(m_type, m, X_va)
            t1 = float(np.percentile(va_scores, 99.0))
            t5 = float(np.percentile(va_scores, 95.0))
            res = evaluate_set(m_type, m, X_te, t1, t5)
            res.pop("scores")
            res["threshold_1pct"] = round(t1, 4)
            res["threshold_5pct"] = round(t5, 4)
            fold_dict[f_name] = res

        f1s = [fold_dict[f]["fpr_1pct"] for f in folds]
        f5s = [fold_dict[f]["fpr_5pct"] for f in folds]
        lomo_res["models"][m_type] = {
            "folds": fold_dict,
            "mean_fpr_1pct": float(np.mean(f1s)),
            "min_fpr_1pct": float(np.min(f1s)),
            "max_fpr_1pct": float(np.max(f1s)),
            "mean_fpr_5pct": float(np.mean(f5s)),
            "min_fpr_5pct": float(np.min(f5s)),
            "max_fpr_5pct": float(np.max(f5s)),
        }

    # Autoencoder: identical architecture selection rule in every fold (compare 16/8 vs 32/16 on fold val MSE), run 3 seeds
    seeds = [42, 101, 2024]
    seed_summaries = {}
    for s in seeds:
        fold_dict = {}
        for f_name in folds:
            tr = csgo_2s[csgo_2s[f_name] == "train"]
            va = csgo_2s[csgo_2s[f_name] == "val"]
            te = csgo_2s[csgo_2s[f_name] == "test"]

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(tr[cols].values.astype(np.float32))
            X_va = scaler.transform(va[cols].values.astype(np.float32))
            X_te = scaler.transform(te[cols].values.astype(np.float32))

            ae1, loss1 = train_autoencoder_seeded(X_tr, X_va, hidden_dim=16, latent_dim=8, seed=s)
            ae2, loss2 = train_autoencoder_seeded(X_tr, X_va, hidden_dim=32, latent_dim=16, seed=s)
            if loss1 <= loss2:
                best_ae, arch = ae1, "16/8"
                best_loss = loss1
            else:
                best_ae, arch = ae2, "32/16"
                best_loss = loss2

            va_scores = compute_anomaly_scores("autoencoder", best_ae, X_va)
            t1 = float(np.percentile(va_scores, 99.0))
            t5 = float(np.percentile(va_scores, 95.0))
            res = evaluate_set("autoencoder", best_ae, X_te, t1, t5)
            res.pop("scores")
            res["chosen_arch"] = arch
            res["val_mse_16_8"] = round(loss1, 5)
            res["val_mse_32_16"] = round(loss2, 5)
            res["chosen_val_mse"] = round(best_loss, 5)
            res["threshold_1pct"] = round(t1, 4)
            res["threshold_5pct"] = round(t5, 4)
            fold_dict[f_name] = res

        f1s = [fold_dict[f]["fpr_1pct"] for f in folds]
        f5s = [fold_dict[f]["fpr_5pct"] for f in folds]
        seed_summaries[f"seed_{s}"] = {
            "seed": s,
            "folds": fold_dict,
            "mean_fpr_1pct": float(np.mean(f1s)),
            "min_fpr_1pct": float(np.min(f1s)),
            "max_fpr_1pct": float(np.max(f1s)),
            "mean_fpr_5pct": float(np.mean(f5s)),
            "min_fpr_5pct": float(np.min(f5s)),
            "max_fpr_5pct": float(np.max(f5s)),
        }

    lomo_res["autoencoder_3seed_detail"] = seed_summaries
    lomo_res["models"]["autoencoder"] = seed_summaries["seed_42"]
    return lomo_res


def run_elliptic_envelope_conditioning(df_2s: pd.DataFrame, models_dir: Path) -> dict:
    cols_20 = KINEMATIC_WITHOUT_ZSCORES
    chi2_20_p99 = float(chi2.ppf(0.99, df=20))
    chi2_20_p95 = float(chi2.ppf(0.95, df=20))

    ee_audit = {
        "chi2_df20_p99": round(chi2_20_p99, 4),
        "chi2_df20_p95": round(chi2_20_p95, 4),
        "domains_20feat": {},
        "decollinearized_variant": {},
    }

    all_high_corr_dropped = set()
    domain_high_corr = {}

    for dom in ["csgo_competitive", "valorant", "teapearce"]:
        dom_df = df_2s[df_2s["domain"] == dom]
        tr = dom_df[dom_df["default_split"] == "train"]
        va = dom_df[dom_df["default_split"] == "val"]

        ee, preproc = load_model_and_preprocessor(models_dir / dom, "2s_without_zscores", "elliptic_envelope", input_dim=20)
        X_tr = transform_data(tr, preproc)
        X_va = transform_data(va, preproc)

        emp_cov = np.cov(X_tr, rowvar=False)
        mcd_cov = ee.covariance_

        emp_eigs = np.linalg.eigvalsh(emp_cov)
        mcd_eigs = np.linalg.eigvalsh(mcd_cov)

        emp_cond = float(np.linalg.cond(emp_cov))
        mcd_cond = float(np.linalg.cond(mcd_cov))
        emp_rank = int(np.linalg.matrix_rank(emp_cov))
        mcd_rank = int(np.linalg.matrix_rank(mcd_cov))

        d2_tr = ee.mahalanobis(X_tr)
        d2_va = ee.mahalanobis(X_va)

        # Find all |r| > 0.99 pairs in clean train (20-feature set)
        corr_df = pd.DataFrame(X_tr, columns=cols_20).corr().abs()
        pairs_gt_099 = []
        for i in range(len(cols_20)):
            for j in range(i + 1, len(cols_20)):
                r_val = float(corr_df.iloc[i, j])
                if r_val > 0.99:
                    pairs_gt_099.append({
                        "feature_a": cols_20[i],
                        "feature_b": cols_20[j],
                        "abs_r": round(r_val, 8),
                    })
        domain_high_corr[dom] = pairs_gt_099
        for p in pairs_gt_099:
            # Drop the first column if it's norm_mag_* (redundant with nominal_ang_speed_*), else feature_b
            if p["feature_a"].startswith("norm_mag_") and p["feature_b"].startswith("nominal_ang_speed_"):
                all_high_corr_dropped.add(p["feature_a"])
            else:
                all_high_corr_dropped.add(p["feature_b"])

        ee_audit["domains_20feat"][dom] = {
            "n_train": len(tr),
            "n_val": len(va),
            "empirical_cov_rank": emp_rank,
            "empirical_cov_cond": emp_cond,
            "empirical_min_eig": float(emp_eigs[0]),
            "mcd_cov_rank": mcd_rank,
            "mcd_cov_cond": mcd_cond,
            "mcd_min_eig": float(mcd_eigs[0]),
            "train_d2_p95": round(float(np.percentile(d2_tr, 95.0)), 4),
            "train_d2_p99": round(float(np.percentile(d2_tr, 99.0)), 4),
            "val_d2_p95": round(float(np.percentile(d2_va, 95.0)), 4),
            "val_d2_p99": round(float(np.percentile(d2_va, 99.0)), 4),
            "val_d2_p99_over_chi2_p99_ratio": round(float(np.percentile(d2_va, 99.0) / chi2_20_p99), 2),
            "pairs_abs_r_gt_099": pairs_gt_099,
        }

    # Evaluate de-collinearized variant on VALIDATION and CS:GO LOMO ONLY (never default test or expert!)
    # Per-domain and union dropped sets: check if union == per-domain
    dropped_cols = sorted(list(all_high_corr_dropped))
    kept_cols = [c for c in cols_20 if c not in dropped_cols]
    df_k = len(kept_cols)
    chi2_k_p99 = float(chi2.ppf(0.99, df=df_k))
    chi2_k_p95 = float(chi2.ppf(0.95, df=df_k))

    variant_domains = {}
    for dom in ["csgo_competitive", "valorant", "teapearce"]:
        dom_df = df_2s[df_2s["domain"] == dom]
        tr = dom_df[dom_df["default_split"] == "train"]
        va = dom_df[dom_df["default_split"] == "val"]

        # Also check domain-specific drop list in case a domain had an extra |r|>0.99 pair
        dom_drop = set()
        for p in domain_high_corr[dom]:
            if p["feature_a"].startswith("norm_mag_") and p["feature_b"].startswith("nominal_ang_speed_"):
                dom_drop.add(p["feature_a"])
            else:
                dom_drop.add(p["feature_b"])
        dom_kept = [c for c in cols_20 if c not in dom_drop]
        dom_chi2_p99 = float(chi2.ppf(0.99, df=len(dom_kept)))

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr[dom_kept].values.astype(np.float32))
        X_va = scaler.transform(va[dom_kept].values.astype(np.float32))

        ee_v = EllipticEnvelope(contamination=0.05, random_state=42)
        ee_v.fit(X_tr)

        emp_cov_v = np.cov(X_tr, rowvar=False)
        mcd_cov_v = ee_v.covariance_
        d2_tr_v = ee_v.mahalanobis(X_tr)
        d2_va_v = ee_v.mahalanobis(X_va)

        t1_v = float(np.percentile(d2_va_v, 99.0))
        t5_v = float(np.percentile(d2_va_v, 95.0))

        variant_domains[dom] = {
            "dropped_features": sorted(list(dom_drop)),
            "kept_feature_count": len(dom_kept),
            "kept_features": dom_kept,
            "chi2_p99": round(dom_chi2_p99, 4),
            "empirical_cov_rank": int(np.linalg.matrix_rank(emp_cov_v)),
            "empirical_cov_cond": round(float(np.linalg.cond(emp_cov_v)), 4),
            "mcd_cov_rank": int(np.linalg.matrix_rank(mcd_cov_v)),
            "mcd_cov_cond": round(float(np.linalg.cond(mcd_cov_v)), 4),
            "train_d2_p99": round(float(np.percentile(d2_tr_v, 99.0)), 4),
            "val_d2_p95": round(t5_v, 4),
            "val_d2_p99": round(t1_v, 4),
            "val_d2_p99_over_chi2_p99_ratio": round(float(t1_v / dom_chi2_p99), 2),
            "val_fpr_1pct": round(float(np.mean(d2_va_v > t1_v)), 4),
            "val_fpr_5pct": round(float(np.mean(d2_va_v > t5_v)), 4),
        }

    # CS:GO LOMO for the de-collinearized Elliptic Envelope variant
    csgo_2s = df_2s[df_2s["domain"] == "csgo_competitive"].copy()
    csgo_kept = variant_domains["csgo_competitive"]["kept_features"]
    lomo_folds = {}
    for f_name in ["lomo_fold1", "lomo_fold2", "lomo_fold3"]:
        # NOTE: In LOMO Fold 1, test == M3 (same as Plan A test). Wait!
        # Let's check the prompt: "evaluate, on validation and LOMO only, a variant that drops one column of each |r| > 0.99 pair"
        tr = csgo_2s[csgo_2s[f_name] == "train"]
        va = csgo_2s[csgo_2s[f_name] == "val"]
        te = csgo_2s[csgo_2s[f_name] == "test"]

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr[csgo_kept].values.astype(np.float32))
        X_va = scaler.transform(va[csgo_kept].values.astype(np.float32))
        X_te = scaler.transform(te[csgo_kept].values.astype(np.float32))

        ee_f = EllipticEnvelope(contamination=0.05, random_state=42)
        ee_f.fit(X_tr)
        va_s = ee_f.mahalanobis(X_va)
        t1 = float(np.percentile(va_s, 99.0))
        t5 = float(np.percentile(va_s, 95.0))
        te_s = ee_f.mahalanobis(X_te)

        lomo_folds[f_name] = {
            "n_test": len(te),
            "mcd_cov_cond": round(float(np.linalg.cond(ee_f.covariance_)), 2),
            "val_d2_p99": round(t1, 2),
            "fpr_1pct": float(np.mean(te_s > t1)),
            "flagged_1pct": int(np.sum(te_s > t1)),
            "fpr_5pct": float(np.mean(te_s > t5)),
            "flagged_5pct": int(np.sum(te_s > t5)),
        }

    f1_vals = [lomo_folds[f]["fpr_1pct"] for f in lomo_folds]
    f5_vals = [lomo_folds[f]["fpr_5pct"] for f in lomo_folds]
    ee_audit["decollinearized_variant"] = {
        "union_dropped_features": dropped_cols,
        "domains_validation_only": variant_domains,
        "csgo_lomo": {
            "folds": lomo_folds,
            "mean_fpr_1pct": float(np.mean(f1_vals)),
            "min_fpr_1pct": float(np.min(f1_vals)),
            "max_fpr_1pct": float(np.max(f1_vals)),
            "mean_fpr_5pct": float(np.mean(f5_vals)),
            "min_fpr_5pct": float(np.min(f5_vals)),
            "max_fpr_5pct": float(np.max(f5_vals)),
        },
    }
    return ee_audit


def main():
    clean_2s_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    assert_no_cheat_path(clean_2s_path)
    df_2s = pd.read_parquet(clean_2s_path)
    models_dir = repo_root / "data" / "derived" / "models" / "week6"

    print("1. Enriching manifest and checking EE / outlier overlap...")
    overlap_info = enrich_manifest_and_check_overlap(df_2s, models_dir)

    print("2. Running 20-feature LOMO (including 3-seed Autoencoder)...")
    lomo_20 = run_lomo_20feat(df_2s)

    print("3. Running Elliptic Envelope conditioning audit...")
    ee_cond = run_elliptic_envelope_conditioning(df_2s, models_dir)

    out_path = repo_root / "reports" / "week6" / "closeout2_lomo_and_ee_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "overlap_and_outlier_check": overlap_info,
                "lomo_20feat": lomo_20,
                "elliptic_envelope_conditioning": ee_cond,
            },
            f,
            indent=2,
        )
    print(f"Saved LOMO + EE audit to {out_path}")


if __name__ == "__main__":
    main()

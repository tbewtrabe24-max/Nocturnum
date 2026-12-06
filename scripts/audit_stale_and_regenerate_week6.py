"""scripts/audit_stale_and_regenerate_week6.py
Audits model provenance, hashes, and feature sets.
Computes 20-feat vs 24-feat score correlations on clean test and csgo_expert.
Regenerates expert evaluation, Cohen's d table, autoencoder reconstruction error,
and outlier inspection under the primary 20-feature without_zscores models.
Strictly read-only on models and data; clean data only.
"""

from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
import torch

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from nocturnum.features import MODEL_INPUT_KINEMATIC_FEATURES
from scripts.train_week6_oneclass import (
    MLPAutoencoder,
    compute_anomaly_scores,
    KINEMATIC_WITHOUT_ZSCORES,
    assert_no_cheat_path,
)
from scripts.eval_week6_clean_fp import (
    load_model_and_preprocessor,
    transform_data,
    evaluate_set,
    compute_clip_level_false_alarms,
    extract_contact_sheet,
)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def run_audit():
    clean_2s_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    clean_4s_path = repo_root / "data" / "derived" / "windows" / "windows_4s.parquet"
    assert_no_cheat_path(clean_2s_path)
    assert_no_cheat_path(clean_4s_path)

    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    inspection_dir = repo_root / "reports" / "week6" / "inspection"
    inspection_dir.mkdir(parents=True, exist_ok=True)

    df_2s = pd.read_parquet(clean_2s_path)
    df_4s = pd.read_parquet(clean_4s_path)

    # 1. Model inventory & hashes
    model_inventory = []
    for p_path in sorted(models_dir.rglob("preprocessor_*.joblib")):
        bundle = joblib.load(p_path)
        dom = p_path.parent.name
        cfg_key = p_path.stem.replace("preprocessor_", "")
        cols = bundle["feature_cols"]
        feat_cfg = bundle["feature_config"]

        # Sklearn models
        for m_type, m_prefix in [("isolation_forest", "iso_forest"), ("one_class_svm", "ocsvm"), ("elliptic_envelope", "elliptic_env")]:
            m_file = p_path.parent / f"{m_prefix}_{cfg_key}.joblib"
            if m_file.exists():
                model_inventory.append({
                    "domain": dom,
                    "config": cfg_key,
                    "model_type": m_type,
                    "file_name": m_file.name,
                    "file_sha256": sha256_file(m_file),
                    "feature_count": len(cols),
                    "feature_cols": cols,
                    "preprocessor_sha256": sha256_file(p_path),
                })
        # PyTorch model
        ae_file = p_path.parent / f"autoencoder_{cfg_key}.pt"
        if ae_file.exists():
            model_inventory.append({
                "domain": dom,
                "config": cfg_key,
                "model_type": "autoencoder",
                "file_name": ae_file.name,
                "file_sha256": sha256_file(ae_file),
                "feature_count": len(cols),
                "feature_cols": cols,
                "preprocessor_sha256": sha256_file(p_path),
            })

    out_inv_path = repo_root / "reports" / "week6" / "model_inventory.json"
    with open(out_inv_path, "w", encoding="utf-8") as f:
        json.dump(model_inventory, f, indent=2)
    print(f"Audited {len(model_inventory)} trained model artifacts.")

    # 2. Score correlations between 20-feat (without_zscores) and 24-feat (kinematics_only)
    correlations = {}
    model_types = ["isolation_forest", "one_class_svm", "elliptic_envelope", "autoencoder"]

    for dom in ["csgo_competitive", "valorant", "teapearce"]:
        correlations[dom] = {}
        dom_df = df_2s[df_2s["domain"] == dom].copy()
        test_df = dom_df[dom_df["default_split"] == "test"].copy()

        for m_type in model_types:
            m24, p24 = load_model_and_preprocessor(models_dir / dom, "2s_kinematics_only", m_type, input_dim=24)
            m20, p20 = load_model_and_preprocessor(models_dir / dom, "2s_without_zscores", m_type, input_dim=20)

            X24_test = transform_data(test_df, p24)
            X20_test = transform_data(test_df, p20)

            s24_test = compute_anomaly_scores(m_type, m24, X24_test)
            s20_test = compute_anomaly_scores(m_type, m20, X20_test)

            r_pearson = float(np.corrcoef(s24_test, s20_test)[0, 1])
            r_spearman = float(pd.Series(s24_test).corr(pd.Series(s20_test), method="spearman"))

            correlations[dom][m_type] = {
                "test_pearson_r": round(r_pearson, 4),
                "test_spearman_rho": round(r_spearman, 4),
            }

    # Correlations on csgo_expert using csgo_competitive models
    correlations["csgo_expert"] = {}
    exp_df = df_2s[df_2s["domain"] == "csgo_expert"].copy()
    for m_type in model_types:
        m24, p24 = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_kinematics_only", m_type, input_dim=24)
        m20, p20 = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_without_zscores", m_type, input_dim=20)

        X24_exp = transform_data(exp_df, p24)
        X20_exp = transform_data(exp_df, p20)

        s24_exp = compute_anomaly_scores(m_type, m24, X24_exp)
        s20_exp = compute_anomaly_scores(m_type, m20, X20_exp)

        r_pearson = float(np.corrcoef(s24_exp, s20_exp)[0, 1])
        r_spearman = float(pd.Series(s24_exp).corr(pd.Series(s20_exp), method="spearman"))

        correlations["csgo_expert"][m_type] = {
            "expert_pearson_r": round(r_pearson, 4),
            "expert_spearman_rho": round(r_spearman, 4),
        }

    # 3. Regenerate CS:GO Expert Evaluation under 20-feat without_zscores
    with open(models_dir / "models_manifest.json") as f:
        manifest = json.load(f)

    expert_eval_20 = {}
    for m_type in model_types:
        m_info = manifest["csgo_competitive"]["2s_without_zscores"][m_type]
        t1 = m_info["thresholds"]["1pct"]
        t5 = m_info["thresholds"]["5pct"]
        model, preproc = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_without_zscores", m_type, input_dim=20)
        X_exp = transform_data(exp_df, preproc)
        res = evaluate_set(m_type, model, X_exp, t1, t5)
        scores = res.pop("scores")
        clip_fa = compute_clip_level_false_alarms(exp_df, scores, t1, t5)
        expert_eval_20[m_type] = {
            "window_evaluation": res,
            "clip_level_false_alarms": clip_fa,
            "thresholds": {"1pct": t1, "5pct": t5},
        }

    # 4. Cohen's d table on the 20 primary features
    comp_train = df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "train")]
    cohens_d_table = []
    for feat in KINEMATIC_WITHOUT_ZSCORES:
        v_c = comp_train[feat].values
        v_e = exp_df[feat].values

        med_c = float(np.median(v_c))
        iqr_c = float(np.percentile(v_c, 75) - np.percentile(v_c, 25))
        med_e = float(np.median(v_e))
        iqr_e = float(np.percentile(v_e, 75) - np.percentile(v_e, 25))

        mean_c, std_c = float(np.mean(v_c)), float(np.std(v_c))
        mean_e = float(np.mean(v_e))
        smd = (mean_e - mean_c) / (std_c if std_c > 1e-9 else 1.0)

        cohens_d_table.append({
            "feature": feat,
            "comp_train_median": round(med_c, 4),
            "comp_train_iqr": round(iqr_c, 4),
            "expert_median": round(med_e, 4),
            "expert_iqr": round(iqr_e, 4),
            "standardized_mean_diff_d": round(smd, 4),
        })
    cohens_d_table = sorted(cohens_d_table, key=lambda x: abs(x["standardized_mean_diff_d"]), reverse=True)

    # 5. Autoencoder reconstruction error contribution per feature (20-feature model)
    ae_20_model, ae_20_preproc = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_without_zscores", "autoencoder", input_dim=20)
    X_exp_20 = transform_data(exp_df, ae_20_preproc)
    with torch.no_grad():
        x_t = torch.tensor(X_exp_20, dtype=torch.float32).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        x_rec = ae_20_model(x_t)
        per_feat_mse = torch.mean((x_t - x_rec)**2, dim=0).cpu().numpy()

    ae_recon_ranking = [
        {"feature": KINEMATIC_WITHOUT_ZSCORES[i], "recon_mse": round(float(per_feat_mse[i]), 4)}
        for i in range(len(KINEMATIC_WITHOUT_ZSCORES))
    ]
    ae_recon_ranking = sorted(ae_recon_ranking, key=lambda x: x["recon_mse"], reverse=True)

    # 6. Regenerate Outlier Inspection using 20-feature Isolation Forest
    iso_20_model, iso_20_preproc = load_model_and_preprocessor(models_dir / "csgo_competitive", "2s_without_zscores", "isolation_forest", input_dim=20)
    t1_iso_20 = manifest["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]["thresholds"]["1pct"]
    t5_iso_20 = manifest["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]["thresholds"]["5pct"]

    # Clean test outliers
    csgo_test_df = df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "test")].copy()
    X_test_20 = transform_data(csgo_test_df, iso_20_preproc)
    csgo_test_df["anomaly_score"] = compute_anomaly_scores("isolation_forest", iso_20_model, X_test_20)
    top_clean_test_20 = csgo_test_df.sort_values(by="anomaly_score", ascending=False).head(3)

    # Expert outliers
    exp_df["anomaly_score"] = compute_anomaly_scores("isolation_forest", iso_20_model, X_exp_20)
    top_expert_20 = exp_df.sort_values(by="anomaly_score", ascending=False).head(3)

    video_root = repo_root / "csgo_competitive_dataset" / "data" / "data"
    outliers_regen = []

    for idx, row in top_clean_test_20.iterrows():
        stem = row["source_stem"]
        vid_path = video_root / f"{stem}.mp4"
        sheet_path = inspection_dir / f"clean_test_outlier_20feat_{stem[:25]}_{row['window_start_s']:.1f}s.png"
        title = f"Clean Test (20-feat IF): {stem[:25]} | Score={row['anomaly_score']:.4f} | [{row['window_start_s']:.1f}s - {row['window_end_s']:.1f}s]"
        extracted = False
        if vid_path.exists():
            extracted = extract_contact_sheet(vid_path, row["window_start_s"], row["window_end_s"], sheet_path, title)
        outliers_regen.append({
            "set": "clean_test",
            "source_stem": stem,
            "window_start_s": float(row["window_start_s"]),
            "window_end_s": float(row["window_end_s"]),
            "anomaly_score": float(row["anomaly_score"]),
            "threshold_1pct": float(t1_iso_20),
            "flagged_1pct": bool(row["anomaly_score"] > t1_iso_20),
            "peak_acc": float(row["clip_acc_p95"]),
            "nominal_ang_speed_p95": float(row["nominal_ang_speed_p95"]),
            "reversal_rate_per_sec": float(row["reversal_rate_per_sec"]),
            "round_start_flag_t_lt_3s": bool(row["window_start_s"] < 3.0),
            "contact_sheet_path": sheet_path.name if extracted else None,
        })

    for idx, row in top_expert_20.iterrows():
        stem = row["source_stem"]
        vid_path = video_root / f"{stem}.mp4"
        sheet_path = inspection_dir / f"csgo_expert_outlier_20feat_{stem}_{row['window_start_s']:.1f}s.png"
        title = f"CS:GO Expert (20-feat IF): {stem} | Score={row['anomaly_score']:.4f} | [{row['window_start_s']:.1f}s - {row['window_end_s']:.1f}s]"
        extracted = False
        if vid_path.exists():
            extracted = extract_contact_sheet(vid_path, row["window_start_s"], row["window_end_s"], sheet_path, title)
        outliers_regen.append({
            "set": "csgo_expert",
            "source_stem": stem,
            "window_start_s": float(row["window_start_s"]),
            "window_end_s": float(row["window_end_s"]),
            "anomaly_score": float(row["anomaly_score"]),
            "threshold_1pct": float(t1_iso_20),
            "flagged_1pct": bool(row["anomaly_score"] > t1_iso_20),
            "peak_acc": float(row["clip_acc_p95"]),
            "nominal_ang_speed_p95": float(row["nominal_ang_speed_p95"]),
            "reversal_rate_per_sec": float(row["reversal_rate_per_sec"]),
            "round_start_flag_t_lt_3s": bool(row["window_start_s"] < 3.0),
            "contact_sheet_path": sheet_path.name if extracted else None,
        })

    audit_summary = {
        "correlations_20_vs_24": correlations,
        "expert_eval_20feat": expert_eval_20,
        "cohens_d_table_20feat": cohens_d_table,
        "ae_recon_ranking_20feat": ae_recon_ranking,
        "outliers_regen_20feat": outliers_regen,
    }

    out_res_path = repo_root / "reports" / "week6" / "stale_result_audit_results.json"
    with open(out_res_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print(f"Stale result audit and regeneration completed and saved to {out_res_path}")

if __name__ == "__main__":
    run_audit()

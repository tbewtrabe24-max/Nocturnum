"""scripts/eval_week6_clean_fp.py
Evaluates clean false-positive rates on test splits, CS:GO LOMO folds, and csgo_expert.
Performs clip-level false alarm analysis and extracts outlier inspection contact sheets.
Zero cheat data is touched.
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
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Add repo root and src to path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))
from nocturnum.features import (
    MODEL_INPUT_FEATURES,
    MODEL_INPUT_KINEMATIC_FEATURES,
    MODEL_INPUT_TARGET_FEATURES,
)
from scripts.train_week6_oneclass import (
    MLPAutoencoder,
    compute_anomaly_scores,
    train_autoencoder,
    KINEMATIC_WITHOUT_ZSCORES,
    assert_no_cheat_path,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_model_path(domain_dir: Path, cfg_key: str, model_type: str) -> Path:
    if model_type == "isolation_forest":
        return domain_dir / f"iso_forest_{cfg_key}.joblib"
    elif model_type == "one_class_svm":
        return domain_dir / f"ocsvm_{cfg_key}.joblib"
    elif model_type == "elliptic_envelope":
        return domain_dir / f"elliptic_env_{cfg_key}.joblib"
    elif model_type == "autoencoder":
        return domain_dir / f"autoencoder_{cfg_key}.pt"
    raise ValueError(f"Unknown model_type: {model_type}")


def load_model_and_preprocessor(domain_dir: Path, cfg_key: str, model_type: str, input_dim: int = 24):
    assert_no_cheat_path(domain_dir)
    preproc_path = domain_dir / f"preprocessor_{cfg_key}.joblib"
    preprocessor = joblib.load(preproc_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_path = get_model_path(domain_dir, cfg_key, model_type)
    if model_type in ["isolation_forest", "one_class_svm", "elliptic_envelope"]:
        model = joblib.load(m_path)
    elif model_type == "autoencoder":
        state = torch.load(m_path, map_location=device, weights_only=True)
        hidden_dim = state["encoder.0.weight"].shape[0]
        latent_dim = state["encoder.3.weight"].shape[0]
        actual_in_dim = state["encoder.0.weight"].shape[1]
        model = MLPAutoencoder(actual_in_dim, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
        model.load_state_dict(state)
        model.eval()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return model, preprocessor


def transform_data(df: pd.DataFrame, preprocessor: dict):
    feat_cfg = preprocessor["feature_config"]
    scaler = preprocessor["scaler"]
    imputer = preprocessor["imputer"]
    cols = preprocessor["feature_cols"]

    if feat_cfg in ["kinematics_only", "without_zscores"]:
        X_raw = df[cols].values.astype(np.float32)
        X_scaled = scaler.transform(X_raw)
        return X_scaled
    elif feat_cfg == "kinematics_plus_target":
        X_df = df[cols].copy()
        X_imp = imputer.transform(X_df)
        X_scaled = scaler.transform(X_imp)
        return X_scaled
    else:
        raise ValueError(f"Unknown feature config: {feat_cfg}")


def evaluate_set(model_type: str, model, X: np.ndarray, t_1pct: float, t_5pct: float):
    scores = compute_anomaly_scores(model_type, model, X)
    n = len(scores)
    flagged_1 = (scores > t_1pct)
    flagged_5 = (scores > t_5pct)

    return {
        "n_windows": n,
        "scores": scores,
        "fpr_1pct": float(np.mean(flagged_1)),
        "fpr_5pct": float(np.mean(flagged_5)),
        "flagged_1pct": int(np.sum(flagged_1)),
        "flagged_5pct": int(np.sum(flagged_5)),
    }


def compute_clip_level_false_alarms(df_set: pd.DataFrame, scores: np.ndarray, t_1pct: float, t_5pct: float):
    df_temp = df_set[["source_stem"]].copy()
    df_temp["score"] = scores

    clip_stats = {}
    for stem, grp in df_temp.groupby("source_stem"):
        sorted_scores = np.sort(grp["score"].values)[::-1]
        clip_stats[stem] = {
            "n_windows": len(sorted_scores),
            "top1": float(sorted_scores[0]),
            "top2": float(sorted_scores[1]) if len(sorted_scores) > 1 else float(sorted_scores[0]),
            "top3": float(sorted_scores[2]) if len(sorted_scores) > 2 else float(sorted_scores[-1]),
        }

    total_clips = len(clip_stats)
    results = {}
    for k in [1, 2, 3]:
        top_k_key = f"top{k}"
        flagged_1pct = sum(1 for c in clip_stats.values() if c[top_k_key] > t_1pct)
        flagged_5pct = sum(1 for c in clip_stats.values() if c[top_k_key] > t_5pct)
        results[f"top_{k}"] = {
            "total_clips": total_clips,
            "flagged_clips_1pct": flagged_1pct,
            "clip_fpr_1pct": round(flagged_1pct / total_clips, 4) if total_clips > 0 else 0.0,
            "flagged_clips_5pct": flagged_5pct,
            "clip_fpr_5pct": round(flagged_5pct / total_clips, 4) if total_clips > 0 else 0.0,
        }
    return results


def train_and_eval_lomo_fold(df_csgo: pd.DataFrame, fold_name: str, model_type: str):
    """Train on fold's train, calibrate on fold's val, evaluate on fold's test using primary 20-feature set."""
    train_df = df_csgo[df_csgo[fold_name] == "train"]
    val_df = df_csgo[df_csgo[fold_name] == "val"]
    test_df = df_csgo[df_csgo[fold_name] == "test"]

    cols = KINEMATIC_WITHOUT_ZSCORES
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[cols].values.astype(np.float32))
    X_val = scaler.transform(val_df[cols].values.astype(np.float32))
    X_test = scaler.transform(test_df[cols].values.astype(np.float32))

    chosen_arch = None
    if model_type == "isolation_forest":
        m = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
        m.fit(X_train)
    elif model_type == "one_class_svm":
        m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
        m.fit(X_train)
    elif model_type == "elliptic_envelope":
        m = EllipticEnvelope(contamination=0.05, random_state=42)
        m.fit(X_train)
    elif model_type == "autoencoder":
        # Identical architecture selection rule across all folds as Plan A
        ae_1, val_loss_1 = train_autoencoder(X_train, X_val, hidden_dim=16, latent_dim=8, seed=42)
        ae_2, val_loss_2 = train_autoencoder(X_train, X_val, hidden_dim=32, latent_dim=16, seed=42)
        if val_loss_1 <= val_loss_2:
            m, chosen_arch = ae_1, "16/8"
        else:
            m, chosen_arch = ae_2, "32/16"
    else:
        raise ValueError(model_type)

    val_scores = compute_anomaly_scores(model_type, m, X_val)
    t_1 = float(np.percentile(val_scores, 99.0))
    t_5 = float(np.percentile(val_scores, 95.0))

    test_res = evaluate_set(model_type, m, X_test, t_1, t_5)
    test_res.pop("scores")
    test_res["feature_config"] = "without_zscores"
    test_res["feature_count"] = len(cols)
    if chosen_arch is not None:
        test_res["chosen_arch"] = chosen_arch
    return test_res


def extract_contact_sheet(video_path: Path, start_s: float, end_s: float, out_img_path: Path, title: str):
    """Extract 6 evenly spaced frames from [start_s, end_s] and assemble a 2x3 contact sheet."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Warning: Could not open {video_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_frame = int(start_s * fps)
    end_frame = int(end_s * fps)
    if end_frame <= start_frame:
        end_frame = start_frame + int(2.0 * fps)

    frame_indices = np.linspace(start_frame, end_frame - 1, 6, dtype=int)
    frames = []

    for f_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            # Resize frame for compact sheet (400x225)
            h, w = frame.shape[:2]
            target_w = 400
            target_h = int(h * (target_w / w))
            resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            # Add timestamp label
            time_str = f"t = {f_idx/fps:.2f}s (f={f_idx})"
            cv2.putText(resized, time_str, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            frames.append(resized)
        else:
            frames.append(np.zeros((225, 400, 3), dtype=np.uint8))

    cap.release()

    if len(frames) == 6:
        row1 = np.hstack([frames[0], frames[1], frames[2]])
        row2 = np.hstack([frames[3], frames[4], frames[5]])
        sheet = np.vstack([row1, row2])

        # Header bar
        header = np.zeros((45, sheet.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, title, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        full_sheet = np.vstack([header, sheet])

        out_img_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img_path), full_sheet)
        return True
    return False


def run_evaluation():
    repo_root = Path(__file__).resolve().parent.parent
    clean_2s_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    clean_4s_path = repo_root / "data" / "derived" / "windows" / "windows_4s.parquet"
    assert_no_cheat_path(clean_2s_path)
    assert_no_cheat_path(clean_4s_path)
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    manifest_path = models_dir / "models_manifest.json"
    inspection_dir = repo_root / "reports" / "week6" / "inspection"
    inspection_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        training_manifest = json.load(f)

    df_2s = pd.read_parquet(clean_2s_path)
    df_4s = pd.read_parquet(clean_4s_path)

    eval_results = {
        "evaluation_timestamp": pd.Timestamp.now().isoformat(),
        "domains": {},
        "lomo_cross_validation_csgo": {},
        "csgo_expert_evaluation": {},
        "outlier_inspection": []
    }

    model_types = ["isolation_forest", "one_class_svm", "elliptic_envelope", "autoencoder"]

    for domain in ["csgo_competitive", "valorant", "teapearce"]:
        eval_results["domains"][domain] = {}
        dom_models_dir = models_dir / domain

        configs = [
            ("2s", "kinematics_only", df_2s),
            ("2s", "without_zscores", df_2s),
            ("4s", "kinematics_only", df_4s),
        ]
        if domain != "teapearce":
            configs.append(("2s", "kinematics_plus_target", df_2s))

        for win_dur, feat_cfg, df_source in configs:
            cfg_key = f"{win_dur}_{feat_cfg}"
            eval_results["domains"][domain][cfg_key] = {}
            print(f"\nEvaluating Domain: {domain} | Config: {cfg_key}")

            dom_df = df_source[df_source["domain"] == domain].copy()
            test_df = dom_df[dom_df["default_split"] == "test"].copy()
            print(f"Test windows: {len(test_df)}")

            for m_type in model_types:
                m_info = training_manifest[domain][cfg_key][m_type]
                t_1pct = m_info["thresholds"]["1pct"]
                t_5pct = m_info["thresholds"]["5pct"]

                input_dim = m_info.get("input_dim", 20 if "without_zscores" in cfg_key else 24)
                m_path = get_model_path(dom_models_dir, cfg_key, m_type)
                p_path = dom_models_dir / f"preprocessor_{cfg_key}.joblib"
                m_sha = sha256_file(m_path)
                p_sha = sha256_file(p_path)
                if "file_sha256" in m_info and m_info["file_sha256"] != m_sha:
                    raise RuntimeError(f"Model hash mismatch for {m_path}: manifest {m_info['file_sha256']} != disk {m_sha}")

                model, preproc = load_model_and_preprocessor(dom_models_dir, cfg_key, m_type, input_dim=input_dim)
                X_test = transform_data(test_df, preproc)

                test_res = evaluate_set(m_type, model, X_test, t_1pct, t_5pct)
                scores = test_res.pop("scores")

                # Clip-level false alarms
                clip_fa = compute_clip_level_false_alarms(test_df, scores, t_1pct, t_5pct)

                eval_results["domains"][domain][cfg_key][m_type] = {
                    "config_key": cfg_key,
                    "model_file": m_path.name,
                    "model_sha256": m_sha,
                    "preprocessor_sha256": p_sha,
                    "feature_count": len(preproc["feature_cols"]),
                    "feature_cols": list(preproc["feature_cols"]),
                    "window_evaluation": test_res,
                    "clip_level_false_alarms": clip_fa,
                }
                print(f"  {m_type:17s} -> Test FPR @1%: {test_res['fpr_1pct']*100:.2f}% ({test_res['flagged_1pct']}/{test_res['n_windows']}) | @5%: {test_res['fpr_5pct']*100:.2f}% ({test_res['flagged_5pct']}/{test_res['n_windows']}) | Clip FA top-1 @1%: {clip_fa['top_1']['clip_fpr_1pct']*100:.1f}%")

    # -----------------------------------------------------------------
    # LOMO Cross-Validation for CS:GO Competitive (2s_without_zscores)
    # -----------------------------------------------------------------
    print("\n=======================================================")
    print("Running Leave-One-Match-Out (LOMO) Cross-Validation on CS:GO (2s_without_zscores)")
    print("=======================================================")
    csgo_2s = df_2s[df_2s["domain"] == "csgo_competitive"].copy()
    folds = ["lomo_fold1", "lomo_fold2", "lomo_fold3"]

    for m_type in model_types:
        fold_results = []
        for f_name in folds:
            res = train_and_eval_lomo_fold(csgo_2s, f_name, m_type)
            fold_results.append(res)
            print(f"  {m_type:17s} [{f_name}] -> Test FPR @1%: {res['fpr_1pct']*100:.2f}% | @5%: {res['fpr_5pct']*100:.2f}%")

        fpr1_vals = [r["fpr_1pct"] for r in fold_results]
        fpr5_vals = [r["fpr_5pct"] for r in fold_results]
        eval_results["lomo_cross_validation_csgo"][m_type] = {
            "feature_config": "without_zscores",
            "feature_count": len(KINEMATIC_WITHOUT_ZSCORES),
            "feature_cols": list(KINEMATIC_WITHOUT_ZSCORES),
            "folds": {f_name: fold_results[i] for i, f_name in enumerate(folds)},
            "mean_fpr_1pct": float(np.mean(fpr1_vals)),
            "min_fpr_1pct": float(np.min(fpr1_vals)),
            "max_fpr_1pct": float(np.max(fpr1_vals)),
            "mean_fpr_5pct": float(np.mean(fpr5_vals)),
            "min_fpr_5pct": float(np.min(fpr5_vals)),
            "max_fpr_5pct": float(np.max(fpr5_vals)),
        }
        print(f"  >> {m_type:17s} LOMO Mean FPR @1%: {np.mean(fpr1_vals)*100:.2f}% (range: {np.min(fpr1_vals)*100:.2f}% - {np.max(fpr1_vals)*100:.2f}%)")
        print(f"  >> {m_type:17s} LOMO Mean FPR @5%: {np.mean(fpr5_vals)*100:.2f}% (range: {np.min(fpr5_vals)*100:.2f}% - {np.max(fpr5_vals)*100:.2f}%)")

    # -----------------------------------------------------------------
    # CS:GO Expert Evaluation (Plan A CS:GO Models: 20-feat primary & ablations)
    # -----------------------------------------------------------------
    print("\n=======================================================")
    print("Evaluating CS:GO Expert Aim Set (Clean Evaluation-Only Set)")
    print("=======================================================")
    expert_df_2s = df_2s[df_2s["domain"] == "csgo_expert"].copy()
    expert_df_4s = df_4s[df_4s["domain"] == "csgo_expert"].copy()
    print(f"Expert 2s windows: {len(expert_df_2s)} | 4s windows: {len(expert_df_4s)}")

    csgo_models_dir = models_dir / "csgo_competitive"
    for cfg_key, exp_df in [
        ("2s_without_zscores", expert_df_2s),
        ("2s_kinematics_only", expert_df_2s),
        ("4s_kinematics_only", expert_df_4s),
    ]:
        eval_results["csgo_expert_evaluation"][cfg_key] = {}
        for m_type in model_types:
            m_info = training_manifest["csgo_competitive"][cfg_key][m_type]
            t_1pct = m_info["thresholds"]["1pct"]
            t_5pct = m_info["thresholds"]["5pct"]
            input_dim = m_info.get("input_dim", 20 if "without_zscores" in cfg_key else 24)

            m_path = get_model_path(csgo_models_dir, cfg_key, m_type)
            p_path = csgo_models_dir / f"preprocessor_{cfg_key}.joblib"
            m_sha = sha256_file(m_path)
            p_sha = sha256_file(p_path)
            if "file_sha256" in m_info and m_info["file_sha256"] != m_sha:
                raise RuntimeError(f"Model hash mismatch for {m_path}")

            model, preproc = load_model_and_preprocessor(csgo_models_dir, cfg_key, m_type, input_dim=input_dim)
            X_exp = transform_data(exp_df, preproc)
            exp_res = evaluate_set(m_type, model, X_exp, t_1pct, t_5pct)
            scores = exp_res.pop("scores")
            clip_fa = compute_clip_level_false_alarms(exp_df, scores, t_1pct, t_5pct)

            eval_results["csgo_expert_evaluation"][cfg_key][m_type] = {
                "config_key": cfg_key,
                "model_file": m_path.name,
                "model_sha256": m_sha,
                "preprocessor_sha256": p_sha,
                "feature_count": len(preproc["feature_cols"]),
                "feature_cols": list(preproc["feature_cols"]),
                "window_evaluation": exp_res,
                "clip_level_false_alarms": clip_fa,
            }
            print(f"  [{cfg_key}] {m_type:17s} -> Expert FPR @1%: {exp_res['fpr_1pct']*100:.2f}% ({exp_res['flagged_1pct']}/{exp_res['n_windows']}) | @5%: {exp_res['fpr_5pct']*100:.2f}% ({exp_res['flagged_5pct']}/{exp_res['n_windows']}) | Clip FA top-1 @1%: {clip_fa['top_1']['clip_fpr_1pct']*100:.1f}%")

    # -----------------------------------------------------------------
    # Outlier Window Inspection: Top 3 Clean Test & Top 3 Expert (Primary 2s_without_zscores IF)
    # -----------------------------------------------------------------
    print("\n=======================================================")
    print("Extracting Outlier Inspection Windows & Contact Sheets (2s_without_zscores)")
    print("=======================================================")
    primary_cfg = "2s_without_zscores"
    iso_m_path = get_model_path(csgo_models_dir, primary_cfg, "isolation_forest")
    iso_p_path = csgo_models_dir / f"preprocessor_{primary_cfg}.joblib"
    iso_sha = sha256_file(iso_m_path)
    iso_p_sha = sha256_file(iso_p_path)
    iso_t1 = training_manifest["csgo_competitive"][primary_cfg]["isolation_forest"]["thresholds"]["1pct"]
    iso_model, preproc = load_model_and_preprocessor(csgo_models_dir, primary_cfg, "isolation_forest", input_dim=20)
    
    # 1. CS:GO Clean Test Outliers
    csgo_test_df = df_2s[(df_2s["domain"] == "csgo_competitive") & (df_2s["default_split"] == "test")].copy()
    X_csgo_test = transform_data(csgo_test_df, preproc)
    csgo_test_scores = compute_anomaly_scores("isolation_forest", iso_model, X_csgo_test)
    csgo_test_df["anomaly_score"] = csgo_test_scores
    top_clean_test = csgo_test_df.sort_values(by="anomaly_score", ascending=False).head(3)

    # 2. CS:GO Expert Outliers
    X_exp = transform_data(expert_df_2s, preproc)
    exp_scores = compute_anomaly_scores("isolation_forest", iso_model, X_exp)
    expert_df_2s["anomaly_score"] = exp_scores
    top_expert = expert_df_2s.sort_values(by="anomaly_score", ascending=False).head(3)

    video_root = repo_root / "csgo_competitive_dataset" / "data" / "data"

    for idx, row in top_clean_test.iterrows():
        stem = row["source_stem"]
        vid_path = video_root / f"{stem}.mp4"
        sheet_path = inspection_dir / f"clean_test_outlier_20feat_{stem[:25]}_{row['window_start_s']:.1f}s.png"
        title = f"Clean Test (20-feat IF): {stem[:25]} | Score={row['anomaly_score']:.4f} | [{row['window_start_s']:.1f}s - {row['window_end_s']:.1f}s]"
        extracted = False
        if vid_path.exists():
            extracted = extract_contact_sheet(vid_path, row["window_start_s"], row["window_end_s"], sheet_path, title)

        eval_results["outlier_inspection"].append({
            "set": "clean_test",
            "config_key": primary_cfg,
            "model_file": iso_m_path.name,
            "model_sha256": iso_sha,
            "preprocessor_sha256": iso_p_sha,
            "feature_cols": list(preproc["feature_cols"]),
            "threshold_1pct": float(iso_t1),
            "source_stem": stem,
            "window_start_s": float(row["window_start_s"]),
            "window_end_s": float(row["window_end_s"]),
            "round_start_t_lt_3s": bool(row["window_start_s"] < 3.0),
            "anomaly_score": float(row["anomaly_score"]),
            "peak_acc": float(row["clip_acc_p95"]),
            "nominal_ang_speed_p95": float(row["nominal_ang_speed_p95"]),
            "reversal_rate_per_sec": float(row["reversal_rate_per_sec"]),
            "contact_sheet_created": extracted,
            "contact_sheet_path": str(sheet_path.name) if extracted else None,
        })
        print(f"  Clean Test Top Outlier: {stem[:30]} [{row['window_start_s']:.1f}s - {row['window_end_s']:.1f}s] | Score: {row['anomaly_score']:.4f} | AngSpeed p95: {row['nominal_ang_speed_p95']:.1f} deg/s")

    for idx, row in top_expert.iterrows():
        stem = row["source_stem"]
        vid_path = video_root / f"{stem}.mp4"
        sheet_path = inspection_dir / f"csgo_expert_outlier_20feat_{stem}_{row['window_start_s']:.1f}s.png"
        title = f"CS:GO Expert (20-feat IF): {stem} | Score={row['anomaly_score']:.4f} | [{row['window_start_s']:.1f}s - {row['window_end_s']:.1f}s]"
        extracted = False
        if vid_path.exists():
            extracted = extract_contact_sheet(vid_path, row["window_start_s"], row["window_end_s"], sheet_path, title)

        eval_results["outlier_inspection"].append({
            "set": "csgo_expert",
            "config_key": primary_cfg,
            "model_file": iso_m_path.name,
            "model_sha256": iso_sha,
            "preprocessor_sha256": iso_p_sha,
            "feature_cols": list(preproc["feature_cols"]),
            "threshold_1pct": float(iso_t1),
            "source_stem": stem,
            "window_start_s": float(row["window_start_s"]),
            "window_end_s": float(row["window_end_s"]),
            "round_start_t_lt_3s": bool(row["window_start_s"] < 3.0),
            "anomaly_score": float(row["anomaly_score"]),
            "peak_acc": float(row["clip_acc_p95"]),
            "nominal_ang_speed_p95": float(row["nominal_ang_speed_p95"]),
            "reversal_rate_per_sec": float(row["reversal_rate_per_sec"]),
            "contact_sheet_created": extracted,
            "contact_sheet_path": str(sheet_path.name) if extracted else None,
        })
        print(f"  CS:GO Expert Top Outlier: {stem} [{row['window_start_s']:.1f}s - {row['window_end_s']:.1f}s] | Score: {row['anomaly_score']:.4f} | AngSpeed p95: {row['nominal_ang_speed_p95']:.1f} deg/s")

    # Save complete evaluation results
    out_json = repo_root / "reports" / "week6" / "clean_fp_eval_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)

    print(f"\nEvaluation successfully complete and written to {out_json}")
    return eval_results


if __name__ == "__main__":
    run_evaluation()

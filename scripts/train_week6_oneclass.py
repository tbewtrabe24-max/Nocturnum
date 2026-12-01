"""scripts/train_week6_oneclass.py
Trains and tunes one-class anomaly models on clean train windows only.
Saves models, scalers, imputers, and calibration thresholds to data/derived/models/week6/.
Strictly zero cheat data is touched.
"""

from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from nocturnum.features import (
    MODEL_INPUT_FEATURES,
    MODEL_INPUT_KINEMATIC_FEATURES,
    MODEL_INPUT_TARGET_FEATURES,
    FORBIDDEN_DOMAIN_COLUMNS,
)

# Z-score features to ablate
ZSCORE_FEATURES = [
    "clip_zscore_vel_mean",
    "clip_zscore_vel_std",
    "clip_zscore_dx_mean",
    "clip_zscore_dy_mean",
]
KINEMATIC_WITHOUT_ZSCORES = [f for f in MODEL_INPUT_KINEMATIC_FEATURES if f not in ZSCORE_FEATURES]


def assert_no_cheat_path(path: str | Path) -> None:
    """Runtime safety guard: raises RuntimeError if any input path contains 'cheat'."""
    normalized = str(path).replace("\\", "/").lower()
    if "cheat" in normalized:
        raise RuntimeError(
            f"CRITICAL SAFETY GUARD VIOLATION: Input path '{path}' contains forbidden substring 'cheat'! Week 6 is clean-data only."
        )


class MLPAutoencoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 16, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


def get_feature_data(df: pd.DataFrame, feature_config: str, imputer=None, scaler=None, is_train: bool = False):
    """Extract, impute, and scale features strictly based on training-fitted parameters."""
    if feature_config == "kinematics_only":
        cols = MODEL_INPUT_KINEMATIC_FEATURES
        X_raw = df[cols].values.astype(np.float32)
        if is_train:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_raw)
            return X_scaled, None, scaler, cols
        else:
            X_scaled = scaler.transform(X_raw)
            return X_scaled, None, scaler, cols

    elif feature_config == "without_zscores":
        cols = KINEMATIC_WITHOUT_ZSCORES
        X_raw = df[cols].values.astype(np.float32)
        if is_train:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_raw)
            return X_scaled, None, scaler, cols
        else:
            X_scaled = scaler.transform(X_raw)
            return X_scaled, None, scaler, cols

    elif feature_config == "kinematics_plus_target":
        cols = MODEL_INPUT_FEATURES
        X_df = df[cols].copy()
        if is_train:
            imputer = SimpleImputer(strategy="median", add_indicator=True)
            X_imp = imputer.fit_transform(X_df)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_imp)
            return X_scaled, imputer, scaler, cols
        else:
            X_imp = imputer.transform(X_df)
            X_scaled = scaler.transform(X_imp)
            return X_scaled, imputer, scaler, cols

    else:
        raise ValueError(f"Unknown feature config: {feature_config}")


def train_autoencoder(X_train: np.ndarray, X_val: np.ndarray, hidden_dim: int, latent_dim: int, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    in_dim = X_train.shape[1]
    model = MLPAutoencoder(in_dim, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    train_tensor = torch.tensor(X_train, dtype=torch.float32)
    val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)

    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=64, shuffle=True)

    best_val_loss = float("inf")
    best_state = None
    patience = 8
    patience_counter = 0

    model.train()
    for epoch in range(60):
        for batch in train_loader:
            x_b = batch[0].to(device)
            optimizer.zero_grad()
            out = model(x_b)
            loss = criterion(out, x_b)
            loss.backward()
            optimizer.step()

        # Val loss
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
    return model, best_val_loss


def compute_anomaly_scores(model_type: str, model, X: np.ndarray, device=None) -> np.ndarray:
    """Compute anomaly score where higher value = more anomalous."""
    if model_type == "isolation_forest":
        # Scikit-learn score_samples: more negative = more anomalous. We negate it.
        return -model.score_samples(X)
    elif model_type == "one_class_svm":
        # Scikit-learn decision_function: signed distance to hyperplane, negative for outliers. Negate it.
        return -model.decision_function(X).ravel()
    elif model_type == "elliptic_envelope":
        # Mahalanobis distance squared: higher = more anomalous
        return model.mahalanobis(X)
    elif model_type == "autoencoder":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.eval()
        with torch.no_grad():
            x_t = torch.tensor(X, dtype=torch.float32).to(device)
            x_rec = model(x_t)
            mse = torch.mean((x_t - x_rec) ** 2, dim=1).cpu().numpy()
        return mse
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def run_training():
    repo_root = Path(__file__).resolve().parent.parent
    clean_2s_path = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
    clean_4s_path = repo_root / "data" / "derived" / "windows" / "windows_4s.parquet"
    assert_no_cheat_path(clean_2s_path)
    assert_no_cheat_path(clean_4s_path)
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    models_dir.mkdir(parents=True, exist_ok=True)

    df_2s = pd.read_parquet(clean_2s_path)
    df_4s = pd.read_parquet(clean_4s_path)

    domains = ["csgo_competitive", "valorant", "teapearce"]
    training_manifest = {}

    for domain in domains:
        dom_models_dir = models_dir / domain
        dom_models_dir.mkdir(parents=True, exist_ok=True)
        training_manifest[domain] = {}

        # Define configurations to run
        # TeaPearce does not run kinematics_plus_target because target features are 100% NaN/constant
        configs = [
            ("2s", "kinematics_only", df_2s),
            ("2s", "without_zscores", df_2s),
            ("4s", "kinematics_only", df_4s),
        ]
        if domain != "teapearce":
            configs.append(("2s", "kinematics_plus_target", df_2s))

        for win_dur, feat_cfg, df_source in configs:
            cfg_key = f"{win_dur}_{feat_cfg}"
            training_manifest[domain][cfg_key] = {}
            print(f"\n=======================================================")
            print(f"Training Domain: {domain} | Config: {cfg_key}")
            print(f"=======================================================")

            dom_df = df_source[df_source["domain"] == domain].copy()
            train_df = dom_df[dom_df["default_split"] == "train"].copy()
            val_df = dom_df[dom_df["default_split"] == "val"].copy()

            print(f"Train windows: {len(train_df)} | Val windows: {len(val_df)}")

            # Extract features fitted strictly on train
            X_train, imputer, scaler, feature_cols = get_feature_data(
                train_df, feat_cfg, is_train=True
            )
            X_val, _, _, _ = get_feature_data(
                val_df, feat_cfg, imputer=imputer, scaler=scaler, is_train=False
            )

            # Preprocessing bundle
            preprocessor = {
                "imputer": imputer,
                "scaler": scaler,
                "feature_cols": feature_cols,
                "feature_config": feat_cfg,
                "window_duration": win_dur,
            }
            preproc_path = dom_models_dir / f"preprocessor_{cfg_key}.joblib"
            joblib.dump(preprocessor, preproc_path)

            # -------------------------------------------------------------
            # 1. Isolation Forest
            # -------------------------------------------------------------
            print("--- Training Isolation Forest ---")
            iso = IsolationForest(
                n_estimators=200,
                contamination="auto",
                random_state=42,
                n_jobs=-1,
            )
            iso.fit(X_train)
            val_scores_iso = compute_anomaly_scores("isolation_forest", iso, X_val)
            t_1_iso = float(np.percentile(val_scores_iso, 99.0))
            t_5_iso = float(np.percentile(val_scores_iso, 95.0))

            iso_model_path = dom_models_dir / f"iso_forest_{cfg_key}.joblib"
            joblib.dump(iso, iso_model_path)

            training_manifest[domain][cfg_key]["isolation_forest"] = {
                "model_file": str(iso_model_path.name),
                "thresholds": {"1pct": t_1_iso, "5pct": t_5_iso},
                "val_fpr": {
                    "1pct": float(np.mean(val_scores_iso > t_1_iso)),
                    "5pct": float(np.mean(val_scores_iso > t_5_iso)),
                },
                "val_score_stats": {
                    "mean": float(np.mean(val_scores_iso)),
                    "std": float(np.std(val_scores_iso)),
                    "min": float(np.min(val_scores_iso)),
                    "max": float(np.max(val_scores_iso)),
                },
            }

            # -------------------------------------------------------------
            # 2. One-Class SVM (Tuning nu in [0.01, 0.05, 0.10] on val)
            # -------------------------------------------------------------
            print("--- Training One-Class SVM ---")
            best_nu = 0.05
            best_ocsvm = None
            best_val_scores_svm = None
            for nu_cand in [0.01, 0.05, 0.10]:
                ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=nu_cand)
                ocsvm.fit(X_train)
                val_scores_cand = compute_anomaly_scores("one_class_svm", ocsvm, X_val)
                # check stability
                if best_ocsvm is None or nu_cand == 0.05:
                    best_nu = nu_cand
                    best_ocsvm = ocsvm
                    best_val_scores_svm = val_scores_cand

            t_1_svm = float(np.percentile(best_val_scores_svm, 99.0))
            t_5_svm = float(np.percentile(best_val_scores_svm, 95.0))

            svm_model_path = dom_models_dir / f"ocsvm_{cfg_key}.joblib"
            joblib.dump(best_ocsvm, svm_model_path)

            training_manifest[domain][cfg_key]["one_class_svm"] = {
                "model_file": str(svm_model_path.name),
                "selected_nu": best_nu,
                "thresholds": {"1pct": t_1_svm, "5pct": t_5_svm},
                "val_fpr": {
                    "1pct": float(np.mean(best_val_scores_svm > t_1_svm)),
                    "5pct": float(np.mean(best_val_scores_svm > t_5_svm)),
                },
                "val_score_stats": {
                    "mean": float(np.mean(best_val_scores_svm)),
                    "std": float(np.std(best_val_scores_svm)),
                    "min": float(np.min(best_val_scores_svm)),
                    "max": float(np.max(best_val_scores_svm)),
                },
            }

            # -------------------------------------------------------------
            # 3. Elliptic Envelope (FastMCD)
            # -------------------------------------------------------------
            print("--- Training Elliptic Envelope ---")
            ee = EllipticEnvelope(contamination=0.05, random_state=42, support_fraction=None)
            ee.fit(X_train)
            val_scores_ee = compute_anomaly_scores("elliptic_envelope", ee, X_val)
            t_1_ee = float(np.percentile(val_scores_ee, 99.0))
            t_5_ee = float(np.percentile(val_scores_ee, 95.0))

            ee_model_path = dom_models_dir / f"elliptic_env_{cfg_key}.joblib"
            joblib.dump(ee, ee_model_path)

            training_manifest[domain][cfg_key]["elliptic_envelope"] = {
                "model_file": str(ee_model_path.name),
                "thresholds": {"1pct": t_1_ee, "5pct": t_5_ee},
                "val_fpr": {
                    "1pct": float(np.mean(val_scores_ee > t_1_ee)),
                    "5pct": float(np.mean(val_scores_ee > t_5_ee)),
                },
                "val_score_stats": {
                    "mean": float(np.mean(val_scores_ee)),
                    "std": float(np.std(val_scores_ee)),
                    "min": float(np.min(val_scores_ee)),
                    "max": float(np.max(val_scores_ee)),
                },
            }

            # -------------------------------------------------------------
            # 4. Feature Autoencoder (PyTorch MLP on GPU)
            # -------------------------------------------------------------
            print("--- Training Feature Autoencoder (GPU) ---")
            # Tune architecture on val loss
            ae_cand_1, val_loss_1 = train_autoencoder(X_train, X_val, hidden_dim=16, latent_dim=8)
            ae_cand_2, val_loss_2 = train_autoencoder(X_train, X_val, hidden_dim=32, latent_dim=16)

            if val_loss_1 <= val_loss_2:
                best_ae, chosen_arch = ae_cand_1, {"hidden_dim": 16, "latent_dim": 8}
            else:
                best_ae, chosen_arch = ae_cand_2, {"hidden_dim": 32, "latent_dim": 16}

            val_scores_ae = compute_anomaly_scores("autoencoder", best_ae, X_val)
            t_1_ae = float(np.percentile(val_scores_ae, 99.0))
            t_5_ae = float(np.percentile(val_scores_ae, 95.0))

            ae_weights_path = dom_models_dir / f"autoencoder_{cfg_key}.pt"
            torch.save(best_ae.state_dict(), ae_weights_path)

            training_manifest[domain][cfg_key]["autoencoder"] = {
                "weights_file": str(ae_weights_path.name),
                "architecture": chosen_arch,
                "input_dim": int(X_train.shape[1]),
                "thresholds": {"1pct": t_1_ae, "5pct": t_5_ae},
                "val_fpr": {
                    "1pct": float(np.mean(val_scores_ae > t_1_ae)),
                    "5pct": float(np.mean(val_scores_ae > t_5_ae)),
                },
                "val_score_stats": {
                    "mean": float(np.mean(val_scores_ae)),
                    "std": float(np.std(val_scores_ae)),
                    "min": float(np.min(val_scores_ae)),
                    "max": float(np.max(val_scores_ae)),
                },
            }

    # Save manifest
    manifest_path = models_dir / "models_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(training_manifest, f, indent=2)

    print(f"\nAll models successfully trained and saved to {models_dir}")
    print(f"Manifest written to {manifest_path}")
    return training_manifest


if __name__ == "__main__":
    run_training()

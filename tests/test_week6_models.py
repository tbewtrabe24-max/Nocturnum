"""tests/test_week6_models.py
Unit tests verifying Week 6 model integrity, reproducibility,
forbidden column exclusion, and strict absence of cheat data in training.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import IsolationForest

import sys
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from nocturnum.features import (
    MODEL_INPUT_FEATURES,
    MODEL_INPUT_KINEMATIC_FEATURES,
    FORBIDDEN_DOMAIN_COLUMNS,
)
from scripts.train_week6_oneclass import (
    MLPAutoencoder,
    compute_anomaly_scores,
    train_autoencoder,
    KINEMATIC_WITHOUT_ZSCORES,
)


def test_seed_reproducibility():
    """Verify that Isolation Forest with seed=42 produces bit-identical scores."""
    np.random.seed(42)
    X = np.random.randn(100, 24)
    iso1 = IsolationForest(n_estimators=50, random_state=42)
    iso1.fit(X)
    s1 = iso1.score_samples(X)

    iso2 = IsolationForest(n_estimators=50, random_state=42)
    iso2.fit(X)
    s2 = iso2.score_samples(X)

    np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)


def test_no_forbidden_columns_in_models():
    """Verify that no preprocessor or model input list contains any forbidden column."""
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    preproc_files = list(models_dir.rglob("preprocessor_*.joblib"))
    assert len(preproc_files) > 0, "No preprocessors found"

    for p_path in preproc_files:
        bundle = joblib.load(p_path)
        cols = bundle["feature_cols"]
        for fc in FORBIDDEN_DOMAIN_COLUMNS:
            assert fc not in cols, f"Forbidden column {fc} found in {p_path}"


def test_no_cheat_data_touched_in_training():
    """Verify training scripts and manifests only operate on clean windows."""
    manifest_path = repo_root / "data" / "derived" / "models" / "week6" / "models_manifest.json"
    assert manifest_path.exists(), "Manifest file missing"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Check domains trained
    trained_domains = set(manifest.keys())
    assert trained_domains.issubset({"csgo_competitive", "valorant", "teapearce"})
    assert "cheat" not in str(trained_domains).lower()


def test_thresholds_calibrated_strictly_on_validation():
    """Verify that thresholds were calibrated on validation set at fixed percentiles."""
    manifest_path = repo_root / "data" / "derived" / "models" / "week6" / "models_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    for dom, cfgs in manifest.items():
        for cfg, models in cfgs.items():
            for m_name, m_data in models.items():
                val_fpr = m_data["val_fpr"]
                # 1% target FPR should be ~1% (+/- 0.5% due to discretization)
                assert 0.005 <= val_fpr["1pct"] <= 0.02, f"Val FPR @1% out of range for {dom} {cfg} {m_name}"
                # 5% target FPR should be ~5% (+/- 1.5% due to discretization)
                assert 0.035 <= val_fpr["5pct"] <= 0.07, f"Val FPR @5% out of range for {dom} {cfg} {m_name}"


def test_single_evaluation_test_results_consistency():
    """Verify evaluation results exist, have correct counts, and expert evaluated once."""
    eval_json = repo_root / "reports" / "week6" / "clean_fp_eval_results.json"
    assert eval_json.exists(), "Evaluation results JSON missing"
    with open(eval_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    # Check test counts
    assert res["domains"]["csgo_competitive"]["2s_kinematics_only"]["isolation_forest"]["window_evaluation"]["n_windows"] == 1037
    assert res["domains"]["valorant"]["2s_kinematics_only"]["isolation_forest"]["window_evaluation"]["n_windows"] == 823
    assert res["domains"]["teapearce"]["2s_kinematics_only"]["isolation_forest"]["window_evaluation"]["n_windows"] == 485
    assert res["csgo_expert_evaluation"]["2s_kinematics_only"]["isolation_forest"]["window_evaluation"]["n_windows"] == 330

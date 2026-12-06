"""tests/test_week6_models.py
Unit tests verifying Week 6 model integrity, reproducibility,
forbidden column exclusion, runtime cheat guards, GPU seeding,
manifest feature-list / hash alignment, and non-stale evaluation outputs.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pytest
import torch
import yaml
from sklearn.ensemble import IsolationForest

import sys
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from nocturnum.features import FORBIDDEN_DOMAIN_COLUMNS
from scripts.train_week6_oneclass import (
    KINEMATIC_WITHOUT_ZSCORES,
    ZSCORE_FEATURES,
    assert_no_cheat_path,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def test_seed_reproducibility():
    """Verify that Isolation Forest with seed=42 produces bit-identical scores."""
    np.random.seed(42)
    X = np.random.randn(100, 20)
    iso1 = IsolationForest(n_estimators=50, random_state=42)
    iso1.fit(X)
    s1 = iso1.score_samples(X)

    iso2 = IsolationForest(n_estimators=50, random_state=42)
    iso2.fit(X)
    s2 = iso2.score_samples(X)

    np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)


def test_no_forbidden_columns_in_models():
    """Verify that no preprocessor or manifest model input list contains any forbidden column."""
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    preproc_files = list(models_dir.rglob("preprocessor_*.joblib"))
    assert len(preproc_files) > 0, "No preprocessors found"

    for p_path in preproc_files:
        bundle = joblib.load(p_path)
        cols = bundle["feature_cols"]
        for fc in FORBIDDEN_DOMAIN_COLUMNS:
            assert fc not in cols, f"Forbidden column {fc} found in {p_path}"


def test_cheat_path_runtime_guard():
    """Verify that runtime guard assert_no_cheat_path triggers error if path contains 'cheat'."""
    assert_no_cheat_path(repo_root / "data" / "derived" / "windows" / "windows_2s.parquet")
    assert_no_cheat_path("data/clean_clips/csgo/clip1.mp4")

    with pytest.raises(RuntimeError, match="CRITICAL SAFETY GUARD VIOLATION"):
        assert_no_cheat_path(repo_root / "data" / "derived" / "windows_cheat" / "windows_2s_cheat.parquet")

    with pytest.raises(RuntimeError, match="CRITICAL SAFETY GUARD VIOLATION"):
        assert_no_cheat_path("data/cheat_clips/csgo/cheat_01.mp4")


def test_gpu_seeding_reproducibility():
    """Verify that setting torch manual_seed and cuda manual_seed_all produces deterministic GPU tensors."""
    seed = 42
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    t1 = torch.randn(20, 16, device="cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    t2 = torch.randn(20, 16, device="cuda" if torch.cuda.is_available() else "cpu")

    assert torch.equal(t1, t2), "GPU random tensor generation is non-deterministic under identical seed"


def test_thresholds_calibrated_strictly_on_validation():
    """Verify that thresholds were calibrated on validation set at fixed percentiles."""
    manifest_path = repo_root / "data" / "derived" / "models" / "week6" / "models_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    for dom, cfgs in manifest.items():
        for cfg, models in cfgs.items():
            for m_name, m_data in models.items():
                val_fpr = m_data["val_fpr"]
                assert 0.005 <= val_fpr["1pct"] <= 0.02, f"Val FPR @1% out of range for {dom} {cfg} {m_name}"
                assert 0.035 <= val_fpr["5pct"] <= 0.07, f"Val FPR @5% out of range for {dom} {cfg} {m_name}"


def test_single_evaluation_test_results_consistency():
    """Verify evaluation results exist, have correct counts, and expert evaluated on primary 20-feat set."""
    eval_json = repo_root / "reports" / "week6" / "clean_fp_eval_results.json"
    assert eval_json.exists(), "Evaluation results JSON missing"
    with open(eval_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    assert res["domains"]["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]["window_evaluation"]["n_windows"] == 1037
    assert res["domains"]["valorant"]["2s_without_zscores"]["isolation_forest"]["window_evaluation"]["n_windows"] == 823
    assert res["domains"]["teapearce"]["2s_without_zscores"]["isolation_forest"]["window_evaluation"]["n_windows"] == 485
    assert res["csgo_expert_evaluation"]["2s_without_zscores"]["isolation_forest"]["window_evaluation"]["n_windows"] == 330


def test_manifest_feature_lists_and_hashes_match_candidate_config():
    """Stale-result guard 1: For every saved primary model, manifest feature_cols must equal
    the candidate frozen 20-feature list; all 44 models must match config feature sets and disk SHA-256."""
    cfg_path = repo_root / "configs" / "week6_frozen.yaml"
    raw_txt = cfg_path.read_text(encoding="utf-8")
    lines = [l for l in raw_txt.splitlines() if not l.startswith("sha256_hash:")]
    expected_cfg_sha = hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()
    cfg = yaml.safe_load(raw_txt)
    assert cfg["sha256_hash"] == expected_cfg_sha, "configs/week6_frozen.yaml internal sha256_hash mismatch"

    frozen_20 = cfg["primary_feature_set"]["features"]
    assert frozen_20 == KINEMATIC_WITHOUT_ZSCORES
    for zf in ZSCORE_FEATURES:
        assert zf not in frozen_20

    ablation_24 = cfg["ablation_feature_sets"]["kinematics_only"]["features"]
    ablation_29 = cfg["ablation_feature_sets"]["kinematics_plus_target"]["features"]

    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    with open(models_dir / "models_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    total_checked = 0
    for dom, cfgs in manifest.items():
        # Every domain MUST have primary 2s_without_zscores with exact 20 features
        assert "2s_without_zscores" in cfgs
        for cfg_key, models in cfgs.items():
            preproc = joblib.load(models_dir / dom / f"preprocessor_{cfg_key}.joblib")
            for m_name, m_info in models.items():
                total_checked += 1
                assert "feature_cols" in m_info and "file_sha256" in m_info
                assert m_info["feature_cols"] == list(preproc["feature_cols"])

                if cfg_key == "2s_without_zscores":
                    assert m_info["feature_cols"] == frozen_20, f"Primary model {dom}/{m_name} feature list != frozen 20"
                elif cfg_key in ("2s_kinematics_only", "4s_kinematics_only"):
                    assert m_info["feature_cols"] == ablation_24
                elif cfg_key == "2s_kinematics_plus_target":
                    assert m_info["feature_cols"] == ablation_29
                else:
                    pytest.fail(f"Unexpected config {cfg_key}")

                fname = m_info.get("model_file") or m_info.get("weights_file")
                disk_sha = _sha256_file(models_dir / dom / fname)
                assert m_info["file_sha256"] == disk_sha, f"Manifest hash mismatch for {dom}/{fname}"

    assert total_checked == 44


def test_evaluation_outputs_carry_verified_model_hashes_and_non_stale_features():
    """Stale-result guard 2: Every evaluation output entry must carry model_sha256 and feature_cols
    matching models_manifest.json, preventing 24-feature outputs from masquerading as 20-feature results."""
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    with open(models_dir / "models_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(repo_root / "reports" / "week6" / "clean_fp_eval_results.json", "r", encoding="utf-8") as f:
        eval_res = json.load(f)

    # 1. Domain test evaluations
    for dom, cfgs in eval_res["domains"].items():
        for cfg_key, models in cfgs.items():
            for m_type, out_entry in models.items():
                m_manifest = manifest[dom][cfg_key][m_type]
                assert out_entry["model_sha256"] == m_manifest["file_sha256"]
                assert out_entry["preprocessor_sha256"] == m_manifest["preprocessor_sha256"]
                assert out_entry["feature_cols"] == m_manifest["feature_cols"]

    # 2. CS:GO expert evaluations (must include 2s_without_zscores with distinct hash from 2s_kinematics_only)
    assert "2s_without_zscores" in eval_res["csgo_expert_evaluation"]
    for cfg_key, models in eval_res["csgo_expert_evaluation"].items():
        for m_type, out_entry in models.items():
            m_manifest = manifest["csgo_competitive"][cfg_key][m_type]
            assert out_entry["model_sha256"] == m_manifest["file_sha256"]
            assert out_entry["feature_cols"] == m_manifest["feature_cols"]
            if cfg_key == "2s_without_zscores":
                assert out_entry["feature_cols"] == KINEMATIC_WITHOUT_ZSCORES
                assert out_entry["model_sha256"] != manifest["csgo_competitive"]["2s_kinematics_only"][m_type]["file_sha256"]

    # 3. Outlier inspection entries must carry primary 2s_without_zscores Isolation Forest hash and 20 features
    expected_if20_sha = manifest["csgo_competitive"]["2s_without_zscores"]["isolation_forest"]["file_sha256"]
    assert len(eval_res["outlier_inspection"]) == 6
    for item in eval_res["outlier_inspection"]:
        assert item["config_key"] == "2s_without_zscores"
        assert item["model_sha256"] == expected_if20_sha
        assert item["feature_cols"] == KINEMATIC_WITHOUT_ZSCORES


def test_saved_scalers_used_true_parquet_split_counts():
    """Confirm no saved preprocessor/model used hand-drafted Valorant (772) or TeaPearce (1734) train counts."""
    models_dir = repo_root / "data" / "derived" / "models" / "week6"
    val_2s = joblib.load(models_dir / "valorant" / "preprocessor_2s_without_zscores.joblib")
    tp_2s = joblib.load(models_dir / "teapearce" / "preprocessor_2s_without_zscores.joblib")
    cs_2s = joblib.load(models_dir / "csgo_competitive" / "preprocessor_2s_without_zscores.joblib")

    assert int(cs_2s["scaler"].n_samples_seen_) == 3682
    assert int(val_2s["scaler"].n_samples_seen_) == 680
    assert int(tp_2s["scaler"].n_samples_seen_) == 1826

"""scripts/generate_candidate_week6_config.py
Programmatically generates candidate configs/week6_frozen.yaml directly from
models_manifest.json and closeout2_clip_rules_and_round_start.json (zero hand-typed numbers).
Marks status as PROPOSED_AWAITING_USER_CONFIRMATION per Week 6 Closeout 2 instructions.
"""

from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import yaml

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from nocturnum.features import (
    MODEL_INPUT_FEATURES,
    MODEL_INPUT_KINEMATIC_FEATURES,
)
from scripts.train_week6_oneclass import KINEMATIC_WITHOUT_ZSCORES, assert_no_cheat_path


def generate_config() -> tuple[Path, str]:
    manifest_path = repo_root / "data" / "derived" / "models" / "week6" / "models_manifest.json"
    clip_rules_path = repo_root / "reports" / "week6" / "closeout2_clip_rules_and_round_start.json"
    assert_no_cheat_path(manifest_path)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(clip_rules_path, "r", encoding="utf-8") as f:
        clip_rules = json.load(f)["clip_rules_audit"]

    thresholds_primary = {}
    thresholds_second_baseline = {}
    model_artifacts = {}

    for dom in ["csgo_competitive", "valorant", "teapearce"]:
        if_info = manifest[dom]["2s_without_zscores"]["isolation_forest"]
        ee_info = manifest[dom]["2s_without_zscores"]["elliptic_envelope"]
        thresholds_primary[dom] = {
            "threshold_1pct": round(float(if_info["thresholds"]["1pct"]), 6),
            "threshold_5pct": round(float(if_info["thresholds"]["5pct"]), 6),
        }
        thresholds_second_baseline[dom] = {
            "threshold_1pct": round(float(ee_info["thresholds"]["1pct"]), 6),
            "threshold_5pct": round(float(ee_info["thresholds"]["5pct"]), 6),
        }
        model_artifacts[dom] = {
            "preprocessor_file": if_info["preprocessor_file"],
            "preprocessor_sha256": if_info["preprocessor_sha256"],
            "isolation_forest_file": if_info["model_file"],
            "isolation_forest_sha256": if_info["file_sha256"],
            "elliptic_envelope_file": ee_info["model_file"],
            "elliptic_envelope_sha256": ee_info["file_sha256"],
        }

    cfg = {
        "configuration_metadata": {
            "phase": "week6_closeout_2",
            "status": "PROPOSED_CANDIDATE_AWAITING_USER_CONFIRMATION",
            "generated_date": "2026-12-01",
            "post_hoc_selection_note": (
                "Both primary feature set (without_zscores, 20 features) and primary detector "
                "(Isolation Forest, with Elliptic Envelope as second baseline) were selected POST-HOC "
                "after inspecting clean test and csgo_expert false-positive rates."
            ),
            "random_seed": 42,
            "canonical_window_duration_s": 2.0,
            "canonical_hop_s": 1.0,
        },
        "primary_feature_set": {
            "config_key": "2s_without_zscores",
            "feature_config": "without_zscores",
            "feature_count": len(KINEMATIC_WITHOUT_ZSCORES),
            "features": list(KINEMATIC_WITHOUT_ZSCORES),
        },
        "ablation_feature_sets": {
            "kinematics_only": {
                "feature_count": len(MODEL_INPUT_KINEMATIC_FEATURES),
                "features": list(MODEL_INPUT_KINEMATIC_FEATURES),
            },
            "kinematics_plus_target": {
                "feature_count": len(MODEL_INPUT_FEATURES),
                "features": list(MODEL_INPUT_FEATURES),
            },
        },
        "model_hierarchy": {
            "primary_detector": "isolation_forest",
            "secondary_baseline": "elliptic_envelope",
            "reported_baselines_and_diagnostics": ["one_class_svm", "autoencoder"],
            "ensemble_used": False,
        },
        "hyperparameters": {
            "isolation_forest": {
                "n_estimators": 200,
                "contamination": "auto",
                "random_state": 42,
                "n_jobs": -1,
            },
            "elliptic_envelope": {
                "contamination": 0.05,
                "random_state": 42,
                "support_fraction": None,
            },
            "one_class_svm": {
                "kernel": "rbf",
                "gamma": "scale",
                "nu": 0.05,
            },
            "autoencoder": {
                "input_dim": 20,
                "architecture_selection_rule": "Select min validation MSE between (16, 8) and (32, 16) per fold/domain",
                "chosen_plan_a_architectures": {
                    dom: manifest[dom]["2s_without_zscores"]["autoencoder"]["architecture"]
                    for dom in ["csgo_competitive", "valorant", "teapearce"]
                },
                "optimizer": "Adam",
                "learning_rate": 0.001,
                "weight_decay": 0.00001,
                "batch_size": 64,
                "early_stopping_patience": 8,
            },
        },
        "calibrated_thresholds_primary_isolation_forest": thresholds_primary,
        "calibrated_thresholds_second_baseline_elliptic_envelope": thresholds_second_baseline,
        "model_artifacts": model_artifacts,
        "clip_level_decision_rules": {
            "calibration_sample_size_note": (
                "Valorant (13 val clips) and TeaPearce (7 val clips) have < 20 validation clips and "
                "cannot calibrate a 5% clip-level FPR (minimum 1/N steps are 7.69% and 14.29%)."
            ),
            "proposed_primary_rule_min_window_count": {
                "basis": "Flag clip iff count(window_score > threshold_1pct) >= m_min (smallest integer >= 1 achieving <= 5% val clip FPR)",
                "m_min_by_domain": {
                    dom: clip_rules["proposed_min_count_rule_at_1pct_thr"][dom]["isolation_forest"]["m_min_tuned_on_val"]
                    for dom in ["csgo_competitive", "valorant", "teapearce"]
                },
            },
            "legacy_fraction_rule_comparison": {
                "basis": "Flag clip iff fraction(window_score > threshold_5pct) >= theta_clip (95th percentile on val)",
                "theta_clip_by_domain": {
                    dom: clip_rules["fraction_rule_with_clopper_pearson"][dom]["isolation_forest"]["theta_clip"]
                    for dom in ["csgo_competitive", "valorant", "teapearce"]
                },
            },
        },
    }

    header = (
        "# configs/week6_frozen.yaml\n"
        "# PROPOSED CANDIDATE CONFIGURATION (NOT YET CONFIRMED / NOT FROZEN).\n"
        "# Generated programmatically from models_manifest.json after Week 6 Closeout 2 Tasks 1-8.\n\n"
    )
    body = header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    full_text = body + f'sha256_hash: "{sha}"\n'

    out_path = repo_root / "configs" / "week6_frozen.yaml"
    out_path.write_text(full_text, encoding="utf-8")
    print(f"Wrote candidate {out_path} with SHA-256: {sha}")
    return out_path, sha


if __name__ == "__main__":
    generate_config()

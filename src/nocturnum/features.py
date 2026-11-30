"""src/nocturnum/features.py
Canonical definition of model-input feature lists and forbidden domain columns.
Ensures no domain-identifying shortcuts or metadata leak into modeling inputs.
"""

from __future__ import annotations

# 24 Tier-1 Kinematic Features (dimensionless ratios, standardized z-scores, rates)
MODEL_INPUT_KINEMATIC_FEATURES: list[str] = [
    # Log-ratios and accelerations
    "clip_log_jerk_over_vel_mean",
    "clip_log_jerk_over_vel_std",
    "clip_acc_mean",
    "clip_acc_std",
    "clip_acc_p95",
    "clip_jerk_mean",
    "clip_jerk_std",
    "clip_jerk_p95",
    # Peak and max over median ratios
    "clip_peak_over_med_mean",
    "clip_peak_over_med_p95",
    "clip_max_over_med",
    # Per-clip standardized kinematics (z-scores)
    "clip_zscore_vel_mean",
    "clip_zscore_vel_std",
    "clip_zscore_dx_mean",
    "clip_zscore_dy_mean",
    # Normalized displacement & magnitude
    "norm_med_dx_mean",
    "norm_med_dy_mean",
    "norm_mag_mean",
    "norm_mag_std",
    "norm_mag_p95",
    # Nominal angular speed (deg/s)
    "nominal_ang_speed_mean",
    "nominal_ang_speed_median",
    "nominal_ang_speed_p95",
    # Directional reversal rate (physical reversals per second)
    "reversal_rate_per_sec",
]

# 5 Missingness-Aware Target Features (evaluated strictly on target-present frames)
MODEL_INPUT_TARGET_FEATURES: list[str] = [
    "target_presence_share",
    "target_dist_mean_present",
    "target_dist_p95_present",
    "target_ang_speed_present",
    "nominal_target_ang_deg_mean",
]

# Complete list of features provided to machine learning models
MODEL_INPUT_FEATURES: list[str] = (
    MODEL_INPUT_KINEMATIC_FEATURES + MODEL_INPUT_TARGET_FEATURES
)

# Forbidden columns that MUST NOT appear in model inputs (domain shortcuts & leakages)
FORBIDDEN_DOMAIN_COLUMNS: list[str] = [
    "teammate_ambiguity",
    "fps",
    "resolution_group",
    "flow_estimator",
    "head_source_detected_frac",
    "head_source_estimated_frac",
    "head_source_none_frac",
]

# Metadata columns used for grouping, splitting, and debugging (never model inputs)
METADATA_COLUMNS: list[str] = [
    "clip_id",
    "source_stem",
    "domain",
    "game",
    "window_duration_s",
    "window_start_s",
    "window_end_s",
    "n_frames",
    "moving_fraction",
    "default_split",
    "lomo_fold1",
    "lomo_fold2",
    "lomo_fold3",
    "match_id",
    "round_id",
    "player_id",
]

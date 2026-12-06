import hashlib

yaml_content = '''# configs/week6_frozen.yaml
# CANDIDATE FROZEN CONFIGURATION FOR WEEK 6 CLOSEOUT (PROPOSED ONLY)
# AWAITING USER CONFIRMATION - DO NOT FREEZE OR GIT-TAG YET.
# Both feature set and detector were chosen POST-HOC after reviewing clean test and expert aim FPRs.

configuration_metadata:
  status: "candidate_proposed_unconfirmed"
  phase: "week6_closeout_2"
  date: "2026-12-01"
  post_hoc_selection_note: "Both primary feature set (without_zscores) and primary detector (Isolation Forest) were chosen post-hoc after inspecting clean test and expert false-positive rates. They were not pre-registered."
  random_seed: 42
  canonical_window_duration_s: 2.0
  canonical_hop_s: 1.0

primary_feature_set:
  name: "without_zscores"
  feature_count: 20
  features:
    - "clip_log_jerk_over_vel_mean"
    - "clip_log_jerk_over_vel_std"
    - "clip_acc_mean"
    - "clip_acc_std"
    - "clip_acc_p95"
    - "clip_jerk_mean"
    - "clip_jerk_std"
    - "clip_jerk_p95"
    - "clip_peak_over_med_mean"
    - "clip_peak_over_med_p95"
    - "clip_max_over_med"
    - "norm_med_dx_mean"
    - "norm_med_dy_mean"
    - "norm_mag_mean"
    - "norm_mag_std"
    - "norm_mag_p95"
    - "nominal_ang_speed_mean"
    - "nominal_ang_speed_median"
    - "nominal_ang_speed_p95"
    - "reversal_rate_per_sec"

reported_ablations:
  kinematics_only_24: "Full 24 kinematic features including 4 per-clip z-score standardized features"
  kinematics_plus_target_29: "24 kinematic features + 5 missingness-aware target dynamics features"
  windows_4s_comparison: "4.0s windows with 2.0s hop duration"

model_hierarchy:
  primary_detector: "isolation_forest"
  secondary_baseline: "elliptic_envelope"
  reported_baselines_and_diagnostics:
    - "one_class_svm"
    - "autoencoder"

hyperparameters:
  isolation_forest:
    n_estimators: 200
    contamination: "auto"
    random_state: 42
    n_jobs: -1
  elliptic_envelope:
    contamination: 0.05
    random_state: 42
    support_fraction: null
  one_class_svm:
    kernel: "rbf"
    gamma: "scale"
    nu: 0.05
  autoencoder:
    input_dim: 20
    architecture:
      hidden_dim: 32
      latent_dim: 16
    optimizer: "Adam"
    learning_rate: 0.001
    weight_decay: 0.00001
    batch_size: 64
    early_stopping_patience: 8

calibrated_thresholds:
  csgo_competitive:
    isolation_forest:
      threshold_1pct: 0.630085
      threshold_5pct: 0.554830
    elliptic_envelope:
      threshold_1pct: 22470.9797
      threshold_5pct: 5315.8776
  valorant:
    isolation_forest:
      threshold_1pct: 0.633187
      threshold_5pct: 0.578151
    elliptic_envelope:
      threshold_1pct: 691.1953
      threshold_5pct: 297.7017
  teapearce:
    isolation_forest:
      threshold_1pct: 0.552017
      threshold_5pct: 0.513905
    elliptic_envelope:
      threshold_1pct: 558.3013
      threshold_5pct: 292.4311

lomo_evaluation_csgo_20feat:
  isolation_forest:
    mean_fpr_1pct: 0.0121
    range_fpr_1pct: [0.0038, 0.0212]
    mean_fpr_5pct: 0.0527
    range_fpr_5pct: [0.0278, 0.0839]
  elliptic_envelope:
    mean_fpr_1pct: 0.0105
    range_fpr_1pct: [0.0022, 0.0203]
    mean_fpr_5pct: 0.0559
    range_fpr_5pct: [0.0316, 0.0810]
  one_class_svm:
    mean_fpr_1pct: 0.0185
    range_fpr_1pct: [0.0033, 0.0434]
    mean_fpr_5pct: 0.0509
    range_fpr_5pct: [0.0163, 0.0791]
  autoencoder:
    seed_42_mean_fpr_1pct: 0.0155
    seed_101_mean_fpr_1pct: 0.0090
    seed_2024_mean_fpr_1pct: 0.0109

clip_level_decision_rule:
  primary_fractional_rule:
    basis: "Fraction of windows exceeding threshold_5pct >= theta_clip"
    theta_clip:
      csgo_competitive: 0.1810
      valorant: 0.3333
      teapearce: 0.0780
    target_val_clip_fpr: 0.05
  proposed_stable_rule_min_m:
    basis: "Minimum M windows exceeding threshold_5pct"
    chosen_M:
      csgo_competitive: 5
    val_clip_fpr: 0.0595
    test_clip_fpr: 0.1087
    expert_clip_fpr: 0.0000
'''

h = hashlib.sha256(yaml_content.encode('utf-8')).hexdigest()
full_yaml = yaml_content + f'\nsha256_hash: "{h}"\n'
with open('configs/week6_frozen.yaml', 'w', encoding='utf-8') as f:
    f.write(full_yaml)
print('Updated configs/week6_frozen.yaml with sha256:', h)

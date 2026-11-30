"""scripts/generate_week4_demo_notebook.py
Generates notebooks/week4_clean_dataset_demo.ipynb.
"""

import json
import pathlib
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "week4_clean_dataset_demo.ipynb"

nb = new_notebook()

# Cell 1: Title and Overview
nb.cells.append(new_markdown_cell(
"""# Nocturnum — Week 4: Clean Window Dataset Demonstration & Domain Analysis

Welcome to the **Nocturnum Week 4 Demonstration Notebook**. This notebook inspects the finalized, quality-gated clean window datasets across all four project domains (CS:GO Competitive, CS:GO Expert, Valorant, and TeaPearce).

### Notebook Overview:
1. **Window Dataset Inspection:** Loading `windows_2s.parquet` (12,042 windows) and `windows_4s.parquet` (5,774 windows).
2. **Window Counts per Domain & Split:** Detailed breakdown across default Plan A and Leave-One-Match-Out (LOMO) cross-validation folds.
3. **Kinematic & Target Feature Distributions:** Empirical comparisons across games (log jerk/velocity, peak/median, reversal rates, target presence).
4. **Model-Input Feature Isolation:** Verification of the 29 approved model features and strict exclusion of domain shortcuts.
5. **Core Limitations & Domain Boundaries:** Why TeaPearce must be modelled per domain, single-player biases, and spectator exclusion.
6. **Decisions Needed Before Week 5:** Scope and planning for cheat dataset ingestion and baseline anomaly modeling.

> **Standing Policy:** Clean data exploration only. No model training is performed in Week 4.
"""
))

# Cell 2: Imports & Environment
nb.cells.append(new_code_cell(
"""import pathlib
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure repository root and src are importable
repo_root = pathlib.Path.cwd().resolve()
if repo_root.name == "notebooks":
    repo_root = repo_root.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

from nocturnum.features import (
    MODEL_INPUT_FEATURES,
    FORBIDDEN_DOMAIN_COLUMNS,
    METADATA_COLUMNS,
)

print(f"Repository Root: {repo_root}")
print(f"Total Approved Model-Input Features: {len(MODEL_INPUT_FEATURES)}")
print(f"Total Forbidden Domain Columns: {len(FORBIDDEN_DOMAIN_COLUMNS)}")
"""
))

# Cell 3: Load Data
nb.cells.append(new_code_cell(
"""# Load window datasets and summary report
p_2s = repo_root / "data" / "derived" / "windows" / "windows_2s.parquet"
p_4s = repo_root / "data" / "derived" / "windows" / "windows_4s.parquet"
p_summary = repo_root / "reports" / "week4" / "window_dataset_summary.json"

df_2s = pd.read_parquet(p_2s)
df_4s = pd.read_parquet(p_4s)

with p_summary.open("r", encoding="utf-8") as f:
    summary_data = json.load(f)

print(f"Loaded 2.0s Windows: {len(df_2s):,} rows across {df_2s['domain'].nunique()} domains")
print(f"Loaded 4.0s Windows: {len(df_4s):,} rows across {df_4s['domain'].nunique()} domains")
"""
))

# Cell 4: Markdown Section 1 - Window Counts
nb.cells.append(new_markdown_cell(
"""## 1. Window Counts per Domain and Split

The window datasets are partitioned with strict grouping to eliminate data leakage:
- **CS:GO Competitive:** Grouped by match lobby and player Steam ID. Plan A holds out Match 3 (`...174753`, 4 players) as Test, Match 2 (`...212855`, 6 players) as Val, and assigns Match 1 (`...101229`, 10 players) + Single Matches $S_1$ and $S_2$ to Train (12 players).
- **Valorant:** Grouped strictly by 8 temporal recording sessions (zero temporal leakage). Sessions 1–5 (59 clips) to Train, Sessions 6–7 (14 clips) to Val, Session 8 (53 clips) to Test.
- **TeaPearce:** Grouped strictly by file index across 45 files (Files 1–30 Train, 31–37 Val, 38–45 Test).
- **CS:GO Expert:** All 13 benchmark clips (34,268 frames) are marked `eval_only` (never in train/val).
"""
))

# Cell 5: Code - Split Tables
nb.cells.append(new_code_cell(
"""# Window counts per domain (2.0s windows)
print("=== 2.0-Second Windows Count by Domain ===")
print(df_2s['domain'].value_counts())

print("\\n=== Default Split (Plan A) Window Counts ===")
split_pivot = pd.crosstab(df_2s['domain'], df_2s['default_split'], margins=True)
display(split_pivot)

print("\\n=== CS:GO Competitive LOMO Folds (2.0s Windows) ===")
csgo_comp = df_2s[df_2s['domain'] == 'csgo_competitive']
lomo_df = pd.DataFrame({
    "Default Plan A": csgo_comp['default_split'].value_counts(),
    "LOMO Fold 1": csgo_comp['lomo_fold1'].value_counts(),
    "LOMO Fold 2": csgo_comp['lomo_fold2'].value_counts(),
    "LOMO Fold 3": csgo_comp['lomo_fold3'].value_counts(),
})
display(lomo_df)
"""
))

# Cell 6: Markdown Section 2 - Feature Distributions
nb.cells.append(new_markdown_cell(
"""## 2. Feature Distributions per Domain

Below we inspect the empirical distributions of key Tier-1 kinematic and target features across all domains. Notice:
1. `clip_log_jerk_over_vel_mean`: Highly stable across domains without near-zero epsilon degeneration.
2. `clip_peak_over_med_mean`: Reflects human flick-to-settle dynamics. Recomputed cleanly excluding spectator cuts.
3. `reversal_rate_per_sec`: Expressed in physical reversals per second (rate-invariant across 16, 32, and 60 fps).
4. `target_presence_share`: Shows target sparseness in Valorant (~8%) vs high density in CS:GO expert (~75%).
"""
))

# Cell 7: Code - Feature Summary Table
nb.cells.append(new_code_cell(
"""# Kinematic and Target Feature Summary Statistics by Domain
features_to_inspect = [
    "clip_log_jerk_over_vel_mean",
    "clip_peak_over_med_mean",
    "clip_max_over_med",
    "reversal_rate_per_sec",
    "nominal_ang_speed_mean",
    "target_presence_share",
]

feature_summary = df_2s.groupby("domain")[features_to_inspect].agg(["mean", "median", lambda x: np.nanpercentile(x, 95)])
feature_summary.columns = [f"{col}_{stat}" for col, stat in feature_summary.columns]
display(feature_summary.round(3))
"""
))

# Cell 8: Code - Distribution Visualizations
nb.cells.append(new_code_cell(
"""fig, axes = plt.subplots(2, 2, figsize=(14, 10))

domains = df_2s['domain'].unique()
colors = {'csgo_competitive': 'royalblue', 'csgo_expert': 'forestgreen', 'valorant': 'crimson', 'teapearce': 'darkorange'}

# 1. Log Jerk over Velocity
ax = axes[0, 0]
for d in domains:
    sub = df_2s[df_2s['domain'] == d]['clip_log_jerk_over_vel_mean'].dropna()
    ax.hist(sub, bins=30, alpha=0.5, density=True, label=d, color=colors.get(d))
ax.set_title("Distribution of Mean Log(Jerk/Velocity + 1)")
ax.set_xlabel("clip_log_jerk_over_vel_mean")
ax.set_ylabel("Density")
ax.legend()

# 2. Peak over Median
ax = axes[0, 1]
for d in domains:
    sub = df_2s[df_2s['domain'] == d]['clip_peak_over_med_mean'].dropna()
    sub_clipped = np.clip(sub, 0, 15)
    ax.hist(sub_clipped, bins=30, alpha=0.5, density=True, label=d, color=colors.get(d))
ax.set_title("Distribution of Peak-over-Median Ratio (Clipped at 15)")
ax.set_xlabel("clip_peak_over_med_mean")
ax.set_ylabel("Density")
ax.legend()

# 3. Reversal Rate per Second
ax = axes[1, 0]
for d in domains:
    sub = df_2s[df_2s['domain'] == d]['reversal_rate_per_sec'].dropna()
    ax.hist(sub, bins=30, alpha=0.5, density=True, label=d, color=colors.get(d))
ax.set_title("Directional Reversals per Second")
ax.set_xlabel("reversals / sec")
ax.set_ylabel("Density")
ax.legend()

# 4. Target Presence Share
ax = axes[1, 1]
for d in domains:
    sub = df_2s[df_2s['domain'] == d]['target_presence_share'].dropna()
    ax.hist(sub, bins=25, alpha=0.5, density=True, label=d, color=colors.get(d))
ax.set_title("Target Presence Fraction in 2s Window")
ax.set_xlabel("Fraction of Frames with Target Present")
ax.set_ylabel("Density")
ax.legend()

plt.tight_layout()
plt.show()
"""
))

# Cell 9: Markdown Section 3 - Feature Separation & Domain Shortcuts
nb.cells.append(new_markdown_cell(
"""## 3. Strict Model-Input Feature Separation

To prevent models from learning trivial domain shortcuts, all domain-identifying columns are forbidden from model training inputs.
- **Approved Model Features (29):** 24 Tier-1 Kinematic Invariants + 5 Missingness-Aware Target Dynamics.
- **Forbidden Columns (7):** `teammate_ambiguity`, `fps`, `resolution_group`, `flow_estimator`, `head_source_detected_frac`, `head_source_estimated_frac`, `head_source_none_frac`.
- **Metadata Columns (16):** Identifiers and split groupings used solely for pipeline management.
"""
))

# Cell 10: Code - Feature Validation
nb.cells.append(new_code_cell(
"""# Verify that none of the forbidden columns leak into MODEL_INPUT_FEATURES
leakage = set(MODEL_INPUT_FEATURES).intersection(set(FORBIDDEN_DOMAIN_COLUMNS))
print("Model Input Features Count:", len(MODEL_INPUT_FEATURES))
print("Forbidden Columns Leaked:", leakage)
assert len(leakage) == 0, f"ERROR: Leaked columns: {leakage}"

# List all 29 model-input features
print("\\nCanonical 29 Model-Input Features:")
for i, feat in enumerate(MODEL_INPUT_FEATURES, 1):
    print(f"  {i:02d}. {feat}")
"""
))

# Cell 11: Markdown Section 4 - Limitations
nb.cells.append(new_markdown_cell(
"""## 4. The Five Core Limitations of the Clean Dataset

1. **Single-Player Source Bias (Valorant & TeaPearce):**
   - Valorant (126 clips across 8 temporal sessions) was recorded from a single account/player. Multi-player generalization cannot be evaluated in clean Valorant.
   - TeaPearce (45 files) originates from a single expert subject on one hardware rig.
   - *Mitigation:* Multi-player generalization must be established within CS:GO Competitive (21 Steam IDs across 5 matches).
2. **Sparse Target Coverage in Valorant (~8.25% Presence):**
   - Across 143,180 frames, valid targets appear in only 8.25% of frames (2.47% detected + 5.78% estimated).
   - *Mitigation:* Enforce missingness-aware window features (`target_dist_mean_present` strictly on target-present frames; `NaN` if absent).
3. **Teammate vs. Enemy Ambiguity in CS:GO Competitive:**
   - Standard vision detectors cannot distinguish teammates from enemies from video frames alone.
   - *Mitigation:* Annotated with `teammate_ambiguity = True`. Enemy-aim baselines are anchored on `csgo_expert` and `valorant`.
4. **Unverified Event Alignment & Nominal Scale Calibration:**
   - CS:GO competitive clips are marked UNVERIFIED with nominal offset 0; no event-locked fire sync.
   - *Mitigation:* Models rely on scale-invariant within-clip dimensionless ratios rather than raw degrees/second.
5. **Clean Data Only (Zero Cheat Labels Yet):**
   - The Week 4 dataset contains clean human play only. No positive cheat labels exist yet.
   - *Mitigation:* Week 5 will introduce cheat ingestion and synthetic injection.
"""
))

# Cell 12: Markdown Section 5 - Domain Boundaries & Decisions
nb.cells.append(new_markdown_cell(
"""## 5. Domain Boundary Note & Decisions Needed Before Week 5

### TeaPearce Domain Boundary:
> **TeaPearce is a separate domain** (2D synthetic target clicking, 16 fps, 280x150, 0.032–0.035 deg/count empirical calibration). It **must be modelled per-domain** (or evaluated as an independent domain benchmark) and never naively pooled with 3D in-game tactical FPS video.

---

### Key Decisions Needed Before Week 5 Commences:
1. **Cheat Data Ingestion Strategy:**
   - Decision on sourcing real aimbot gameplay footage vs synthetically injected aimbot curves (e.g. constant velocity flicks, bezier smoothing, instant snap-to-target).
2. **Semi-Supervised / Anomaly vs Supervised Approach:**
   - Will Week 5 train unsupervised anomaly detectors (One-Class SVM, Isolation Forest, Autoencoders) on the clean dataset null distribution, or supervised binary classifiers on injected cheats?
3. **Window Duration Selection for Modeling:**
   - Choose whether 2.0s windows (higher temporal resolution, 12,042 windows) or 4.0s windows (longer context, 5,774 windows) will serve as the primary modeling window.
4. **Target Feature Missingness Handling:**
   - For tree models (LightGBM/XGBoost), native NaN handling will be used. For neural models, decide between zero-imputation with mask indicator or specialized temporal attention.
"""
))

with NB_PATH.open("w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Generated notebook successfully at: {NB_PATH}")

"""scripts/eval_week7_clean_and_diagnostics.py
Week 7 Part 3: Clean-only evaluation, shortcut checks, corrected-input expert diagnostic,
ablations, and top-scoring outlier contact sheets.

Strict guardrails:
- Zero cheat data touched (`assert_no_cheat_path` enforced).
- Evaluates each final model ONCE on each domain's clean test split and CS:GO LOMO folds.
- Uses CUDA GPU (`require_cuda_device()`); loads Week 7 weights via `weights_only=True`.
- Computes window-level and clip-level FPR with clip-level bootstrap 95% CIs
  (exact Clopper-Pearson 95% CI when flagged count is 0 or n).
- Runs Cadence-Leakage Probe on both sequence inputs and learned encoder embeddings.
- Runs Corrected-Input `csgo_expert` Diagnostic on BOTH frozen Week 6 models (on deduplicated
  `csgo_expert_dedup_windows_2s.parquet`) AND Week 7 sequence models (`30 Hz` and `16 Hz`).
- Generates trajectory + frame contact sheets for top-scoring clean test windows under
  `reports/week7/inspection/`.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import sys
import time
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.sequence_builder import assert_no_cheat_path
from nocturnum.sequence_models import (
    SequenceStandardScaler,
    build_sequence_model,
    require_cuda_device,
)
from scripts.train_week6_oneclass import compute_anomaly_scores as w6_compute_scores

SEQ_DIR = _REPO_ROOT / "data" / "derived" / "sequences"
W7_MODELS_DIR = _REPO_ROOT / "data" / "derived" / "models" / "week7"
W6_MODELS_DIR = _REPO_ROOT / "data" / "derived" / "models" / "week6"
REPORT_DIR = _REPO_ROOT / "reports" / "week7"
INSP_DIR = REPORT_DIR / "inspection"


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo * 100.0, 2), round(hi * 100.0, 2))


def clip_bootstrap_ci(
    clip_ids: np.ndarray,
    flagged: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Computes both window-level FPR (with clip-cluster bootstrap CI, or Clopper-Pearson at 0/n)
    and clip-level FPR (flagging a clip if >= 1 window flagged or via clip-share rule)."""
    n_w = len(flagged)
    k_w = int(np.sum(flagged))
    fpr_w = (k_w / float(n_w)) if n_w > 0 else 0.0

    df_tmp = pd.DataFrame({"clip_id": clip_ids, "flagged": flagged.astype(int)})
    grp = df_tmp.groupby("clip_id")["flagged"].agg(["sum", "count"]).reset_index()
    n_c = len(grp)
    # Clip-level bootstrap over clips for window FPR
    if k_w == 0 or k_w == n_w:
        ci_w = clopper_pearson_ci(k_w, n_w)
        ci_w_method = "clopper_pearson"
    else:
        rng = np.random.default_rng(seed)
        sums = grp["sum"].to_numpy(dtype=float)
        cnts = grp["count"].to_numpy(dtype=float)
        idx_mat = rng.integers(0, n_c, size=(n_boot, n_c))
        boot_fprs = sums[idx_mat].sum(axis=1) / np.maximum(cnts[idx_mat].sum(axis=1), 1.0)
        ci_w = (
            round(float(np.percentile(boot_fprs, 2.5)) * 100.0, 2),
            round(float(np.percentile(boot_fprs, 97.5)) * 100.0, 2),
        )
        ci_w_method = "clip_bootstrap"

    return {
        "n_windows": int(n_w),
        "flagged_windows": int(k_w),
        "window_fpr_pct": round(fpr_w * 100.0, 2),
        "window_ci95_pct": list(ci_w),
        "window_ci_method": ci_w_method,
        "n_clips": int(n_c),
    }


def evaluate_clip_rule(
    val_clip_ids: np.ndarray,
    val_flagged_5pct: np.ndarray,
    test_clip_ids: np.ndarray,
    test_flagged_5pct: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Calibrates clip-level threshold theta on clean validation (95th percentile of per-clip
    flagged fraction at the 5% window threshold, matching Week 6 Closeout 2) and evaluates once
    on test clips with bootstrap / Clopper-Pearson 95% CI."""
    v_df = pd.DataFrame({"clip_id": val_clip_ids, "f": val_flagged_5pct.astype(float)})
    v_rates = v_df.groupby("clip_id")["f"].mean().to_numpy()
    theta = float(np.quantile(v_rates, 0.95)) if len(v_rates) > 0 else 0.20

    t_df = pd.DataFrame({"clip_id": test_clip_ids, "f": test_flagged_5pct.astype(float)})
    t_rates = t_df.groupby("clip_id")["f"].mean().to_numpy()
    c_flags = (t_rates > theta).astype(int)
    n_c = len(c_flags)
    k_c = int(np.sum(c_flags))
    if k_c == 0 or k_c == n_c:
        ci_c = clopper_pearson_ci(k_c, n_c)
        method = "clopper_pearson"
    else:
        rng = np.random.default_rng(seed)
        idx_mat = rng.integers(0, n_c, size=(n_boot, n_c))
        b_rates = c_flags[idx_mat].mean(axis=1)
        ci_c = (
            round(float(np.percentile(b_rates, 2.5)) * 100.0, 2),
            round(float(np.percentile(b_rates, 97.5)) * 100.0, 2),
        )
        method = "clip_bootstrap"

    return {
        "val_clip_theta": round(theta, 4),
        "n_clips": int(n_c),
        "flagged_clips": int(k_c),
        "clip_fpr_pct": round((k_c / float(max(n_c, 1))) * 100.0, 2),
        "clip_ci95_pct": list(ci_c),
        "clip_ci_method": method,
    }


@torch.no_grad()
def score_and_encode_gpu(
    entry: dict,
    X_raw: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    pt_path = _REPO_ROOT / entry["weights_path"]
    assert_no_cheat_path(pt_path)
    scaler = SequenceStandardScaler.from_dict(entry["scaler"])
    X_s = scaler.transform(X_raw, use_mask=bool(entry["use_mask"]))

    model = build_sequence_model(
        entry["model_type"],
        int(entry["in_channels"]),
        int(entry["seq_len"]),
        int(entry["hidden_dim"]),
        int(entry["latent_dim"]),
    ).to(device)
    state = torch.load(pt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    scores_l, emb_l = [], []
    for start in range(0, len(X_s), batch_size):
        xb = torch.from_numpy(X_s[start : start + batch_size]).to(device, non_blocking=True)
        sc = model.loss_per_sample(xb)
        z = model.encode(xb)
        scores_l.append(sc.detach().cpu().numpy())
        emb_l.append(z.detach().cpu().numpy())
    return (
        np.concatenate(scores_l, axis=0).astype(np.float64),
        np.concatenate(emb_l, axis=0).astype(np.float32),
    )


def featurize_sequence_inputs(Xsub: np.ndarray) -> np.ndarray:
    v = Xsub[:, :, 2]
    vx = Xsub[:, :, 0]
    vy = Xsub[:, :, 1]
    m = Xsub[:, :, 3]
    dv = np.diff(v, axis=1)
    fft_mag = np.abs(np.fft.rfft(v - v.mean(axis=1, keepdims=True), axis=1))
    n_f = fft_mag.shape[1]
    hi_ratio = fft_mag[:, n_f // 2 :].sum(axis=1) / np.maximum(fft_mag.sum(axis=1), 1e-6)
    zero_frac = (v < 1.0).mean(axis=1)
    ac1 = np.array([np.corrcoef(r[:-1], r[1:])[0, 1] if r.std() > 1e-6 else 0.0 for r in v])
    ac2 = np.array([np.corrcoef(r[:-2], r[2:])[0, 1] if r.std() > 1e-6 else 0.0 for r in v])
    return np.column_stack(
        [
            v.mean(1),
            v.std(1),
            np.percentile(v, 95, axis=1),
            np.abs(dv).mean(1),
            np.abs(dv).std(1),
            vx.mean(1),
            vy.mean(1),
            m.mean(1),
            zero_frac,
            hi_ratio,
            np.nan_to_num(ac1),
            np.nan_to_num(ac2),
        ]
    )


def run_probe_cv(X_feat: np.ndarray, y: np.ndarray, groups: np.ndarray, binary: bool = True) -> dict:
    gkf = GroupKFold(n_splits=5)
    aucs, bacs = [], []
    for tr, te in gkf.split(X_feat, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        clf.fit(X_feat[tr], y[tr])
        if binary:
            pr = clf.predict_proba(X_feat[te])[:, 1]
            aucs.append(float(roc_auc_score(y[te], pr)))
            bacs.append(float(balanced_accuracy_score(y[te], pr >= 0.5)))
        else:
            bacs.append(float(balanced_accuracy_score(y[te], clf.predict(X_feat[te]))))
    return {
        "n_folds": len(bacs),
        "auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "balanced_accuracy": round(float(np.mean(bacs)), 4) if bacs else None,
    }


def eval_frozen_week6_on_expert_dedup(df_exp_dedup: pd.DataFrame, device: torch.device) -> dict:
    """Evaluates frozen Week 6 CS:GO 20-feature models (IF, EE, OCSVM, AE) on the
    corrected-input deduplicated `csgo_expert` diagnostic windows."""
    with (W6_MODELS_DIR / "models_manifest.json").open("r", encoding="utf-8") as f:
        w6_man = json.load(f)

    cfg_key = "2s_without_zscores"
    dom_dir = W6_MODELS_DIR / "csgo_competitive"
    preproc = joblib.load(dom_dir / f"preprocessor_{cfg_key}.joblib")
    cols = preproc["feature_cols"]
    X_scaled = preproc["scaler"].transform(df_exp_dedup[cols].values.astype(np.float32))
    clip_ids = df_exp_dedup["clip_id"].to_numpy()

    from scripts.train_week6_oneclass import MLPAutoencoder

    out = {}
    for mtype, fname in [
        ("isolation_forest", f"iso_forest_{cfg_key}.joblib"),
        ("elliptic_envelope", f"elliptic_env_{cfg_key}.joblib"),
        ("one_class_svm", f"ocsvm_{cfg_key}.joblib"),
        ("autoencoder", f"autoencoder_{cfg_key}.pt"),
    ]:
        t1 = float(w6_man["domains"]["csgo_competitive"][cfg_key][mtype]["val_thresholds"]["1pct"])
        t5 = float(w6_man["domains"]["csgo_competitive"][cfg_key][mtype]["val_thresholds"]["5pct"])
        m_path = dom_dir / fname
        if mtype == "autoencoder":
            state = torch.load(m_path, map_location=device, weights_only=True)
            model = MLPAutoencoder(
                state["encoder.0.weight"].shape[1],
                hidden_dim=state["encoder.0.weight"].shape[0],
                latent_dim=state["encoder.3.weight"].shape[0],
            ).to(device)
            model.load_state_dict(state)
            model.eval()
        else:
            model = joblib.load(m_path)

        scores = w6_compute_scores(mtype, model, X_scaled)
        out[mtype] = {
            "val_thresh_1pct": round(t1, 6),
            "val_thresh_5pct": round(t5, 6),
            "fpr_1pct": clip_bootstrap_ci(clip_ids, scores > t1),
            "fpr_5pct": clip_bootstrap_ci(clip_ids, scores > t5),
        }
    return out


def generate_outlier_contact_sheet(
    domain: str,
    model_type: str,
    top_rows: list[dict],
    X_seqs: np.ndarray,
    manifest_df: pd.DataFrame,
    out_png: pathlib.Path,
) -> list[dict]:
    """Generates a visual inspection sheet (angular velocity trajectory + 3 video frames
    per top-3 clean test outlier window) for human/agent artifact inspection."""
    n_top = len(top_rows)
    fig, axes = plt.subplots(n_top, 4, figsize=(16, 3.6 * n_top))
    if n_top == 1:
        axes = np.expand_dims(axes, axis=0)

    inspected_meta = []
    for r_idx, info in enumerate(top_rows):
        seq = X_seqs[info["global_idx"]]  # (T, 4)
        t_axis = np.linspace(0.0, 2.0, seq.shape[0])

        ax_tr = axes[r_idx, 0]
        ax_tr.plot(t_axis, seq[:, 0], label="vx (deg/s)", linewidth=1.2)
        ax_tr.plot(t_axis, seq[:, 1], label="vy (deg/s)", linewidth=1.2)
        ax_tr.plot(t_axis, seq[:, 2], label="|v| (deg/s)", linewidth=1.4, color="black")
        ax_tr.set_title(
            f"#{r_idx+1} score={info['score']:.3f} (t1={info['t1']:.3f})\n"
            f"{info['source_stem'][:28]} [{info['window_start_s']:.1f}s]",
            fontsize=8.5,
        )
        ax_tr.set_xlabel("t (s)", fontsize=8)
        ax_tr.set_ylabel("deg/s", fontsize=8)
        ax_tr.legend(fontsize=7, loc="upper right")
        ax_tr.grid(alpha=0.3)

        # Grab 3 frames (start, mid, end) from source video if available (TeaPearce HDF5 handled via h5py)
        stem = info["source_stem"]
        ws = float(info["window_start_s"])
        frames_rgb = []
        if domain == "teapearce":
            import h5py
            hp = _REPO_ROOT / "dataset_aim_expert" / f"{stem}.hdf5"
            if hp.is_file():
                with h5py.File(str(hp), "r") as hf:
                    for dt_off in (0.2, 1.0, 1.8):
                        f_i = max(0, int(round((ws + dt_off) * 16.0)))
                        k_name = f"frame_{f_i}_x"
                        if k_name in hf:
                            fr = hf[k_name][:]
                            frames_rgb.append((dt_off, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        else:
            m_sub = manifest_df[manifest_df["video_path"].str.contains(stem, regex=False)]
            if len(m_sub) > 0:
                vp = m_sub.iloc[0]["video_path"]
                cap = cv2.VideoCapture(str(vp))
                fps = float(cap.get(cv2.CAP_PROP_FPS)) or (32.0 if "csgo" in domain else 60.0)
                for dt_off in (0.2, 1.0, 1.8):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round((ws + dt_off) * fps))))
                    ret, fr = cap.read()
                    if ret and fr is not None:
                        frames_rgb.append((dt_off, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                cap.release()

        for f_col in range(3):
            ax_im = axes[r_idx, f_col + 1]
            if f_col < len(frames_rgb):
                dt_off, im = frames_rgb[f_col]
                ax_im.imshow(im)
                ax_im.set_title(f"t = {ws + dt_off:.2f}s", fontsize=8)
            else:
                ax_im.text(0.5, 0.5, "Frame unavailable", ha="center", va="center")
            ax_im.axis("off")

        inspected_meta.append(
            {
                "rank": r_idx + 1,
                "clip_id": info["clip_id"],
                "source_stem": stem,
                "window_start_s": ws,
                "score": round(float(info["score"]), 5),
                "val_thresh_1pct": round(float(info["t1"]), 5),
                "peak_ang_speed_deg_s": round(float(seq[:, 2].max()), 2),
                "mean_ang_speed_deg_s": round(float(seq[:, 2].mean()), 2),
                "moving_mask_frac": round(float(seq[:, 3].mean()), 3),
                "capture_dup_frac": round(float(info["capture_dup_frac"]), 4),
            }
        )

    fig.suptitle(f"Week 7 Top-3 Clean Test Windows — {domain} ({model_type}, 2s @ 30 Hz)", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return inspected_meta


def main() -> None:
    t0 = time.time()
    device = require_cuda_device()
    print(f"Week 7 Part 3 Evaluation on GPU: {torch.cuda.get_device_name(0)}", flush=True)

    with (W7_MODELS_DIR / "models_manifest_week7.json").open("r", encoding="utf-8") as f:
        man = json.load(f)
    models_by_key = {m["run_key"]: m for m in man["models"]}

    X_2s_30 = np.load(SEQ_DIR / "sequences_2s_30hz.npz")["X"]
    meta_2s_30 = pd.read_parquet(SEQ_DIR / "meta_2s_30hz.parquet")
    X_4s_30 = np.load(SEQ_DIR / "sequences_4s_30hz.npz")["X"]
    meta_4s_30 = pd.read_parquet(SEQ_DIR / "meta_4s_30hz.parquet")
    X_2s_16 = np.load(SEQ_DIR / "sequences_2s_16hz.npz")["X"]
    meta_2s_16 = pd.read_parquet(SEQ_DIR / "meta_2s_16hz.parquet")

    # 1. Primary 2s @ 30 Hz Clean Test Evaluation (3 seeds per model per domain)
    print("\n=== [1/6] Primary 2s @ 30 Hz Clean Test Evaluation (3 Seeds) ===", flush=True)
    primary_test_results = {}
    cached_test_scores_seed42 = {}
    cached_embeddings_seed42 = {}

    for dom in ("csgo_competitive", "valorant", "teapearce"):
        primary_test_results[dom] = {}
        d_m = (meta_2s_30["domain"] == dom).to_numpy()
        va_m = d_m & (meta_2s_30["default_split"] == "val").to_numpy()
        te_m = d_m & (meta_2s_30["default_split"] == "test").to_numpy()
        va_cids = meta_2s_30.loc[va_m, "clip_id"].to_numpy()
        te_cids = meta_2s_30.loc[te_m, "clip_id"].to_numpy()

        for mtype in ("cnn_ae", "gru_ae", "transformer_pred"):
            seed_res = {}
            for sd in (42, 101, 2024):
                rk = f"{dom}__2s_30hz__with_mask__default_split__{mtype}__seed{sd}"
                entry = models_by_key[rk]
                va_sc, _ = score_and_encode_gpu(entry, X_2s_30[va_m], device)
                te_sc, _ = score_and_encode_gpu(entry, X_2s_30[te_m], device)
                t1, t5 = float(entry["val_thresh_1pct"]), float(entry["val_thresh_5pct"])

                w1 = clip_bootstrap_ci(te_cids, te_sc > t1)
                w5 = clip_bootstrap_ci(te_cids, te_sc > t5)
                c_rule = evaluate_clip_rule(va_cids, va_sc > t5, te_cids, te_sc > t5)

                seed_res[str(sd)] = {
                    "val_thresh_1pct": t1,
                    "val_thresh_5pct": t5,
                    "fpr_1pct": w1,
                    "fpr_5pct": w5,
                    "clip_rule": c_rule,
                }
                if sd == 42:
                    cached_test_scores_seed42[(dom, mtype)] = (te_m, te_sc, t1, t5)
                    # Encode full domain for cadence-leakage probe
                    _, emb_all = score_and_encode_gpu(entry, X_2s_30[d_m], device)
                    cached_embeddings_seed42[(dom, mtype)] = emb_all

            f1_vals = [seed_res[str(s)]["fpr_1pct"]["window_fpr_pct"] for s in (42, 101, 2024)]
            f5_vals = [seed_res[str(s)]["fpr_5pct"]["window_fpr_pct"] for s in (42, 101, 2024)]
            primary_test_results[dom][mtype] = {
                "size_name": models_by_key[f"{dom}__2s_30hz__with_mask__default_split__{mtype}__seed42"]["size_name"],
                "seeds": seed_res,
                "seed_mean_fpr_1pct": round(float(np.mean(f1_vals)), 2),
                "seed_range_fpr_1pct": [round(min(f1_vals), 2), round(max(f1_vals), 2)],
                "seed_mean_fpr_5pct": round(float(np.mean(f5_vals)), 2),
                "seed_range_fpr_5pct": [round(min(f5_vals), 2), round(max(f5_vals), 2)],
            }
            print(
                f"  {dom:16} | {mtype:16} | @1% mean={np.mean(f1_vals):.2f}% {primary_test_results[dom][mtype]['seed_range_fpr_1pct']} | "
                f"@5% mean={np.mean(f5_vals):.2f}% | clip(s42)={seed_res['42']['clip_rule']['clip_fpr_pct']:.2f}%",
                flush=True,
            )

    # 2. CS:GO Competitive LOMO Folds (Folds 1, 2, 3 x 3 Seeds)
    print("\n=== [2/6] CS:GO Competitive LOMO Evaluation (Folds 1-3 x 3 Seeds) ===", flush=True)
    lomo_results = {}
    d_cs = (meta_2s_30["domain"] == "csgo_competitive").to_numpy()
    for mtype in ("cnn_ae", "gru_ae", "transformer_pred"):
        lomo_results[mtype] = {"by_seed": {}}
        all_s_means_1, all_s_means_5 = [], []
        for sd in (42, 101, 2024):
            fold_fpr1, fold_fpr5 = [], []
            fold_details = {}
            for f_idx, f_col in enumerate(("default_split", "lomo_fold2", "lomo_fold3"), start=1):
                rk = f"csgo_competitive__2s_30hz__with_mask__{f_col}__{mtype}__seed{sd}"
                entry = models_by_key[rk]
                col_meta = "lomo_fold1" if f_idx == 1 else f_col
                te_m = d_cs & (meta_2s_30[col_meta] == "test").to_numpy()
                te_sc, _ = score_and_encode_gpu(entry, X_2s_30[te_m], device)
                t1, t5 = float(entry["val_thresh_1pct"]), float(entry["val_thresh_5pct"])
                te_cids = meta_2s_30.loc[te_m, "clip_id"].to_numpy()
                r1 = clip_bootstrap_ci(te_cids, te_sc > t1)
                r5 = clip_bootstrap_ci(te_cids, te_sc > t5)
                fold_fpr1.append(r1["window_fpr_pct"])
                fold_fpr5.append(r5["window_fpr_pct"])
                fold_details[f"fold{f_idx}"] = {"fpr_1pct": r1, "fpr_5pct": r5}
            m1, m5 = round(float(np.mean(fold_fpr1)), 2), round(float(np.mean(fold_fpr5)), 2)
            all_s_means_1.append(m1)
            all_s_means_5.append(m5)
            lomo_results[mtype]["by_seed"][str(sd)] = {
                "folds": fold_details,
                "lomo_mean_fpr_1pct": m1,
                "lomo_range_fpr_1pct": [round(min(fold_fpr1), 2), round(max(fold_fpr1), 2)],
                "lomo_mean_fpr_5pct": m5,
                "lomo_range_fpr_5pct": [round(min(fold_fpr5), 2), round(max(fold_fpr5), 2)],
            }
        lomo_results[mtype]["overall_3seed_mean_fpr_1pct"] = round(float(np.mean(all_s_means_1)), 2)
        lomo_results[mtype]["overall_3seed_mean_fpr_5pct"] = round(float(np.mean(all_s_means_5)), 2)
        print(
            f"  LOMO {mtype:16} | s42 @1%={lomo_results[mtype]['by_seed']['42']['lomo_mean_fpr_1pct']:.2f}% "
            f"{lomo_results[mtype]['by_seed']['42']['lomo_range_fpr_1pct']} | 3-seed mean @1%={lomo_results[mtype]['overall_3seed_mean_fpr_1pct']:.2f}%",
            flush=True,
        )

    # 3. Ablations (seed=42): 4s_30hz, 2s_30hz without_mask, 2s_16hz
    print("\n=== [3/6] Ablations: 4s@30Hz, 2s@30Hz (no mask), 2s@16Hz ===", flush=True)
    ablation_results = {}
    for ab_name, tag, X_arr, meta_df, m_lbl in [
        ("4s_30hz_with_mask", "4s_30hz", X_4s_30, meta_4s_30, "with_mask"),
        ("2s_30hz_without_mask", "2s_30hz", X_2s_30, meta_2s_30, "without_mask"),
        ("2s_16hz_with_mask", "2s_16hz", X_2s_16, meta_2s_16, "with_mask"),
    ]:
        ablation_results[ab_name] = {}
        for dom in ("csgo_competitive", "valorant", "teapearce"):
            ablation_results[ab_name][dom] = {}
            d_m = (meta_df["domain"] == dom).to_numpy()
            te_m = d_m & (meta_df["default_split"] == "test").to_numpy()
            te_cids = meta_df.loc[te_m, "clip_id"].to_numpy()
            for mtype in ("cnn_ae", "gru_ae", "transformer_pred"):
                rk = f"{dom}__{tag}__{m_lbl}__default_split__{mtype}__seed42"
                entry = models_by_key[rk]
                te_sc, _ = score_and_encode_gpu(entry, X_arr[te_m], device)
                t1, t5 = float(entry["val_thresh_1pct"]), float(entry["val_thresh_5pct"])
                ablation_results[ab_name][dom][mtype] = {
                    "fpr_1pct": clip_bootstrap_ci(te_cids, te_sc > t1),
                    "fpr_5pct": clip_bootstrap_ci(te_cids, te_sc > t5),
                }

    # 4. Cadence-Leakage Probe (Inputs AND Learned Embeddings, Clean Data Only)
    print("\n=== [4/6] Cadence-Leakage Probe (Inputs & Learned Embeddings) ===", flush=True)
    cadence_probe = {}
    for dom in ("csgo_competitive", "valorant", "teapearce"):
        d_m = (meta_2s_30["domain"] == dom).to_numpy()
        md = meta_2s_30.loc[d_m].reset_index(drop=True)
        X_in_30 = featurize_sequence_inputs(X_2s_30[d_m])
        X_in_16 = featurize_sequence_inputs(X_2s_16[d_m])
        y_pd = md["pulldown_present"].to_numpy()
        c_grp = md["clip_id"].to_numpy()

        dom_probe = {
            "pulldown_positive_share": round(float(y_pd.mean()), 4),
            "input_30hz_pulldown": run_probe_cv(X_in_30, y_pd, c_grp, binary=True),
            "input_16hz_pulldown": run_probe_cv(X_in_16, y_pd, c_grp, binary=True),
            "embeddings_30hz_pulldown": {},
        }
        for mtype in ("cnn_ae", "gru_ae", "transformer_pred"):
            emb = cached_embeddings_seed42[(dom, mtype)]
            dom_probe["embeddings_30hz_pulldown"][mtype] = run_probe_cv(emb, y_pd, c_grp, binary=True)

        if dom == "csgo_competitive":
            top3 = md["match_id"].value_counts().head(3).index.tolist()
            msk = md["match_id"].isin(top3).to_numpy()
            ym = md.loc[msk, "match_id"].to_numpy()
            gm = md.loc[msk, "clip_id"].to_numpy()
            dom_probe["source_group_chance"] = 0.3333
            dom_probe["input_30hz_source_group"] = run_probe_cv(X_in_30[msk], ym, gm, binary=False)
            dom_probe["input_16hz_source_group"] = run_probe_cv(X_in_16[msk], ym, gm, binary=False)
            dom_probe["embeddings_30hz_source_group"] = {
                mtype: run_probe_cv(cached_embeddings_seed42[(dom, mtype)][msk], ym, gm, binary=False)
                for mtype in ("cnn_ae", "gru_ae", "transformer_pred")
            }
        elif dom == "valorant":
            ym = md["default_split"].to_numpy()
            dom_probe["source_group_chance"] = 0.3333
            dom_probe["input_30hz_source_group"] = run_probe_cv(X_in_30, ym, c_grp, binary=False)
            dom_probe["input_16hz_source_group"] = run_probe_cv(X_in_16, ym, c_grp, binary=False)
            dom_probe["embeddings_30hz_source_group"] = {
                mtype: run_probe_cv(cached_embeddings_seed42[(dom, mtype)], ym, c_grp, binary=False)
                for mtype in ("cnn_ae", "gru_ae", "transformer_pred")
            }
        cadence_probe[dom] = dom_probe
        print(
            f"  Probe {dom:16} | Input30 pulldown AUROC={dom_probe['input_30hz_pulldown']['auroc']} | "
            f"Emb AUROC: cnn={dom_probe['embeddings_30hz_pulldown']['cnn_ae']['auroc']}, "
            f"gru={dom_probe['embeddings_30hz_pulldown']['gru_ae']['auroc']}, "
            f"tr={dom_probe['embeddings_30hz_pulldown']['transformer_pred']['auroc']}",
            flush=True,
        )

    # 5. Corrected-Input `csgo_expert` Diagnostic (Week 6 Frozen Models + Week 7 30Hz & 16Hz Models)
    print("\n=== [5/6] Corrected-Input csgo_expert Diagnostic (Dedup ~16-18 Hz) ===", flush=True)
    df_exp_dedup = pd.read_parquet(SEQ_DIR / "csgo_expert_dedup_windows_2s.parquet")
    w6_exp_diag = eval_frozen_week6_on_expert_dedup(df_exp_dedup, device)

    exp_m30 = (meta_2s_30["domain"] == "csgo_expert").to_numpy()
    exp_cids = meta_2s_30.loc[exp_m30, "clip_id"].to_numpy()
    w7_exp_diag_30 = {}
    w7_exp_diag_16 = {}
    for mtype in ("cnn_ae", "gru_ae", "transformer_pred"):
        e30 = models_by_key[f"csgo_competitive__2s_30hz__with_mask__default_split__{mtype}__seed42"]
        sc30, _ = score_and_encode_gpu(e30, X_2s_30[exp_m30], device)
        w7_exp_diag_30[mtype] = {
            "fpr_1pct": clip_bootstrap_ci(exp_cids, sc30 > float(e30["val_thresh_1pct"])),
            "fpr_5pct": clip_bootstrap_ci(exp_cids, sc30 > float(e30["val_thresh_5pct"])),
        }
        e16 = models_by_key[f"csgo_competitive__2s_16hz__with_mask__default_split__{mtype}__seed42"]
        sc16, _ = score_and_encode_gpu(e16, X_2s_16[exp_m30], device)
        w7_exp_diag_16[mtype] = {
            "fpr_1pct": clip_bootstrap_ci(exp_cids, sc16 > float(e16["val_thresh_1pct"])),
            "fpr_5pct": clip_bootstrap_ci(exp_cids, sc16 > float(e16["val_thresh_5pct"])),
        }
        print(
            f"  Expert Diag {mtype:16} | 30Hz @1%={w7_exp_diag_30[mtype]['fpr_1pct']['window_fpr_pct']:.2f}% "
            f"@5%={w7_exp_diag_30[mtype]['fpr_5pct']['window_fpr_pct']:.2f}% | "
            f"16Hz @1%={w7_exp_diag_16[mtype]['fpr_1pct']['window_fpr_pct']:.2f}%",
            flush=True,
        )
    print(
        f"  Expert Diag Frozen W6 (dedup 20-feat): IF @1%={w6_exp_diag['isolation_forest']['fpr_1pct']['window_fpr_pct']:.2f}%, "
        f"EE @1%={w6_exp_diag['elliptic_envelope']['fpr_1pct']['window_fpr_pct']:.2f}%, "
        f"OCSVM @1%={w6_exp_diag['one_class_svm']['fpr_1pct']['window_fpr_pct']:.2f}%, "
        f"AE @1%={w6_exp_diag['autoencoder']['fpr_1pct']['window_fpr_pct']:.2f}%",
        flush=True,
    )

    # 6. Top-Scoring Clean Test Windows Contact Sheets (Transformer Forecaster seed=42 per domain)
    print("\n=== [6/6] Generating Top-3 Clean Test Outlier Contact Sheets ===", flush=True)
    manifest_vid = pd.read_csv(_REPO_ROOT / "data" / "derived" / "manifest.csv")
    outlier_sheets = {}
    for dom in ("csgo_competitive", "valorant", "teapearce"):
        te_m, te_sc, t1, _ = cached_test_scores_seed42[(dom, "transformer_pred")]
        te_global_idx = np.where(te_m)[0]
        top3_local = np.argsort(te_sc)[::-1][:3]
        top_rows = []
        for li in top3_local:
            gi = int(te_global_idx[li])
            mr = meta_2s_30.iloc[gi]
            top_rows.append(
                {
                    "global_idx": gi,
                    "clip_id": str(mr["clip_id"]),
                    "source_stem": str(mr["source_stem"]),
                    "window_start_s": float(mr["window_start_s"]),
                    "capture_dup_frac": float(mr["capture_dup_frac"]),
                    "score": float(te_sc[li]),
                    "t1": float(t1),
                }
            )
        png_path = INSP_DIR / f"top3_outliers_{dom}_transformer_pred.png"
        outlier_sheets[dom] = {
            "png_path": str(png_path),
            "windows": generate_outlier_contact_sheet(
                dom, "transformer_pred", top_rows, X_2s_30, manifest_vid, png_path
            ),
        }

    out_payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "disclaimer": "WEEK 7 CLEAN-ONLY EVALUATION & DIAGNOSTICS — ZERO CHEAT DATA TOUCHED; NO DETECTION CLAIMS.",
        "primary_test_2s_30hz": primary_test_results,
        "csgo_lomo_2s_30hz": lomo_results,
        "ablations_seed42": ablation_results,
        "cadence_leakage_probe": cadence_probe,
        "corrected_input_csgo_expert_diagnostic": {
            "effective_unique_fps_note": "13/13 csgo_expert clips are 16-in-32 half-rate telecine (effective unique rate 16.56-18.12 Hz, median 18.12 Hz). Labelled a diagnostic ONLY, never used for model selection.",
            "frozen_week6_models_on_dedup_20feat": w6_exp_diag,
            "week7_models_30hz_seed42": w7_exp_diag_30,
            "week7_models_16hz_seed42": w7_exp_diag_16,
        },
        "top_outlier_inspection": outlier_sheets,
    }
    out_json = REPORT_DIR / "part03_eval_and_diagnostics.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved complete Part 3 evaluation & diagnostics -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

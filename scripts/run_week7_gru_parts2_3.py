"""scripts/run_week7_gru_parts2_3.py
Executes Week 7 Part 2 & Part 3 using the single SmallGRUAutoencoder architecture
(1-layer unidirectional GRU encoder h=16 -> bottleneck z=8 -> 1-layer GRU decoder h=16
with fixed sinusoidal schedule, no skip/teacher forcing, MSE on [vx, vy, mag]).

Run order:
1. Primary (2s, 30 Hz, no-mask) seed 42 per domain -> freeze val thresholds -> run Cadence Probe
   BEFORE opening any clean test split.
2. Fit primary with seeds 43 & 44.
3. One-factor comparisons at seed 42: 4s (30 Hz, no-mask), with-mask (2s, 30 Hz), 16 Hz (2s, no-mask);
   recheck cadence probe on with-mask and 16 Hz.
4. CS:GO LOMO folds (1, 2, 3) with primary config at seed 42 (scaler/model/thresholds fit per fold).
5. Clean test evaluation ONCE per frozen model + clip-level bootstrap / exact binomial CIs +
   non-pickle Week 6 JSON comparison + corrected-input csgo_expert diagnostic + top-3 contact sheets.

Strictly clean-only: zero cheat data touched, zero pickle/joblib loading.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import sys
import time
import cv2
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
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.sequence_builder import assert_no_cheat_path
from nocturnum.sequence_models import (
    SequenceStandardScaler,
    SmallGRUAutoencoder,
    require_cuda_device,
    set_deterministic_seed,
)

SEQ_DIR = _REPO_ROOT / "data" / "derived" / "sequences"
OUT_MODELS_DIR = _REPO_ROOT / "data" / "derived" / "models" / "week7_gru"
REPORT_DIR = _REPO_ROOT / "reports" / "week7"
INSP_DIR = REPORT_DIR / "inspection"

DOMAINS = ("csgo_competitive", "valorant", "teapearce")
LR = 0.001
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5
HIDDEN_DIM = 16
LATENT_DIM = 8

# Predefined cadence-probe criterion (set before running any probe)
PROBE_NEAR_CHANCE_MAX_AUROC = 0.65
PROBE_NEAR_CHANCE_MAX_BALACC = 0.62
PROBE_MIN_CLIPS_PER_CLASS = 10


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def score_and_encode(
    model: SmallGRUAutoencoder,
    X_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    sc_l, z_l = [], []
    for i in range(0, len(X_scaled), batch_size):
        xb = torch.from_numpy(X_scaled[i : i + batch_size]).to(device, non_blocking=True)
        sc_l.append(model.loss_per_sample(xb).detach().cpu().numpy())
        z_l.append(model.encode(xb).detach().cpu().numpy())
    return (
        np.concatenate(sc_l, axis=0).astype(np.float64),
        np.concatenate(z_l, axis=0).astype(np.float32),
    )


def train_gru_ae(
    X_train_raw: np.ndarray,
    X_val_raw: np.ndarray,
    use_mask: bool,
    seed: int,
    device: torch.device,
) -> dict:
    set_deterministic_seed(seed)
    scaler = SequenceStandardScaler().fit(X_train_raw)
    X_tr = scaler.transform(X_train_raw, use_mask=use_mask)
    X_va = scaler.transform(X_val_raw, use_mask=use_mask)

    in_ch = X_tr.shape[2]
    seq_len = X_tr.shape[1]
    model = SmallGRUAutoencoder(in_ch, seq_len, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=g,
        drop_last=False,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    best_val = float("inf")
    best_state = None
    best_ep = 0
    bad = 0
    epochs_ran = 0

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        epochs_ran = ep
        model.train()
        for (xb,) in loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = model.loss_per_sample(xb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        va_sc, _ = score_and_encode(model, X_va, device)
        v_loss = float(np.mean(va_sc))
        if v_loss < best_val - 1e-6:
            best_val = v_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    fit_s = round(time.time() - t0, 2)
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)

    assert best_state is not None
    model.load_state_dict(best_state)
    val_scores, _ = score_and_encode(model, X_va, device)
    n_val = len(val_scores)
    # Quantile & tie-handling rule: numpy quantile method='higher', strict flag rule `score > tau`
    tau_1 = float(np.quantile(val_scores, 0.99, method="higher"))
    tau_5 = float(np.quantile(val_scores, 0.95, method="higher"))
    ach_1 = round(float(np.mean(val_scores > tau_1)) * 100.0, 2)
    ach_5 = round(float(np.mean(val_scores > tau_5)) * 100.0, 2)
    low_res_flag = bool(n_val < 500)

    return {
        "model": model,
        "state_dict": best_state,
        "scaler": scaler,
        "val_scores": val_scores,
        "meta": {
            "in_channels": in_ch,
            "seq_len": seq_len,
            "hidden_dim": HIDDEN_DIM,
            "latent_dim": LATENT_DIM,
            "n_params": int(n_params),
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "epochs_ran": int(epochs_ran),
            "best_epoch": int(best_ep),
            "best_val_loss": round(best_val, 6),
            "n_train": int(len(X_tr)),
            "n_val": int(n_val),
            "quantile_rule": "np.quantile(val_scores, q, method='higher'); flag iff score > tau",
            "val_thresh_1pct": round(tau_1, 6),
            "val_thresh_5pct": round(tau_5, 6),
            "achieved_val_fpr_1pct": ach_1,
            "achieved_val_fpr_5pct": ach_5,
            "low_resolution_threshold_flag": low_res_flag,
            "fit_seconds": fit_s,
            "peak_gpu_mb": peak_mb,
            "scaler": scaler.to_dict(),
        },
    }


def save_ckpt(run_key: str, res: dict) -> dict:
    OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pt_p = OUT_MODELS_DIR / f"{run_key}.pt"
    js_p = OUT_MODELS_DIR / f"{run_key}.json"
    torch.save(res["state_dict"], pt_p)
    entry = {"run_key": run_key, "weights_path": str(pt_p.relative_to(_REPO_ROOT)), "weights_sha256": sha256_file(pt_p), **res["meta"]}
    with js_p.open("w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2)
    return entry


def featurize_inputs(Xsub: np.ndarray, use_mask: bool) -> np.ndarray:
    v = Xsub[:, :, 2]
    vx = Xsub[:, :, 0]
    vy = Xsub[:, :, 1]
    dv = np.diff(v, axis=1)
    fft_mag = np.abs(np.fft.rfft(v - v.mean(axis=1, keepdims=True), axis=1))
    nf = fft_mag.shape[1]
    hi_ratio = fft_mag[:, nf // 2 :].sum(axis=1) / np.maximum(fft_mag.sum(axis=1), 1e-6)
    zero_frac = (v < 1.0).mean(axis=1)
    ac1 = np.array([np.corrcoef(r[:-1], r[1:])[0, 1] if r.std() > 1e-6 else 0.0 for r in v])
    ac2 = np.array([np.corrcoef(r[:-2], r[2:])[0, 1] if r.std() > 1e-6 else 0.0 for r in v])
    cols = [v.mean(1), v.std(1), np.percentile(v, 95, axis=1), np.abs(dv).mean(1), np.abs(dv).std(1), vx.mean(1), vy.mean(1), zero_frac, hi_ratio, np.nan_to_num(ac1), np.nan_to_num(ac2)]
    if use_mask:
        cols.append(Xsub[:, :, 3].mean(1))
    return np.column_stack(cols)


def run_grouped_probe(X_f: np.ndarray, y: np.ndarray, clip_ids: np.ndarray, binary: bool = True) -> dict:
    # Check independent clip coverage per class
    df_c = pd.DataFrame({"c": clip_ids, "y": y}).drop_duplicates("c")
    cls_counts = df_c["y"].value_counts().to_dict()
    if len(cls_counts) < 2 or min(cls_counts.values()) < PROBE_MIN_CLIPS_PER_CLASS:
        return {
            "status": "UNCERTAIN",
            "reason": f"Insufficient independent clips per class ({cls_counts}; need >= {PROBE_MIN_CLIPS_PER_CLASS})",
            "auroc": None,
            "balanced_accuracy": None,
        }
    n_splits = min(5, int(min(cls_counts.values())))
    gkf = GroupKFold(n_splits=n_splits)
    aucs, bacs = [], []
    for tr, te in gkf.split(X_f, y, clip_ids):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        clf.fit(X_f[tr], y[tr])
        if binary:
            pr = clf.predict_proba(X_f[te])[:, 1]
            aucs.append(float(roc_auc_score(y[te], pr)))
            bacs.append(float(balanced_accuracy_score(y[te], pr >= 0.5)))
        else:
            bacs.append(float(balanced_accuracy_score(y[te], clf.predict(X_f[te]))))
    mean_auc = round(float(np.mean(aucs)), 4) if aucs else None
    mean_bac = round(float(np.mean(bacs)), 4) if bacs else None
    if binary:
        ok = (mean_auc is not None and mean_auc <= PROBE_NEAR_CHANCE_MAX_AUROC) and (mean_bac is not None and mean_bac <= PROBE_NEAR_CHANCE_MAX_BALACC)
        st = "PASS" if ok else "FAIL"
    else:
        chance = 1.0 / len(cls_counts)
        st = "PASS" if (mean_bac is not None and mean_bac <= chance + 0.12) else "FAIL"
    return {
        "status": st,
        "clips_per_class": {str(k): int(v) for k, v in cls_counts.items()},
        "auroc": mean_auc,
        "balanced_accuracy": mean_bac,
    }


def run_domain_cadence_probes(
    dom: str,
    X_dom: np.ndarray,
    meta_dom: pd.DataFrame,
    emb_dom: np.ndarray,
    use_mask: bool,
) -> dict:
    cids = meta_dom["clip_id"].to_numpy()
    y_pd = meta_dom["pulldown_present"].to_numpy()
    med_dup = float(meta_dom["capture_dup_frac"].median())
    y_bucket = (meta_dom["capture_dup_frac"].to_numpy() > med_dup).astype(int)

    X_in = featurize_inputs(X_dom, use_mask=use_mask)
    res = {
        "pulldown_present": {
            "chance": 0.50,
            "input": run_grouped_probe(X_in, y_pd, cids, binary=True),
            "embedding": run_grouped_probe(emb_dom, y_pd, cids, binary=True),
        },
        "dup_fraction_bucket": {
            "chance": 0.50,
            "median_split_threshold": round(med_dup, 4),
            "input": run_grouped_probe(X_in, y_bucket, cids, binary=True),
            "embedding": run_grouped_probe(emb_dom, y_bucket, cids, binary=True),
        },
    }
    if dom == "csgo_competitive":
        top3 = meta_dom["match_id"].value_counts().head(3).index.tolist()
        msk = meta_dom["match_id"].isin(top3).to_numpy()
        ym = meta_dom.loc[msk, "match_id"].to_numpy()
        cm = meta_dom.loc[msk, "clip_id"].to_numpy()
        res["source_identity"] = {
            "chance": 0.3333,
            "input": run_grouped_probe(X_in[msk], ym, cm, binary=False),
            "embedding": run_grouped_probe(emb_dom[msk], ym, cm, binary=False),
        }
    else:
        res["source_identity"] = {
            "status": "UNCERTAIN",
            "reason": f"{dom} originates from a single player/capture rig (no independent known source identities).",
        }
    return res


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [0.0, 100.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo * 100.0, 2), round(hi * 100.0, 2)]


def eval_window_and_clip_fpr(
    val_cids: np.ndarray,
    val_scores: np.ndarray,
    test_cids: np.ndarray,
    test_scores: np.ndarray,
    tau_1: float,
    tau_5: float,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    def _w_stats(cids: np.ndarray, flagged: np.ndarray) -> dict:
        n_w, k_w = len(flagged), int(np.sum(flagged))
        df_t = pd.DataFrame({"c": cids, "f": flagged.astype(int)})
        grp = df_t.groupby("c")["f"].agg(["sum", "count"])
        n_c = len(grp)
        if k_w == 0 or k_w == n_w:
            ci = clopper_pearson_ci(k_w, n_w)
            meth = "exact_binomial"
        else:
            rng = np.random.default_rng(seed)
            sums, cnts = grp["sum"].to_numpy(float), grp["count"].to_numpy(float)
            im = rng.integers(0, n_c, size=(n_boot, n_c))
            bf = sums[im].sum(1) / np.maximum(cnts[im].sum(1), 1.0)
            ci = [round(float(np.percentile(bf, 2.5)) * 100.0, 2), round(float(np.percentile(bf, 97.5)) * 100.0, 2)]
            meth = "clip_bootstrap"
        return {
            "flagged": k_w,
            "total": n_w,
            "fpr_pct": round(k_w * 100.0 / max(n_w, 1), 2),
            "ci95_pct": ci,
            "ci_method": meth,
        }

    def _c_stats(v_f: np.ndarray, t_f: np.ndarray) -> dict:
        vr = pd.DataFrame({"c": val_cids, "f": v_f.astype(float)}).groupby("c")["f"].mean().to_numpy()
        theta = float(np.quantile(vr, 0.95, method="higher")) if len(vr) > 0 else 0.20
        tr = pd.DataFrame({"c": test_cids, "f": t_f.astype(float)}).groupby("c")["f"].mean().to_numpy()
        cf = (tr > theta).astype(int)
        n_c, k_c = len(cf), int(np.sum(cf))
        if k_c == 0 or k_c == n_c:
            ci = clopper_pearson_ci(k_c, n_c)
            meth = "exact_binomial"
        else:
            rng = np.random.default_rng(seed)
            im = rng.integers(0, n_c, size=(n_boot, n_c))
            bf = cf[im].mean(1)
            ci = [round(float(np.percentile(bf, 2.5)) * 100.0, 2), round(float(np.percentile(bf, 97.5)) * 100.0, 2)]
            meth = "clip_bootstrap"
        return {
            "val_clip_theta": round(theta, 4),
            "flagged_clips": k_c,
            "total_clips": n_c,
            "clip_fpr_pct": round(k_c * 100.0 / max(n_c, 1), 2),
            "ci95_pct": ci,
            "ci_method": meth,
        }

    return {
        "window_1pct": _w_stats(test_cids, test_scores > tau_1),
        "window_5pct": _w_stats(test_cids, test_scores > tau_5),
        "clip_1pct": _c_stats(val_scores > tau_1, test_scores > tau_1),
        "clip_5pct": _c_stats(val_scores > tau_5, test_scores > tau_5),
    }


def make_contact_sheet(
    domain: str,
    top_rows: list[dict],
    X_seqs: np.ndarray,
    manifest_df: pd.DataFrame,
    out_png: pathlib.Path,
) -> list[dict]:
    fig, axes = plt.subplots(len(top_rows), 4, figsize=(16, 3.5 * len(top_rows)))
    if len(top_rows) == 1:
        axes = np.expand_dims(axes, 0)
    out_meta = []
    for r_idx, info in enumerate(top_rows):
        seq = X_seqs[info["global_idx"]]
        t_ax = np.linspace(0.0, 2.0, seq.shape[0])
        ax = axes[r_idx, 0]
        ax.plot(t_ax, seq[:, 0], label="vx", lw=1.1)
        ax.plot(t_ax, seq[:, 1], label="vy", lw=1.1)
        ax.plot(t_ax, seq[:, 2], label="|v|", lw=1.4, color="black")
        ax.set_title(
            f"#{r_idx+1} MSE={info['score']:.3f} (t1={info['t1']:.3f})\n{info['source_stem'][:28]} [{info['window_start_s']:.1f}s]",
            fontsize=8.5,
        )
        ax.set_xlabel("t (s)", fontsize=8)
        ax.set_ylabel("deg/s", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)

        stem, ws = info["source_stem"], float(info["window_start_s"])
        frames_rgb = []
        if domain == "teapearce":
            import h5py
            hp = _REPO_ROOT / "dataset_aim_expert" / f"{stem}.hdf5"
            if hp.is_file():
                with h5py.File(str(hp), "r") as hf:
                    for off in (0.2, 1.0, 1.8):
                        k = f"frame_{max(0, int(round((ws + off) * 16.0)))}_x"
                        if k in hf:
                            frames_rgb.append((off, cv2.cvtColor(hf[k][:], cv2.COLOR_BGR2RGB)))
        else:
            ms = manifest_df[manifest_df["video_path"].str.contains(stem, regex=False)]
            if len(ms) > 0:
                cap = cv2.VideoCapture(str(ms.iloc[0]["video_path"]))
                fps = float(cap.get(cv2.CAP_PROP_FPS)) or (32.0 if "csgo" in domain else 60.0)
                for off in (0.2, 1.0, 1.8):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round((ws + off) * fps))))
                    ret, fr = cap.read()
                    if ret and fr is not None:
                        frames_rgb.append((off, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                cap.release()
        for c in range(3):
            axi = axes[r_idx, c + 1]
            if c < len(frames_rgb):
                off, im = frames_rgb[c]
                axi.imshow(im)
                axi.set_title(f"t={ws+off:.2f}s", fontsize=8)
            else:
                axi.text(0.5, 0.5, "N/A", ha="center", va="center")
            axi.axis("off")

        out_meta.append(
            {
                "rank": r_idx + 1,
                "clip_id": info["clip_id"],
                "source_stem": stem,
                "window_start_s": ws,
                "mse_score": round(float(info["score"]), 5),
                "val_thresh_1pct": round(float(info["t1"]), 5),
                "peak_ang_speed_deg_s": round(float(seq[:, 2].max()), 2),
                "mean_ang_speed_deg_s": round(float(seq[:, 2].mean()), 2),
                "moving_mask_frac": round(float(seq[:, 3].mean()), 3),
                "capture_dup_frac": round(float(info["capture_dup_frac"]), 4),
            }
        )
    fig.suptitle(f"Week 7 SmallGRUAutoencoder Top-3 Clean Test Windows — {domain} (2s @ 30 Hz, no-mask)", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_meta


def main() -> None:
    t_all = time.time()
    device = require_cuda_device()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Week 7 SmallGRUAutoencoder (Parts 2-3) on GPU: {gpu_name}", flush=True)

    X_2s_30 = np.load(SEQ_DIR / "sequences_2s_30hz.npz")["X"]
    m_2s_30 = pd.read_parquet(SEQ_DIR / "meta_2s_30hz.parquet")
    X_4s_30 = np.load(SEQ_DIR / "sequences_4s_30hz.npz")["X"]
    m_4s_30 = pd.read_parquet(SEQ_DIR / "meta_4s_30hz.parquet")
    X_2s_16 = np.load(SEQ_DIR / "sequences_2s_16hz.npz")["X"]
    m_2s_16 = pd.read_parquet(SEQ_DIR / "meta_2s_16hz.parquet")

    manifest_entries = []
    trained_primary_s42 = {}

    # === STEP 1: Primary (2s, 30 Hz, no-mask) seed=42 + Cadence Probe BEFORE test eval ===
    print("\n=== [Step 1] Primary (2s, 30 Hz, no-mask, seed=42) + Cadence Probe ===", flush=True)
    probes_primary = {}
    for dom in DOMAINS:
        dm = (m_2s_30["domain"] == dom).to_numpy()
        tr_m = dm & (m_2s_30["default_split"] == "train").to_numpy()
        va_m = dm & (m_2s_30["default_split"] == "val").to_numpy()
        res = train_gru_ae(X_2s_30[tr_m], X_2s_30[va_m], use_mask=False, seed=42, device=device)
        rk = f"{dom}__2s_30hz__no_mask__default__seed42"
        entry = save_ckpt(rk, res)
        manifest_entries.append(entry)
        trained_primary_s42[dom] = (res, entry)
        _, emb_dom = score_and_encode(res["model"], res["scaler"].transform(X_2s_30[dm], use_mask=False), device)
        probes_primary[dom] = run_domain_cadence_probes(dom, X_2s_30[dm], m_2s_30.loc[dm].reset_index(drop=True), emb_dom, use_mask=False)
        print(
            f"  {dom:16} | params={res['meta']['n_params']} | ep={res['meta']['best_epoch']}/{res['meta']['epochs_ran']} | "
            f"val_loss={res['meta']['best_val_loss']:.5f} | {res['meta']['fit_seconds']}s | "
            f"probe_emb_pd={probes_primary[dom]['pulldown_present']['embedding']['status']} ({probes_primary[dom]['pulldown_present']['embedding']['auroc']})",
            flush=True,
        )

    # === STEP 2: Primary seeds 43 & 44 ===
    print("\n=== [Step 2] Primary (2s, 30 Hz, no-mask) seeds 43 & 44 ===", flush=True)
    trained_primary_all = {dom: {42: trained_primary_s42[dom]} for dom in DOMAINS}
    for dom in DOMAINS:
        dm = (m_2s_30["domain"] == dom).to_numpy()
        tr_m = dm & (m_2s_30["default_split"] == "train").to_numpy()
        va_m = dm & (m_2s_30["default_split"] == "val").to_numpy()
        for sd in (43, 44):
            res = train_gru_ae(X_2s_30[tr_m], X_2s_30[va_m], use_mask=False, seed=sd, device=device)
            rk = f"{dom}__2s_30hz__no_mask__default__seed{sd}"
            entry = save_ckpt(rk, res)
            manifest_entries.append(entry)
            trained_primary_all[dom][sd] = (res, entry)

    # === STEP 3: One-factor comparisons at seed 42 + recheck cadence probe on with-mask & 16 Hz ===
    print("\n=== [Step 3] One-Factor Comparisons (4s, with-mask, 16 Hz) at seed=42 ===", flush=True)
    comparisons = {}
    probes_ablations = {"with_mask": {}, "16hz": {}}
    for comp_name, X_arr, meta_df, use_m in [
        ("4s_30hz_no_mask", X_4s_30, m_4s_30, False),
        ("2s_30hz_with_mask", X_2s_30, m_2s_30, True),
        ("2s_16hz_no_mask", X_2s_16, m_2s_16, False),
    ]:
        comparisons[comp_name] = {}
        for dom in DOMAINS:
            dm = (meta_df["domain"] == dom).to_numpy()
            tr_m = dm & (meta_df["default_split"] == "train").to_numpy()
            va_m = dm & (meta_df["default_split"] == "val").to_numpy()
            res = train_gru_ae(X_arr[tr_m], X_arr[va_m], use_mask=use_m, seed=42, device=device)
            rk = f"{dom}__{comp_name}__default__seed42"
            entry = save_ckpt(rk, res)
            manifest_entries.append(entry)
            comparisons[comp_name][dom] = (res, entry)
            if comp_name in ("2s_30hz_with_mask", "2s_16hz_no_mask"):
                _, emb_dom = score_and_encode(res["model"], res["scaler"].transform(X_arr[dm], use_mask=use_m), device)
                pk = "with_mask" if comp_name == "2s_30hz_with_mask" else "16hz"
                probes_ablations[pk][dom] = run_domain_cadence_probes(dom, X_arr[dm], meta_df.loc[dm].reset_index(drop=True), emb_dom, use_mask=use_m)

    # === STEP 4: CS:GO LOMO folds (1, 2, 3) with primary config at seed=42 ===
    print("\n=== [Step 4] CS:GO LOMO Folds (1, 2, 3) Primary Config at seed=42 ===", flush=True)
    lomo_models = {"lomo_fold1": trained_primary_s42["csgo_competitive"]}
    dm_cs = (m_2s_30["domain"] == "csgo_competitive").to_numpy()
    for fcol in ("lomo_fold2", "lomo_fold3"):
        tr_m = dm_cs & (m_2s_30[fcol] == "train").to_numpy()
        va_m = dm_cs & (m_2s_30[fcol] == "val").to_numpy()
        res = train_gru_ae(X_2s_30[tr_m], X_2s_30[va_m], use_mask=False, seed=42, device=device)
        rk = f"csgo_competitive__2s_30hz__no_mask__{fcol}__seed42"
        entry = save_ckpt(rk, res)
        manifest_entries.append(entry)
        lomo_models[fcol] = (res, entry)

    # === STEP 5: Clean Test Evaluation ONCE per frozen model ===
    print("\n=== [Step 5] Clean Test Evaluation (ONCE per frozen model) ===", flush=True)
    primary_test_eval = {}
    top_outliers_info = {}
    manifest_vid = pd.read_csv(_REPO_ROOT / "data" / "derived" / "manifest.csv")

    for dom in DOMAINS:
        dm = (m_2s_30["domain"] == dom).to_numpy()
        va_m = dm & (m_2s_30["default_split"] == "val").to_numpy()
        te_m = dm & (m_2s_30["default_split"] == "test").to_numpy()
        va_cids = m_2s_30.loc[va_m, "clip_id"].to_numpy()
        te_cids = m_2s_30.loc[te_m, "clip_id"].to_numpy()

        seed_evals = {}
        for sd in (42, 43, 44):
            res, entry = trained_primary_all[dom][sd]
            te_sc, _ = score_and_encode(res["model"], res["scaler"].transform(X_2s_30[te_m], use_mask=False), device)
            seed_evals[str(sd)] = eval_window_and_clip_fpr(
                va_cids, res["val_scores"], te_cids, te_sc,
                float(entry["val_thresh_1pct"]), float(entry["val_thresh_5pct"]),
            )
            if sd == 42:
                # Top-3 clean test outliers contact sheet
                te_gidx = np.where(te_m)[0]
                top3 = np.argsort(te_sc)[::-1][:3]
                t_rows = []
                for li in top3:
                    gi = int(te_gidx[li])
                    mr = m_2s_30.iloc[gi]
                    t_rows.append({
                        "global_idx": gi,
                        "clip_id": str(mr["clip_id"]),
                        "source_stem": str(mr["source_stem"]),
                        "window_start_s": float(mr["window_start_s"]),
                        "capture_dup_frac": float(mr["capture_dup_frac"]),
                        "score": float(te_sc[li]),
                        "t1": float(entry["val_thresh_1pct"]),
                    })
                png_p = INSP_DIR / f"top3_clean_test_{dom}_small_gru_seed42.png"
                top_outliers_info[dom] = {
                    "png_path": str(png_p),
                    "windows": make_contact_sheet(dom, t_rows, X_2s_30, manifest_vid, png_p),
                }

        w1s = [seed_evals[str(s)]["window_1pct"]["fpr_pct"] for s in (42, 43, 44)]
        w5s = [seed_evals[str(s)]["window_5pct"]["fpr_pct"] for s in (42, 43, 44)]
        primary_test_eval[dom] = {
            "seeds": seed_evals,
            "mean_window_fpr_1pct": round(float(np.mean(w1s)), 2),
            "range_window_fpr_1pct": [round(min(w1s), 2), round(max(w1s), 2)],
            "mean_window_fpr_5pct": round(float(np.mean(w5s)), 2),
            "range_window_fpr_5pct": [round(min(w5s), 2), round(max(w5s), 2)],
        }
        print(
            f"  Primary {dom:16} | 3-seed @1%={primary_test_eval[dom]['mean_window_fpr_1pct']:.2f}% {primary_test_eval[dom]['range_window_fpr_1pct']} | "
            f"@5%={primary_test_eval[dom]['mean_window_fpr_5pct']:.2f}% | clip@5%(s42)={seed_evals['42']['clip_5pct']['clip_fpr_pct']:.2f}%",
            flush=True,
        )

    # LOMO clean test evaluation
    lomo_eval = {}
    l1_list, l5_list = [], []
    for fcol in ("lomo_fold1", "lomo_fold2", "lomo_fold3"):
        res, entry = lomo_models[fcol]
        va_m = dm_cs & (m_2s_30[fcol] == "val").to_numpy()
        te_m = dm_cs & (m_2s_30[fcol] == "test").to_numpy()
        te_sc, _ = score_and_encode(res["model"], res["scaler"].transform(X_2s_30[te_m], use_mask=False), device)
        ev = eval_window_and_clip_fpr(
            m_2s_30.loc[va_m, "clip_id"].to_numpy(), res["val_scores"],
            m_2s_30.loc[te_m, "clip_id"].to_numpy(), te_sc,
            float(entry["val_thresh_1pct"]), float(entry["val_thresh_5pct"]),
        )
        lomo_eval[fcol] = ev
        l1_list.append(ev["window_1pct"]["fpr_pct"])
        l5_list.append(ev["window_5pct"]["fpr_pct"])
    lomo_summary = {
        "folds": lomo_eval,
        "mean_window_fpr_1pct": round(float(np.mean(l1_list)), 2),
        "range_window_fpr_1pct": [round(min(l1_list), 2), round(max(l1_list), 2)],
        "mean_window_fpr_5pct": round(float(np.mean(l5_list)), 2),
        "range_window_fpr_5pct": [round(min(l5_list), 2), round(max(l5_list), 2)],
    }
    print(f"  CS:GO LOMO (seed=42) | @1% mean={lomo_summary['mean_window_fpr_1pct']:.2f}% {lomo_summary['range_window_fpr_1pct']} | @5% mean={lomo_summary['mean_window_fpr_5pct']:.2f}%", flush=True)

    # One-factor comparison test eval
    comp_eval = {}
    for comp_name, X_arr, meta_df, use_m in [
        ("4s_30hz_no_mask", X_4s_30, m_4s_30, False),
        ("2s_30hz_with_mask", X_2s_30, m_2s_30, True),
        ("2s_16hz_no_mask", X_2s_16, m_2s_16, False),
    ]:
        comp_eval[comp_name] = {}
        for dom in DOMAINS:
            dm = (meta_df["domain"] == dom).to_numpy()
            va_m = dm & (meta_df["default_split"] == "val").to_numpy()
            te_m = dm & (meta_df["default_split"] == "test").to_numpy()
            res, entry = comparisons[comp_name][dom]
            te_sc, _ = score_and_encode(res["model"], res["scaler"].transform(X_arr[te_m], use_mask=use_m), device)
            comp_eval[comp_name][dom] = eval_window_and_clip_fpr(
                meta_df.loc[va_m, "clip_id"].to_numpy(), res["val_scores"],
                meta_df.loc[te_m, "clip_id"].to_numpy(), te_sc,
                float(entry["val_thresh_1pct"]), float(entry["val_thresh_5pct"]),
            )

    # Corrected-input csgo_expert diagnostic (frozen CS:GO GRU 30Hz & 16Hz; no pickle loading for Week 6!)
    exp_m30 = (m_2s_30["domain"] == "csgo_expert").to_numpy()
    exp_cids = m_2s_30.loc[exp_m30, "clip_id"].to_numpy()
    va_cs = dm_cs & (m_2s_30["default_split"] == "val").to_numpy()
    va_cs_cids = m_2s_30.loc[va_cs, "clip_id"].to_numpy()

    res30, ent30 = trained_primary_s42["csgo_competitive"]
    sc_exp30, _ = score_and_encode(res30["model"], res30["scaler"].transform(X_2s_30[exp_m30], use_mask=False), device)
    exp_diag_30 = eval_window_and_clip_fpr(
        va_cs_cids, res30["val_scores"], exp_cids, sc_exp30,
        float(ent30["val_thresh_1pct"]), float(ent30["val_thresh_5pct"]),
    )

    res16, ent16 = comparisons["2s_16hz_no_mask"]["csgo_competitive"]
    sc_exp16, _ = score_and_encode(res16["model"], res16["scaler"].transform(X_2s_16[exp_m30], use_mask=False), device)
    exp_diag_16 = eval_window_and_clip_fpr(
        va_cs_cids, res16["val_scores"], exp_cids, sc_exp16,
        float(ent16["val_thresh_1pct"]), float(ent16["val_thresh_5pct"]),
    )

    print(
        f"  Corrected csgo_expert diagnostic: 30Hz @1%={exp_diag_30['window_1pct']['fpr_pct']:.2f}%, @5%={exp_diag_30['window_5pct']['fpr_pct']:.2f}% | "
        f"16Hz @1%={exp_diag_16['window_1pct']['fpr_pct']:.2f}%, @5%={exp_diag_16['window_5pct']['fpr_pct']:.2f}%",
        flush=True,
    )

    payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t_all, 2),
        "device": gpu_name,
        "cuda_available": True,
        "torch_version": torch.__version__,
        "architecture": "SmallGRUAutoencoder (1-layer GRU enc h=16 -> z=8 -> 1-layer GRU dec h=16 + fixed sinusoidal schedule -> 3ch MSE)",
        "models_manifest": manifest_entries,
        "cadence_probes_primary_s42": probes_primary,
        "cadence_probes_ablations_s42": probes_ablations,
        "primary_clean_test_eval": primary_test_eval,
        "csgo_lomo_eval_s42": lomo_summary,
        "one_factor_comparisons_s42": comp_eval,
        "corrected_input_csgo_expert_diagnostic": {
            "effective_unique_fps_median": 18.12,
            "effective_unique_fps_range": [16.56, 18.12],
            "gru_30hz_no_mask_s42": exp_diag_30,
            "gru_16hz_no_mask_s42": exp_diag_16,
            "week6_non_pickle_blocker": (
                "Frozen Week 6 Isolation Forest, Elliptic Envelope, One-Class SVM, and preprocessor scalers are "
                "stored as `.joblib` (pickle-backed) files under `data/derived/models/week6/`; per the strict "
                "no-pickle-loading guardrail, they were NOT loaded for new inference on `csgo_expert_dedup_windows_2s.parquet`. "
                "Clean test and LOMO comparisons against Week 6 IF/EE use the pre-computed JSON results in "
                "`reports/week6/part00_03_report.md` and `reports/week6/closeout2_lomo_and_ee_audit.json`."
            ),
        },
        "top_clean_test_outliers": top_outliers_info,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_js = REPORT_DIR / "week7_gru_results.json"
    with out_js.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nComplete! Saved -> {out_js} ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

"""scripts/train_week7_sequence_models.py
Week 7 Part 2: Train clean-only one-class deep sequence models per domain on RTX 3050 GPU:
1. 1D-CNN Autoencoder (`cnn_ae`)
2. GRU Autoencoder (`gru_ae`)
3. Causal Temporal Transformer Forecaster (`transformer_pred`)

Strict guardrails:
- Zero cheat data touched (`assert_no_cheat_path` enforced).
- CUDA GPU required (`require_cuda_device()`; never falls back to CPU silently).
- Per-domain training only (CS:GO competitive, Valorant, TeaPearce separately).
- Model size tuning (`small` vs `medium`), early stopping, and 1%/5% FPR thresholds chosen
  strictly on clean validation splits. Clean test splits are NOT evaluated here (saved for Part 3).
- Saves weights as `.pt` `state_dict` and scalers/thresholds as `.json` (zero pickle files)
  under `data/derived/models/week7/`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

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
    set_deterministic_seed,
)

SEQ_DIR = _REPO_ROOT / "data" / "derived" / "sequences"
MODELS_DIR = _REPO_ROOT / "data" / "derived" / "models" / "week7"

MODEL_TYPES = ("cnn_ae", "gru_ae", "transformer_pred")
DOMAINS = ("csgo_competitive", "valorant", "teapearce")
SEEDS = (42, 101, 2024)

SIZE_GRID = {
    "small": {"hidden_dim": 32, "latent_dim": 12},
    "medium": {"hidden_dim": 64, "latent_dim": 24},
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def score_model_gpu(
    model: torch.nn.Module,
    X_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    scores = []
    n = len(X_scaled)
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(X_scaled[start : start + batch_size]).to(device, non_blocking=True)
        sc = model.loss_per_sample(xb)
        scores.append(sc.detach().cpu().numpy())
    return np.concatenate(scores, axis=0).astype(np.float64)


def train_single_model(
    model_type: str,
    X_train_raw: np.ndarray,
    X_val_raw: np.ndarray,
    use_mask: bool,
    hidden_dim: int,
    latent_dim: int,
    seed: int,
    device: torch.device,
    max_epochs: int = 35,
    patience: int = 7,
    batch_size: int = 128,
    lr: float = 1.5e-3,
) -> dict:
    set_deterministic_seed(seed)
    scaler = SequenceStandardScaler().fit(X_train_raw)
    X_tr = scaler.transform(X_train_raw, use_mask=use_mask)
    X_va = scaler.transform(X_val_raw, use_mask=use_mask)

    in_channels = X_tr.shape[2]
    seq_len = X_tr.shape[1]
    model = build_sequence_model(model_type, in_channels, seq_len, hidden_dim, latent_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        drop_last=False,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-4)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for (xb,) in tr_loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = model.loss_per_sample(xb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        val_scores = score_model_gpu(model, X_va, device)
        val_loss = float(np.mean(val_scores))
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    elapsed = round(time.time() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    final_val_scores = score_model_gpu(model, X_va, device)
    thresh_1pct = float(np.quantile(final_val_scores, 0.99))
    thresh_5pct = float(np.quantile(final_val_scores, 0.95))

    return {
        "state_dict": best_state,
        "scaler": scaler.to_dict(),
        "in_channels": in_channels,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "latent_dim": latent_dim,
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "val_thresh_1pct": round(thresh_1pct, 6),
        "val_thresh_5pct": round(thresh_5pct, 6),
        "val_score_median": round(float(np.median(final_val_scores)), 6),
        "val_score_mean": round(float(np.mean(final_val_scores)), 6),
        "train_seconds": elapsed,
    }


def save_trained_artifact(
    out_dir: pathlib.Path,
    run_key: str,
    model_type: str,
    domain: str,
    split_col: str,
    seq_tag: str,
    use_mask: bool,
    size_name: str,
    seed: int,
    res: dict,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{run_key}.pt"
    meta_path = out_dir / f"{run_key}.json"
    torch.save(res["state_dict"], pt_path)

    entry = {
        "run_key": run_key,
        "model_type": model_type,
        "domain": domain,
        "split_col": split_col,
        "seq_tag": seq_tag,
        "use_mask": use_mask,
        "size_name": size_name,
        "seed": seed,
        "weights_path": str(pt_path.relative_to(_REPO_ROOT)),
        "weights_sha256": sha256_file(pt_path),
        "scaler": res["scaler"],
        "in_channels": res["in_channels"],
        "seq_len": res["seq_len"],
        "hidden_dim": res["hidden_dim"],
        "latent_dim": res["latent_dim"],
        "n_params": res["n_params"],
        "best_epoch": res["best_epoch"],
        "best_val_loss": res["best_val_loss"],
        "val_thresh_1pct": res["val_thresh_1pct"],
        "val_thresh_5pct": res["val_thresh_5pct"],
        "val_score_median": res["val_score_median"],
        "val_score_mean": res["val_score_mean"],
        "train_seconds": res["train_seconds"],
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2)
    return entry


def load_seq_dataset(tag: str) -> tuple[np.ndarray, pd.DataFrame]:
    npz_p = SEQ_DIR / f"sequences_{tag}.npz"
    meta_p = SEQ_DIR / f"meta_{tag}.parquet"
    assert_no_cheat_path(npz_p)
    assert_no_cheat_path(meta_p)
    X = np.load(npz_p)["X"]
    meta = pd.read_parquet(meta_p)
    return X, meta


def main() -> None:
    t_all = time.time()
    device = require_cuda_device()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Week 7 Part 2 Training on GPU: {gpu_name} (CUDA {torch.version.cuda})", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict] = []
    tuning_log: dict = {}

    X_2s_30, meta_2s_30 = load_seq_dataset("2s_30hz")
    X_4s_30, meta_4s_30 = load_seq_dataset("4s_30hz")
    X_2s_16, meta_2s_16 = load_seq_dataset("2s_16hz")

    chosen_sizes: dict[tuple[str, str], str] = {}

    # 1. Primary 2s_30hz (with mask): tune small vs medium on val (seed=42), then run seeds 101 & 2024
    print("\n=== [1/4] Primary 2s @ 30 Hz (4ch with mask): Val Size Tuning + 3 Seeds ===", flush=True)
    for dom in DOMAINS:
        dom_mask = (meta_2s_30["domain"] == dom).to_numpy()
        tr_mask = dom_mask & (meta_2s_30["default_split"] == "train").to_numpy()
        va_mask = dom_mask & (meta_2s_30["default_split"] == "val").to_numpy()
        X_tr, X_va = X_2s_30[tr_mask], X_2s_30[va_mask]

        for mtype in MODEL_TYPES:
            best_sname = None
            best_res = None
            tuning_log[f"{dom}__{mtype}"] = {}
            for sname, scfg in SIZE_GRID.items():
                res = train_single_model(
                    mtype, X_tr, X_va, True, scfg["hidden_dim"], scfg["latent_dim"], 42, device
                )
                tuning_log[f"{dom}__{mtype}"][sname] = {
                    "hidden_dim": scfg["hidden_dim"],
                    "latent_dim": scfg["latent_dim"],
                    "n_params": res["n_params"],
                    "best_epoch": res["best_epoch"],
                    "best_val_loss": res["best_val_loss"],
                }
                if best_res is None or res["best_val_loss"] < best_res["best_val_loss"]:
                    best_sname = sname
                    best_res = res

            chosen_sizes[(dom, mtype)] = best_sname
            rk = f"{dom}__2s_30hz__with_mask__default_split__{mtype}__seed42"
            entry = save_trained_artifact(
                MODELS_DIR / dom, rk, mtype, dom, "default_split", "2s_30hz", True, best_sname, 42, best_res
            )
            manifest_entries.append(entry)
            print(
                f"  {dom:16} | {mtype:16} | chosen={best_sname:6} | seed=42   | "
                f"val_loss={best_res['best_val_loss']:.5f} | ep={best_res['best_epoch']:2d} | {best_res['train_seconds']}s",
                flush=True,
            )

            # Extra seeds 101 and 2024
            scfg = SIZE_GRID[best_sname]
            for sd in (101, 2024):
                res_s = train_single_model(
                    mtype, X_tr, X_va, True, scfg["hidden_dim"], scfg["latent_dim"], sd, device
                )
                rk_s = f"{dom}__2s_30hz__with_mask__default_split__{mtype}__seed{sd}"
                entry_s = save_trained_artifact(
                    MODELS_DIR / dom, rk_s, mtype, dom, "default_split", "2s_30hz", True, best_sname, sd, res_s
                )
                manifest_entries.append(entry_s)
                print(
                    f"  {dom:16} | {mtype:16} | chosen={best_sname:6} | seed={sd:<4d} | "
                    f"val_loss={res_s['best_val_loss']:.5f} | ep={res_s['best_epoch']:2d} | {res_s['train_seconds']}s",
                    flush=True,
                )

    # 2. CS:GO Competitive LOMO Folds 2 and 3 (Fold 1 == Plan A default_split!) across 3 seeds
    print("\n=== [2/4] CS:GO Competitive LOMO Folds 2 & 3 (2s @ 30 Hz, 3 Seeds) ===", flush=True)
    dom_cs = (meta_2s_30["domain"] == "csgo_competitive").to_numpy()
    for fold_col in ("lomo_fold2", "lomo_fold3"):
        tr_m = dom_cs & (meta_2s_30[fold_col] == "train").to_numpy()
        va_m = dom_cs & (meta_2s_30[fold_col] == "val").to_numpy()
        X_tr, X_va = X_2s_30[tr_m], X_2s_30[va_m]
        for mtype in MODEL_TYPES:
            sname = chosen_sizes[("csgo_competitive", mtype)]
            scfg = SIZE_GRID[sname]
            for sd in SEEDS:
                res_f = train_single_model(
                    mtype, X_tr, X_va, True, scfg["hidden_dim"], scfg["latent_dim"], sd, device
                )
                rk_f = f"csgo_competitive__2s_30hz__with_mask__{fold_col}__{mtype}__seed{sd}"
                entry_f = save_trained_artifact(
                    MODELS_DIR / "csgo_competitive" / "lomo",
                    rk_f,
                    mtype,
                    "csgo_competitive",
                    fold_col,
                    "2s_30hz",
                    True,
                    sname,
                    sd,
                    res_f,
                )
                manifest_entries.append(entry_f)
                print(
                    f"  {fold_col:10} | {mtype:16} | seed={sd:<4d} | val_loss={res_f['best_val_loss']:.5f} | {res_f['train_seconds']}s",
                    flush=True,
                )

    # 3. Ablations (seed=42): 4s_30hz, 2s_30hz without mask, and 2s_16hz
    ablation_specs = [
        ("4s_30hz", X_4s_30, meta_4s_30, True, "with_mask"),
        ("2s_30hz", X_2s_30, meta_2s_30, False, "without_mask"),
        ("2s_16hz", X_2s_16, meta_2s_16, True, "with_mask"),
    ]
    print("\n=== [3/4] Ablations: 4s@30Hz, 2s@30Hz (no mask), 2s@16Hz (seed=42) ===", flush=True)
    for tag, X_arr, meta_df, use_m, m_lbl in ablation_specs:
        for dom in DOMAINS:
            d_m = (meta_df["domain"] == dom).to_numpy()
            tr_m = d_m & (meta_df["default_split"] == "train").to_numpy()
            va_m = d_m & (meta_df["default_split"] == "val").to_numpy()
            X_tr, X_va = X_arr[tr_m], X_arr[va_m]
            for mtype in MODEL_TYPES:
                sname = chosen_sizes[(dom, mtype)]
                scfg = SIZE_GRID[sname]
                res_a = train_single_model(
                    mtype, X_tr, X_va, use_m, scfg["hidden_dim"], scfg["latent_dim"], 42, device
                )
                rk_a = f"{dom}__{tag}__{m_lbl}__default_split__{mtype}__seed42"
                entry_a = save_trained_artifact(
                    MODELS_DIR / "ablations" / f"{tag}_{m_lbl}",
                    rk_a,
                    mtype,
                    dom,
                    "default_split",
                    tag,
                    use_m,
                    sname,
                    42,
                    res_a,
                )
                manifest_entries.append(entry_a)
                print(
                    f"  [{tag:7} {m_lbl:12}] {dom:16} | {mtype:16} | val_loss={res_a['best_val_loss']:.5f} | {res_a['train_seconds']}s",
                    flush=True,
                )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    manifest = {
        "timestamp": datetime.datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t_all, 2),
        "device": gpu_name,
        "cuda_available": True,
        "torch_version": torch.__version__,
        "peak_vram_mb": peak_vram_mb,
        "total_models_trained": len(manifest_entries),
        "val_size_tuning_log": tuning_log,
        "chosen_sizes": {f"{d}__{m}": s for (d, m), s in chosen_sizes.items()},
        "models": manifest_entries,
    }
    man_path = MODELS_DIR / "models_manifest_week7.json"
    with man_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n=== [4/4] Training Complete: {len(manifest_entries)} models in {manifest['elapsed_seconds']}s (Peak VRAM: {peak_vram_mb} MB) ===", flush=True)
    print(f"Manifest saved -> {man_path}", flush=True)


if __name__ == "__main__":
    main()

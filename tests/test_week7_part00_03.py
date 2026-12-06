"""Unit and integrity tests for Week 7 Parts 0-3 (cadence-normalised sequences & SmallGRUAutoencoder)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nocturnum.sequence_builder import (
    SEQUENCE_CHANNELS,
    resample_window_to_fixed_grid,
)

FORBIDDEN_CHANNELS = [
    "fps",
    "dt",
    "delta_frames",
    "container_fps",
    "effective_fps",
    "cadence",
    "clip_zscore_vel",
    "clip_zscore_dx",
    "clip_zscore_dy",
    "target_presence_share",
    "norm_target_dist",
    "nominal_target_ang_deg",
    "target_ang_speed_present",
]
from nocturnum.sequence_models import (
    SequenceStandardScaler,
    SmallGRUAutoencoder,
    set_deterministic_seed,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_sequence_alignment_and_channels():
    for tag, win_file, expected_steps in [
        ("2s_30hz", "windows_2s.parquet", 60),
        ("4s_30hz", "windows_4s.parquet", 120),
        ("2s_16hz", "windows_2s.parquet", 32),
    ]:
        npz_path = ROOT / "data" / "derived" / "sequences" / f"sequences_{tag}.npz"
        meta_path = ROOT / "data" / "derived" / "sequences" / f"meta_{tag}.parquet"
        win_path = ROOT / "data" / "derived" / "windows" / win_file

        assert npz_path.exists(), f"Missing {npz_path}"
        assert meta_path.exists(), f"Missing {meta_path}"

        win_df = pd.read_parquet(
            win_path, columns=["clip_id", "domain", "default_split", "window_start_s", "window_end_s"]
        )
        meta_df = pd.read_parquet(meta_path)
        assert len(meta_df) == len(win_df), f"{tag}: row count mismatch"
        assert (meta_df["clip_id"].values == win_df["clip_id"].values).all(), f"{tag}: clip_id misalignment"
        assert (meta_df["domain"].values == win_df["domain"].values).all(), f"{tag}: domain misalignment"
        assert (meta_df["default_split"].values == win_df["default_split"].values).all(), f"{tag}: split misalignment"
        assert np.allclose(meta_df["window_start_s"].values, win_df["window_start_s"].values), f"{tag}: start misalignment"

        with np.load(npz_path, allow_pickle=False) as d:
            X = d["X"]
            channels = [str(c) for c in d["channels"]]

        assert X.shape == (len(win_df), expected_steps, 4), f"{tag}: unexpected shape {X.shape}"
        assert np.isfinite(X).all(), f"{tag}: contains NaN or Inf"
        assert channels == list(SEQUENCE_CHANNELS), f"{tag}: unexpected channels {channels}"
        for bad in FORBIDDEN_CHANNELS:
            assert bad not in channels, f"{tag}: forbidden channel {bad} present"


def test_resample_window_deterministic():
    t = np.linspace(0.0, 2.0, 64, dtype=np.float64)
    vx = np.sin(2.0 * np.pi * t) * 50.0
    vy = np.cos(2.0 * np.pi * t) * 25.0
    vmag = np.hypot(vx, vy)
    mask = (vmag > 5.0).astype(np.float32)
    df_u = pd.DataFrame(
        {
            "timestamp_s": t,
            "ang_vel_x_true": vx,
            "ang_vel_y_true": vy,
            "ang_vel_mag_true": vmag,
            "moving_mask": mask,
        }
    )

    out1 = resample_window_to_fixed_grid(df_u, window_start_s=0.0, window_duration_s=2.0, target_hz=30.0)
    out2 = resample_window_to_fixed_grid(df_u, window_start_s=0.0, window_duration_s=2.0, target_hz=30.0)
    assert out1.shape == (60, 4)
    assert np.array_equal(out1, out2)
    assert np.isfinite(out1).all()


def test_small_gru_autoencoder_architecture_and_determinism():
    set_deterministic_seed(42)
    m_nomask = SmallGRUAutoencoder(in_channels=3, seq_len=60, hidden_dim=16, latent_dim=8)
    m_mask = SmallGRUAutoencoder(in_channels=4, seq_len=60, hidden_dim=16, latent_dim=8)

    assert m_nomask.enc_gru.num_layers == 1
    assert m_nomask.enc_gru.bidirectional is False
    assert m_nomask.enc_gru.hidden_size == 16
    assert m_nomask.dec_gru.num_layers == 1
    assert m_nomask.dec_gru.bidirectional is False
    assert m_nomask.dec_gru.hidden_size == 16
    assert m_nomask.to_latent.out_features == 8
    assert m_nomask.out_proj.out_features == 3

    assert sum(p.numel() for p in m_nomask.parameters()) == 2971
    assert sum(p.numel() for p in m_mask.parameters()) == 3019

    # Verify deterministic forward pass and fixed sinusoidal decoding schedule
    x = torch.randn(4, 60, 3)
    m_nomask.eval()
    with torch.no_grad():
        recon1, z1 = m_nomask(x)
        recon2, z2 = m_nomask(x)
    assert recon1.shape == (4, 60, 3)
    assert z1.shape == (4, 8)
    assert torch.equal(recon1, recon2)
    assert torch.equal(z1, z2)
    bufs = list(m_nomask.buffers())
    assert len(bufs) >= 1 and bufs[0].shape == (1, 60, 16)


def test_sequence_standard_scaler_train_only_json_roundtrip():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(loc=10.0, scale=5.0, size=(32, 60, 3)).astype(np.float32)
    scaler = SequenceStandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    assert abs(float(X_tr_s.mean())) < 1e-4
    assert abs(float(X_tr_s.std()) - 1.0) < 1e-3

    reloaded = SequenceStandardScaler.from_dict(scaler.to_dict())
    assert np.allclose(scaler.transform(X_tr), reloaded.transform(X_tr))


def test_part4_prepared_script_fails_closed():
    script = ROOT / "scripts" / "eval_week7_part4_cheat_prepared.py"
    assert script.exists()
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0, "Part 4 prepared script must fail closed while Gate (a) is NOT MET"
    combined = (proc.stdout + proc.stderr).upper()
    assert "BLOCKED" in combined or "NOT MET" in combined


def test_frozen_week4_week6_artifacts_unchanged():
    report_path = ROOT / "reports" / "week7" / "sequence_build_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for rel_path, info in report["frozen_file_hash_check"].items():
        full_path = ROOT / rel_path
        assert full_path.exists(), f"Missing frozen file {rel_path}"
        assert _sha256(full_path) == info["sha256"], f"Frozen file modified: {rel_path}"

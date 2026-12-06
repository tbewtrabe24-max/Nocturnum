"""src/nocturnum/sequence_models.py
Week 7 Part 2: Small unidirectional GRU autoencoder for clean-only one-class sequence modeling.

Exact architecture specification:
- Encoder: 1 unidirectional GRU layer, hidden_size = 16.
- Bottleneck: linear projection of final encoder state (16 -> 8) per window.
- Decoder: 1 unidirectional GRU layer, hidden_size = 16, conditioned ONLY on the 8-D latent
  vector and a fixed deterministic sinusoidal decoding schedule (no skip connections,
  no input teacher forcing).
- Output: linear projection (16 -> 3) reconstructing [ang_vel_x, ang_vel_y, ang_vel_mag]
  at each step. Window anomaly score = mean squared reconstruction error across (T, 3).
"""

from __future__ import annotations

import math
import random
import numpy as np
import torch
import torch.nn as nn


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for Week 7 sequence models; silent CPU fallback is forbidden."
        )
    return torch.device("cuda:0")


class SequenceStandardScaler:
    """Fits per-channel mean/std strictly on the 3 continuous kinematic channels of the
    clean TRAIN split. Leaves optional 4th channel (`moving_mask`) untouched in {0, 1}.
    Serialized strictly as plain JSON (zero pickle)."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean = mean
        self.std = std

    def fit(self, X_train: np.ndarray) -> "SequenceStandardScaler":
        kin = X_train[:, :, :3].reshape(-1, 3).astype(np.float64)
        self.mean = kin.mean(axis=0).astype(np.float32)
        sd = kin.std(axis=0).astype(np.float32)
        self.std = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
        return self

    def transform(self, X: np.ndarray, use_mask: bool = False) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        out = X[:, :, :4].copy().astype(np.float32) if use_mask else X[:, :, :3].copy().astype(np.float32)
        out[:, :, :3] = (out[:, :, :3] - self.mean[None, None, :]) / self.std[None, None, :]
        out[:, :, :3] = np.clip(out[:, :, :3], -15.0, 15.0)
        return out

    def to_dict(self) -> dict:
        return {
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SequenceStandardScaler":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )


def _fixed_sinusoidal_schedule(seq_len: int, dim: int) -> torch.Tensor:
    """Fixed (non-learned) deterministic sinusoidal decoding schedule of shape (1, seq_len, dim)."""
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(seq_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class SmallGRUAutoencoder(nn.Module):
    """Exact Week 7 Part 2 architecture:
    - Encoder: 1 unidirectional GRU layer (hidden_size=16)
    - Bottleneck: 16 -> 8 linear projection of final encoder hidden state
    - Decoder: 1 unidirectional GRU layer (hidden_size=16) conditioned only on latent z
      and a fixed sinusoidal decoding schedule (no skip connections, no teacher forcing)
    - Output: 16 -> 3 linear head reconstructing [ang_vel_x, ang_vel_y, ang_vel_mag]
    """

    def __init__(self, in_channels: int, seq_len: int, hidden_dim: int = 16, latent_dim: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.enc_gru = nn.GRU(in_channels, hidden_dim, num_layers=1, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.register_buffer("decode_schedule", _fixed_sinusoidal_schedule(seq_len, hidden_dim))
        self.dec_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, 3)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.enc_gru(x)  # h_n: (1, B, 16)
        return self.to_latent(h_n[-1])  # (B, 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        h0 = self.from_latent(z).unsqueeze(0).contiguous()  # (1, B, 16)
        dec_in = self.from_latent(z).unsqueeze(1).expand(-1, x.size(1), -1) + self.decode_schedule[:, : x.size(1), :]
        dec_out, _ = self.dec_gru(dec_in, h0)
        rec = self.out_proj(dec_out)
        return rec, z

    def loss_per_sample(self, x: torch.Tensor) -> torch.Tensor:
        rec, _ = self.forward(x)
        target = x[:, :, :3]
        return ((rec - target) ** 2).mean(dim=(1, 2))

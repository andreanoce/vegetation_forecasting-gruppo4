"""TSMixer (Chen et al., 2023) adattato alla vista compatta con covariate storiche e future."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.config import FEATURE_NAMES
from src.Prep.preprocessing import HIST_STEP_DIM, FUTURE_STEP_DIM
from Modelli.ablations import configure_model, mask_features

NAME = "tsmixer"
N_STEPS = 3
TOTAL_STEPS = 6  # 3 step storici clear-sky + 3 step futuri target


class MixerBlock(nn.Module):
    """Blocco residuale TSMixer: Time-Mixing MLP lungo gli step + Feature-Mixing MLP lungo i canali."""

    def __init__(self, n_steps: int, hidden: int, time_dim: int, ff_dim: int, dropout: float):
        super().__init__()
        self.norm_time = nn.LayerNorm(hidden)
        self.time_fc1 = nn.Linear(n_steps, time_dim)
        self.time_fc2 = nn.Linear(time_dim, n_steps)
        self.drop_time = nn.Dropout(dropout)

        self.norm_feat = nn.LayerNorm(hidden)
        self.feat_fc1 = nn.Linear(hidden, ff_dim)
        self.feat_fc2 = nn.Linear(ff_dim, hidden)
        self.drop_feat = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Time-Mixing: (B, T, C) -> traspone in (B, C, T) -> MLP -> (B, T, C)
        u = self.norm_time(x).transpose(1, 2)
        u = self.time_fc2(self.drop_time(F.gelu(self.time_fc1(u))))
        x = x + self.drop_time(u.transpose(1, 2))

        # 2. Feature-Mixing: (B, T, C) -> MLP -> (B, T, C)
        v = self.norm_feat(x)
        v = self.feat_fc2(self.drop_feat(F.gelu(self.feat_fc1(v))))
        return x + self.drop_feat(v)


class TSMixer(nn.Module):
    name = NAME
    output_is_normalized = True

    def __init__(
        self,
        hidden: int = 64,
        n_blocks: int = 4,
        time_dim: int = 16,
        ff_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if min(hidden, n_blocks, time_dim, ff_dim) <= 0 or not 0.0 <= dropout < 1.0:
            raise ValueError("Iperparametri TSMixer non validi.")
        self.ablation = "none"

        # Allineamento feature storiche (30) e future (35) nello spazio comune `hidden`
        self.hist_proj = nn.Sequential(nn.Linear(HIST_STEP_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.fut_proj = nn.Sequential(nn.Linear(FUTURE_STEP_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.step_emb = nn.Parameter(torch.randn(1, TOTAL_STEPS, hidden) * 0.02)

        self.blocks = nn.ModuleList(
            MixerBlock(TOTAL_STEPS, hidden, time_dim, ff_dim, dropout) for _ in range(n_blocks)
        )
        self.final_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

        # Teste residuali monotone per i 3 orizzonti futuri (come GRUCompact / CNN-GRU-D / TFT)
        self.heads = nn.ModuleList(nn.Linear(hidden + 3, 9) for _ in range(N_STEPS))

    def forward(self, batch: dict) -> torch.Tensor:
        b = mask_features(batch, self.ablation)
        h = b["hist_clear_steps"]
        f = b["future_step_features"]
        last = b["last_clear_target_norm"]

        n = h.shape[0]
        if h.shape != (n, N_STEPS, HIST_STEP_DIM) or f.shape != (n, N_STEPS, FUTURE_STEP_DIM) or last.shape != (n, 3):
            raise ValueError("Shape compact non conforme al Data Contract.")

        x = torch.cat([self.hist_proj(h), self.fut_proj(f)], dim=1) + self.step_emb  # (B, 6, H)
        for blk in self.blocks:
            x = blk(x)
        fut_repr = self.drop(self.final_norm(x[:, N_STEPS:, :]))  # (B, 3, H)

        z = torch.cat([fut_repr, last[:, None, :].expand(-1, N_STEPS, -1)], dim=-1)
        d_med, d_lo, d_hi = torch.stack(
            [head(z[:, i]) for i, head in enumerate(self.heads)], dim=1
        ).split(3, dim=-1)

        med = last[:, None, :] + d_med
        return torch.stack([med - F.softplus(d_lo), med, med + F.softplus(d_hi)], dim=-1)


def build_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    ap = ap or argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--time-dim", type=int, default=16)
    ap.add_argument("--ff-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", type=Path, default=None)
    return ap


def build_model(feature_names, scaler, hp: dict) -> TSMixer:
    if list(feature_names) != list(FEATURE_NAMES) or (HIST_STEP_DIM, FUTURE_STEP_DIM) != (30, 35):
        raise ValueError("Schema feature compact diverso dalla Foundation.")
    model = TSMixer(
        hidden=hp.get("hidden", 64),
        n_blocks=hp.get("n_blocks", 4),
        time_dim=hp.get("time_dim", 16),
        ff_dim=hp.get("ff_dim", 128),
        dropout=hp.get("dropout", 0.1),
    )
    return configure_model(model, NAME, hp)
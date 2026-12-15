from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.config import FEATURE_NAMES
from src.preprocessing.preprocessing import HIST_STEP_DIM, FUTURE_STEP_DIM
from src.modeling.ablations import configure_model, mask_features
from src.modeling.quantiles import ordered_quantiles

NAME = "tsmixer"
N_STEPS = 3
TOTAL_STEPS = 6  # 3 acquisizioni storiche clear-sky + 3 acquisizioni target future
TIME_MULT = 4


def _build_causal_step_masks(n_hist: int = N_STEPS, n_fut: int = N_STEPS, mult: int = TIME_MULT):
    """Maschere causali per il mixing lungo gli step."""
    total = n_hist + n_fut
    base = torch.zeros((total, total), dtype=torch.float32)
    base[:n_hist, :n_hist] = 1.0
    for i in range(n_hist, total):
        base[i, : i + 1] = 1.0
    m1 = base.repeat_interleave(mult, dim=0)
    m2 = base.repeat_interleave(mult, dim=1)
    return m1, m2


class MixerBlock(nn.Module):
    """Blocco TSMixer: mixing nel tempo e tra le feature."""

    def __init__(self, n_steps: int, hidden: int, ff_dim: int, dropout: float, time_mult: int = TIME_MULT):
        """Crea pesi, maschere e normalizzazioni del blocco."""
        super().__init__()
        time_hidden = n_steps * time_mult
        m1, m2 = _build_causal_step_masks(N_STEPS, n_steps - N_STEPS, time_mult)
        self.register_buffer("mask_t1", m1, persistent=False)
        self.register_buffer("mask_t2", m2, persistent=False)

        self.norm_time = nn.LayerNorm(hidden)
        self.time_w1 = nn.Parameter(torch.empty(time_hidden, n_steps))
        self.time_b1 = nn.Parameter(torch.zeros(time_hidden))
        self.time_w2 = nn.Parameter(torch.empty(n_steps, time_hidden))
        self.time_b2 = nn.Parameter(torch.zeros(n_steps))
        nn.init.kaiming_uniform_(self.time_w1, a=5**0.5)
        nn.init.kaiming_uniform_(self.time_w2, a=5**0.5)
        self.drop_time = nn.Dropout(dropout)

        self.norm_feat = nn.LayerNorm(hidden)
        self.feat_fc1 = nn.Linear(hidden, ff_dim)
        self.feat_fc2 = nn.Linear(ff_dim, hidden)
        self.drop_feat = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applica time-mixing e feature-mixing con residui."""
        u = self.norm_time(x).transpose(1, 2)
        u = F.gelu(F.linear(u, self.time_w1 * self.mask_t1, self.time_b1))
        u = F.linear(self.drop_time(u), self.time_w2 * self.mask_t2, self.time_b2)
        x = x + self.drop_time(u.transpose(1, 2))

        v = self.norm_feat(x)
        v = self.feat_fc2(self.drop_feat(F.gelu(self.feat_fc1(v))))
        return x + self.drop_feat(v)


class TSMixer(nn.Module):
    """Modello TSMixer sugli step compatti di storia e futuro."""
    name = NAME
    output_is_normalized = True

    def __init__(self, hidden: int = 64, n_blocks: int = 4, ff_dim: int = 128, dropout: float = 0.1):
        """Costruisce proiezione d'ingresso, blocchi e testa."""
        super().__init__()
        if (
            not all(isinstance(v, int) and v > 0 for v in (hidden, n_blocks, ff_dim))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("Iperparametri TSMixer non validi.")
        self.ablation = "none"

        self.hist_proj = nn.Sequential(nn.Linear(HIST_STEP_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.fut_proj = nn.Sequential(nn.Linear(FUTURE_STEP_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.step_emb = nn.Parameter(torch.randn(1, TOTAL_STEPS, hidden) * 0.02)

        self.blocks = nn.ModuleList(
            MixerBlock(TOTAL_STEPS, hidden, ff_dim, dropout) for _ in range(n_blocks)
        )
        self.final_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList(nn.Linear(hidden + 3, 9) for _ in range(N_STEPS))

    def forward(self, batch: dict) -> torch.Tensor:
        """Predice i quantili normalizzati dei tre step."""
        b = mask_features(batch, self.ablation)
        h, f, last = (b[k] for k in ("hist_clear_steps", "future_step_features", "last_clear_target_norm"))
        n = h.shape[0]
        if h.shape != (n, N_STEPS, HIST_STEP_DIM) or f.shape != (n, N_STEPS, FUTURE_STEP_DIM) or last.shape != (n, 3):
            raise ValueError("Shape compact non conforme al Data Contract.")

        x = torch.cat([self.hist_proj(h), self.fut_proj(f)], dim=1) + self.step_emb
        for blk in self.blocks:
            x = blk(x)
        fut_repr = self.drop(self.final_norm(x[:, N_STEPS:, :]))

        z = torch.cat([fut_repr, last[:, None, :].expand(-1, N_STEPS, -1)], dim=-1)
        d_med, d_lo, d_hi = torch.stack(
            [head(z[:, i]) for i, head in enumerate(self.heads)], dim=1
        ).split(3, dim=-1)
        return ordered_quantiles(last, d_med, d_lo, d_hi)


def build_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Aggiunge al parser gli iperparametri del modello."""
    ap = ap or argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--wd", type=float, default=0.0001)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--ff-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", type=Path, default=None)
    return ap


def build_model(feature_names, scaler, hp: dict) -> TSMixer:
    """Costruisce il modello dagli iperparametri."""
    if list(feature_names) != list(FEATURE_NAMES) or (HIST_STEP_DIM, FUTURE_STEP_DIM) != (30, 35):
        raise ValueError("Schema feature compact diverso dalla Foundation.")
    model = TSMixer(
        hidden=hp.get("hidden", 64),
        n_blocks=hp.get("n_blocks", 4),
        ff_dim=hp.get("ff_dim", 128),
        dropout=hp.get("dropout", 0.1),
    )
    return configure_model(model, NAME, hp)

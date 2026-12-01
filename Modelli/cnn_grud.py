"""cnn_grud: architettura di Gabriele Di Marzio (dbc403f6).

Adattamento A.5.1a: input del Data Contract, teste residuali con ultimo valore
normalizzato comune, trainer condiviso in Modelli.training.
Le scelte architetturali restano candidate sperimentali.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import FEATURE_NAMES, HIST_TARGET_COLS
from src.Prep.scaler import ArcsinhScaler
from src.Eval.contracts import adapt_daily_batch
from Modelli.ablations import configure_model, mask_features

VEGETATION_INDEX_COLUMNS = [FEATURE_NAMES[i] for i in HIST_TARGET_COLS]

NAME = "cnn_grud"
CKPT = Path(__file__).resolve().parent / "checkpoints" / "cnn_grud_best.pt"
SEED = 42
N_VI = 3


def meteo_columns(feature_names: list[str]) -> list[int]:
    """Le 18 covariate (meteo, nubi, giorno dell'anno): tutte le colonne tranne i 3 indici."""
    return [i for i, name in enumerate(feature_names) if name not in VEGETATION_INDEX_COLUMNS]


# --------------------------------------------------------------------------- #
# 1. CNN sul meteo
# --------------------------------------------------------------------------- #
class MeteoCNN(nn.Module):
    """Due Conv1d CAUSALI (padding solo a sinistra): il giorno t vede t-k+1..t.
    Cosi' il padding a destra dei batch non contamina gli ultimi giorni reali."""

    def __init__(self, n_in: int, channels: int = 64, kernel: int = 5, dropout: float = 0.1):
        super().__init__()
        self.k = kernel
        self.conv1 = nn.Conv1d(n_in, channels, kernel)
        self.conv2 = nn.Conv1d(channels, channels, kernel)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, T, F) -> (B, T, C)
        x = x.transpose(1, 2)
        x = self.drop(F.relu(self.conv1(F.pad(x, (self.k - 1, 0)))))
        x = self.drop(F.relu(self.conv2(F.pad(x, (self.k - 1, 0)))))
        return x.transpose(1, 2)


# --------------------------------------------------------------------------- #
# 2. Encoder GRU-D (Che et al., 2018)
# --------------------------------------------------------------------------- #
class GRUDEncoder(nn.Module):
    def __init__(self, n_emb: int, n_vi: int = N_VI, hidden: int = 128):
        super().__init__()
        self.hidden = hidden
        self.disable_decay = False
        # decadimento dell'input: diagonale, un tasso per indice
        # Tasso iniziale piccolo e positivo: evita il gradiente nullo della ReLU in zero.
        self.gamma_x_w = nn.Parameter(torch.full((n_vi,), 0.01))
        self.gamma_x_b = nn.Parameter(torch.zeros(n_vi))
        # decadimento dello stato nascosto
        self.gamma_h = nn.Linear(n_vi, hidden)
        # input della cella: x_hat, maschera, log(1+delta), embedding meteo
        self.cell = nn.GRUCell(3 * n_vi + n_emb, hidden)
        self.register_buffer("x_mean", torch.zeros(n_vi))   # media empirica (scala normalizzata)

    def forward(self, emb, x, m, pad):
        """emb (B,T,E) embedding meteo; x (B,T,V) indici normalizzati (0 dove mancano);
        m (B,T,V) maschera 1=osservato; pad (B,T) True=padding.
        Ritorna stato finale (B,H) e ultimo valore osservato (B,V) in scala normalizzata."""
        B, T, V = x.shape
        h = emb.new_zeros(B, self.hidden)
        x_last = self.x_mean.expand(B, V).clone()
        delta = emb.new_zeros(B, V)          # giorni dall'ultima osservazione
        m_prev = emb.new_ones(B, V)          # cosi' delta al primo passo vale 0

        for t in range(T):
            delta = torch.where(m_prev > 0, torch.zeros_like(delta), delta) + (t > 0)
            mt, xt = m[:, t], x[:, t]

            gx = torch.ones_like(delta) if self.disable_decay else torch.exp(-F.relu(self.gamma_x_w * delta + self.gamma_x_b))
            x_hat = mt * xt + (1 - mt) * (gx * x_last + (1 - gx) * self.x_mean)

            gh = torch.ones_like(h) if self.disable_decay else torch.exp(-F.relu(self.gamma_h(delta)))
            inp = torch.cat([x_hat, mt, torch.log1p(delta), emb[:, t]], dim=-1)
            h_new = self.cell(inp, gh * h)

            keep = pad[:, t, None]           # sui passi di padding lo stato resta fermo
            h = torch.where(keep, h, h_new)
            x_last = torch.where(mt > 0, xt, x_last)
            m_prev = mt
        return h, x_last


# --------------------------------------------------------------------------- #
# Modello completo
# --------------------------------------------------------------------------- #
class CNNGRUD(nn.Module):
    name = NAME
    output_is_normalized = True      # contratto di src.Eval.evaluate_model

    def __init__(self, feature_names: list[str], scaler: ArcsinhScaler, channels=64,
                 kernel=5, hidden=128, dropout=0.1, n_steps=3):
        super().__init__()
        self.ablation = "none"
        self.meteo_idx = meteo_columns(feature_names)
        self.vi_idx = [feature_names.index(c) for c in VEGETATION_INDEX_COLUMNS]

        self.cnn = MeteoCNN(len(self.meteo_idx), channels, kernel, dropout)
        self.encoder = GRUDEncoder(channels, N_VI, hidden)
        self.decoder = nn.GRU(channels, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        # una testa per passo: 3 mediane (delta) + 3 distanze basse + 3 distanze alte
        self.heads = nn.ModuleList(nn.Linear(hidden + N_VI, 3 * N_VI) for _ in range(n_steps))

        # gli indici nella history sono normalizzati con lo scaler delle FEATURE, i target
        # con quello dei TARGET: servono entrambi per esprimere l'ultimo valore osservato
        # nella scala dei target (la mediana e' una variazione rispetto a esso).
        for name, v in [("f_mean", scaler.feature_mean[self.vi_idx]),
                        ("f_std", scaler.feature_std[self.vi_idx]),
                        ("t_mean", scaler.target_mean), ("t_std", scaler.target_std)]:
            self.register_buffer(name, torch.tensor(v, dtype=torch.float32))

    def set_vi_mean(self, x_mean: torch.Tensor):
        self.encoder.x_mean.copy_(x_mean)

    def _feat_to_target_scale(self, x):
        raw = torch.sinh(x) * self.f_std + self.f_mean
        return torch.asinh((raw - self.t_mean) / self.t_std)

    def forward(self, b: dict) -> torch.Tensor:
        b = adapt_daily_batch(mask_features(b, self.ablation))
        h_met = b["history"][..., self.meteo_idx]
        f_met = b["future"][..., self.meteo_idx]
        vi = b["history"][..., self.vi_idx]
        vi_m = b["history_observed"][..., self.vi_idx]   # 1 = indice osservato quel giorno

        h_emb, f_emb = self.cnn(h_met), self.cnn(f_met)             # 1. CNN condivisa
        h_enc, _ = self.encoder(h_emb, vi, vi_m, b["history_padding"])  # 2. GRU-D
        dec, _ = self.decoder(f_emb, h_enc.unsqueeze(0).contiguous())    # 3. decoder

        idx = b["target_positions"].unsqueeze(-1).expand(-1, -1, dec.size(-1))
        z = self.drop(torch.gather(dec, 1, idx))                     # 4. (B, 3, H)
        last = b["last_clear_target_norm"]                    # (B, 3) scala target
        z = torch.cat([z, last.unsqueeze(1).expand(-1, z.size(1), -1)], dim=-1)

        out = torch.stack([head(z[:, s]) for s, head in enumerate(self.heads)], 1)  # 5.
        d_med, d_lo, d_hi = out.split(N_VI, dim=-1)                  # (B, 3, 3) ciascuno
        med = last.unsqueeze(1) + d_med
        q10 = med - F.softplus(d_lo)
        q90 = med + F.softplus(d_hi)
        return torch.stack([q10, med, q90], dim=-1)                  # (B, 3, 3, 3)


# ===========================================================================
# TRAINING
# ===========================================================================
def build_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Iperparametri di questo modello. main.py li aggiunge al proprio parser."""
    ap = ap or argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)   # ~20 s/epoca sul train completo
    ap.add_argument("--patience", type=int, default=6, help="epoche senza miglioramento prima di fermarsi")
    ap.add_argument("--lr-patience", type=int, default=2,
                    help="epoche senza miglioramento prima di ridurre il learning rate")
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)   # piu' regolarizzazione: i test sono "lontani"
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=128, help="dimensione delle GRU")
    ap.add_argument("--channels", type=int, default=64, help="filtri della CNN sul meteo")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=0, help="usa solo N finestre (debug)")
    ap.add_argument("--ckpt", type=Path, default=CKPT, help="dove salvare il modello migliore")
    return ap


def build_model(feature_names, scaler, hp: dict) -> CNNGRUD:
    """Costruisce il modello dagli iperparametri (args di train o salvati nel checkpoint)."""
    model = CNNGRUD(feature_names, scaler, channels=hp.get("channels", 64),
                    kernel=hp.get("kernel", 5), hidden=hp.get("hidden", 128),
                    dropout=hp.get("dropout", 0.1))
    return configure_model(model, NAME, hp)

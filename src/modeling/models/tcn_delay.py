"""TCN causale con ritardi apprendibili (DCLS, Khalfaoui-Hassani et al., ICLR 2023) sulla vista giornaliera.

Idea: in una TCN classica le posizioni dei tap del kernel sono fisse (t, t-d, t-2d, ...).
Qui ogni filtro ha pochi tap con posizione CONTINUA e apprendibile in [0, max_delay] giorni,
resa differenziabile con un'interpolazione gaussiana sulla griglia dei giorni. La rete impara
quindi *a quale ritardo* guardare: nel primo strato (depthwise, un gruppo per variabile in
ingresso) i ritardi appresi sono leggibili per variabile, es. pioggia -> NDVI dopo ~X giorni.
`learned_delays()` li esporta. L'ablation `fixed_delays` congela le posizioni iniziali
(griglia uniforme, equivalente a una convoluzione sparsa a spaziatura fissa) a parita' di parametri.

History e future sono concatenate in un'unica timeline giornaliera senza buchi (il padding a
destra del batch finisce in coda); la convoluzione e' causale, quindi il giorno t vede solo
<= t e i giorni di padding non contaminano quelli reali. Le teste leggono i tre giorni target,
come gli altri modelli: delta sull'ultimo valore osservato + semilarghezze softplus.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.config import FEATURE_NAMES
from src.modeling.ablations import configure_model, mask_features
from src.modeling.quantiles import ordered_quantiles

NAME = "tcn_delay"
N_STEPS = 3
N_VI = 3
N_COV = 18          # 8 meteo, 3 nubi, 7 calendario (prime 18 colonne di entrambe le viste)
N_WMISS = 8         # flag meteo mancante

# Canali della timeline unificata (ordine usato anche da learned_delays()).
INPUT_CHANNELS = (
    *FEATURE_NAMES[:N_COV],
    *(f"missing_{n}" for n in FEATURE_NAMES[:N_WMISS]),
    *FEATURE_NAMES[N_COV:N_COV + N_VI],
    "is_clear_acquisition", "days_since_clear_div30", "is_target_day", "is_future",
)
N_IN = len(INPUT_CHANNELS)  # 33


class DelayConv1d(nn.Module):
    """Convoluzione depthwise causale con `taps` ritardi apprendibili per canale di uscita.

    Kernel denso di lunghezza max_delay+1 costruito come somma di gaussiane centrate nei
    ritardi (normalizzate sulla griglia), pesate dai rispettivi pesi.
    """

    def __init__(self, channels: int, mult: int, taps: int, max_delay: int, sigma: float):
        super().__init__()
        sigma = float(sigma)
        if min(channels, mult, taps, max_delay) <= 0 or not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("Iperparametri DelayConv1d non validi.")
        out = channels * mult
        self.channels, self.max_delay, self.sigma = channels, max_delay, sigma
        self.weight = nn.Parameter(torch.randn(out, taps) / taps ** 0.5)
        # Posizioni come frazione di max_delay: con Adam un passo sposta il tap di ~lr*max_delay giorni
        # (DCLS usa un lr maggiore per le posizioni; qui si ottiene con la scala, senza toccare il trainer).
        # Iniziali uniformi in [0, max_delay]: punto di partenza di una TCN a spaziatura fissa.
        self.delay_frac = nn.Parameter(torch.linspace(0, 1, taps).repeat(out, 1))
        self.bias = nn.Parameter(torch.zeros(out))
        self.register_buffer("grid", torch.arange(max_delay + 1, dtype=torch.float32), persistent=False)

    def delays(self) -> torch.Tensor:
        """Ritardi in giorni, (out, taps), vincolati a [0, max_delay] (solo passato: causale)."""
        return self.delay_frac.clamp(0, 1) * self.max_delay

    def kernel(self) -> torch.Tensor:
        """(out, max_delay+1): indice d = peso applicato al giorno t-d."""
        distance_sq = (self.grid - self.delays()[..., None]).square()
        scale = 0.5 / self.sigma / self.sigma
        if not math.isfinite(scale) or scale > torch.finfo(distance_sq.dtype).max:
            raise ValueError("Sigma troppo piccola per il dtype del kernel.")
        # Il tap più vicino ha logit zero anche con sigma stretta e ritardo fra due giorni.
        centered = distance_sq - distance_sq.amin(dim=-1, keepdim=True)
        weights = torch.softmax(-scale * centered, dim=-1)
        return (self.weight[..., None] * weights).sum(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, C, L) -> (B, C*mult, L)
        k = self.kernel().flip(-1).unsqueeze(1)                    # conv1d: ultimo tap = giorno t
        return F.conv1d(F.pad(x, (self.max_delay, 0)), k, self.bias, groups=self.channels)


class DelayBlock(nn.Module):
    """Residuale: LayerNorm -> DelayConv depthwise -> MLP pointwise (C -> ff -> C)."""

    def __init__(self, hidden, ff_dim, taps, max_delay, sigma, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.conv = DelayConv1d(hidden, 1, taps, max_delay, sigma)
        self.fc1 = nn.Conv1d(hidden, ff_dim, 1)
        self.fc2 = nn.Conv1d(ff_dim, hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                          # (B, C, L)
        u = self.norm(x.transpose(1, 2)).transpose(1, 2)
        u = self.fc2(self.drop(F.gelu(self.fc1(self.conv(u)))))
        return x + self.drop(u)


class TCNDelay(nn.Module):
    name = NAME
    output_is_normalized = True

    def __init__(self, hidden=64, n_blocks=3, ff_dim=128, taps=5, max_delay=30, stem_mult=2,
                 sigma=1.0, dropout=0.1):
        super().__init__()
        ints = (hidden, n_blocks, ff_dim, taps, max_delay, stem_mult)
        if not all(isinstance(v, int) and v > 0 for v in ints) or not 0 <= dropout < 1 or sigma <= 0:
            raise ValueError("Iperparametri TCN-Delay non validi.")
        self.ablation = "none"
        self.stem_mult = stem_mult
        self.stem = DelayConv1d(N_IN, stem_mult, taps, max_delay, sigma)   # ritardi per variabile
        self.stem_proj = nn.Conv1d(N_IN * stem_mult, hidden, 1)
        self.blocks = nn.ModuleList(DelayBlock(hidden, ff_dim, taps, max_delay, sigma, dropout)
                                    for _ in range(n_blocks))
        self.final_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList(nn.Linear(hidden + N_VI, 3 * N_VI) for _ in range(N_STEPS))

    @staticmethod
    def _timeline(b):
        """Timeline (B, L, 33) history+future contigue e indici dei giorni target (B, 3)."""
        h, f = b["history_seq"], b["future_seq"]
        lh, lf = b["history_lengths"].long(), b["future_lengths"].long()
        if h.ndim != 3 or h.shape[-1] != 31 or f.ndim != 3 or f.shape[-1] != 28 or f.shape[0] != h.shape[0]:
            raise ValueError("Shape daily non conforme al Data Contract.")
        n, th, tf = h.shape[0], h.shape[1], f.shape[1]
        if (lh.shape != (n,) or lf.shape != (n,) or ((lh < 1) | (lh > th)).any()
                or ((lf < 1) | (lf > tf)).any()):
            raise ValueError("Lunghezze daily non valide.")
        zh, zf = h.new_zeros(n, th, 1), f.new_zeros(n, tf, 1)
        # history: 18 cov, 8 flag meteo mancante, 3 VI (forward fill), clear, giorni da clear
        xh = torch.cat([h[..., :N_COV], h[..., 23:31], h[..., 18:21], h[..., 21:22],
                        h[..., 22:23] * (10 / 30), zh, zh], dim=-1)
        # future: VI e clear sconosciuti (zero), giorni dall'ultima acquisizione, flag target
        xf = torch.cat([f[..., :N_COV], f[..., 20:28], f.new_zeros(n, tf, N_VI), zf,
                        f[..., 19:20] * (15 / 30), f[..., 18:19], f.new_ones(n, tf, 1)], dim=-1)
        pos = torch.arange(th + tf, device=h.device)[None, :]                 # (1, L)
        rel = pos - lh[:, None]                                               # posizione nel future
        gh = torch.gather(xh, 1, pos.clamp(max=th - 1).expand(n, -1)[..., None].expand(-1, -1, N_IN))
        gf = torch.gather(xf, 1, rel.clamp(0, tf - 1)[..., None].expand(-1, -1, N_IN))
        in_h, in_f = (pos < lh[:, None])[..., None], ((rel >= 0) & (rel < lf[:, None]))[..., None]
        x = torch.where(in_h, gh, torch.where(in_f, gf, torch.zeros_like(gf)))
        tpos = b["future_target_positions"].long()
        if tpos.shape != (n, N_STEPS) or (tpos < 0).any() or (tpos >= lf[:, None]).any():
            raise ValueError("Posizioni target non valide.")
        return x, lh[:, None] + tpos

    def forward(self, batch: dict) -> torch.Tensor:
        b = mask_features(batch, self.ablation)
        x, target_idx = self._timeline(b)
        last = b["last_clear_target_norm"]
        if last.shape != (x.shape[0], N_VI):
            raise ValueError("Shape last_clear_target_norm non conforme.")
        z = self.stem_proj(F.gelu(self.stem(x.transpose(1, 2))))             # (B, C, L)
        for blk in self.blocks:
            z = blk(z)
        z = self.final_norm(z.transpose(1, 2))                                # (B, L, C)
        z = torch.gather(z, 1, target_idx[..., None].expand(-1, -1, z.shape[-1]))
        z = torch.cat([self.drop(z), last[:, None, :].expand(-1, N_STEPS, -1)], dim=-1)
        d_med, d_lo, d_hi = torch.stack([head(z[:, s]) for s, head in enumerate(self.heads)], 1).split(N_VI, -1)
        return ordered_quantiles(last, d_med, d_lo, d_hi)

    def delay_parameters(self):
        return [m.delay_frac for m in self.modules() if isinstance(m, DelayConv1d)]

    @torch.no_grad()
    def learned_delays(self) -> dict:
        """Ritardi del primo strato per variabile in ingresso (giorni), per il report.

        peak_delay_days: ritardo con energia massima del kernel (somma sui filtri della variabile);
        taps: [ritardo, peso] di ogni tap, ordinati per |peso| decrescente.
        Descrittivo, non una prova causale.
        """
        k = self.stem.kernel().reshape(N_IN, self.stem_mult, -1)
        energy = (k ** 2).sum(1)
        p = self.stem.delays().reshape(N_IN, self.stem_mult, -1)
        w = self.stem.weight.reshape(N_IN, self.stem_mult, -1)
        out = {}
        for c, name in enumerate(INPUT_CHANNELS):
            taps = sorted(zip(p[c].flatten().tolist(), w[c].flatten().tolist()), key=lambda t: -abs(t[1]))
            out[name] = {"peak_delay_days": int(energy[c].argmax()),
                         "taps": [[round(d, 2), round(v, 4)] for d, v in taps]}
        return out


def build_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    ap = ap or argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--wd", type=float, default=0.0001)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--ff-dim", type=int, default=128)
    ap.add_argument("--taps", type=int, default=5, help="ritardi apprendibili per filtro")
    ap.add_argument("--max-delay", type=int, default=30, help="ritardo massimo (giorni) per strato")
    ap.add_argument("--stem-mult", type=int, default=2, help="filtri per variabile nel primo strato")
    ap.add_argument("--delay-sigma", type=float, default=1.0, help="ampiezza (giorni) dell'interpolazione gaussiana")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", type=Path, default=None)
    return ap


def build_model(feature_names, scaler, hp: dict) -> TCNDelay:
    if list(feature_names) != list(FEATURE_NAMES):
        raise ValueError("Schema feature diverso dalla Foundation.")
    model = TCNDelay(hidden=hp.get("hidden", 64), n_blocks=hp.get("n_blocks", 3), ff_dim=hp.get("ff_dim", 128),
                     taps=hp.get("taps", 5), max_delay=hp.get("max_delay", 30), stem_mult=hp.get("stem_mult", 2),
                     sigma=hp.get("delay_sigma", 1.0), dropout=hp.get("dropout", 0.1))
    return configure_model(model, NAME, hp)

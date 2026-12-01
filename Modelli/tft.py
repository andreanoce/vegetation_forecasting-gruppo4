"""
Temporal Fusion Transformer (Lim et al., 2021) in versione piccola, senza covariate statiche.

  1. Embedding per variabile: ogni meteo e' una variabile scalare; ogni indice (NDVI, GNDVI,
     EVI) e' una variabile con 3 valori: [valore, maschera, log(1 + giorni dall'ultima
     osservazione)]. Cosi' il modello sa quando un indice e' vecchio (giorni nuvolosi).
  2. Variable Selection Network (passato: 18 meteo + 3 indici; futuro: 18 meteo):
     un peso softmax per variabile a ogni giorno + una GRN per variabile.
  3. LSTM encoder sulla history (packed: il padding non entra nello stato finale) e
     LSTM decoder sul futuro, inizializzato con lo stato dell'encoder. Gate + Add&Norm.
  4. Attention interpretabile (valori condivisi tra le head): ogni giorno futuro guarda i
     giorni di history reali e i giorni futuri fino a se stesso. Padding mascherato.
  5. GRN position-wise, gate + skip verso l'uscita delle LSTM.
  6. Come cnn_grud: stato nei 3 giorni target + ultimo valore degli indici, una testa per
     passo, mediana = ultimo valore + variazione, q0.1 / q0.9 = mediana -/+ softplus(.).

Rispetto al TFT originale mancano encoder statici e static enrichment (nessuna covariata
statica) e il modello e' piccolo (hidden 64, 1 head) per circa 80k finestre di train.
Dopo un forward in eval, model.interp contiene pesi delle variabili e dell'attention.

Training identico a cnn_grud (stesso fit, loss pinball, early stopping):
  python -m Modelli.main --model tft
  python -m Modelli.main --model tft --epochs 1 --limit 2000   # prova veloce
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from Modelli import cnn_grud
from Modelli.cnn_grud import meteo_columns
from preprocess import VEGETATION_INDEX_COLUMNS, ArcsinhScaler

NAME = "tft"
CKPT = Path(__file__).resolve().parent / "checkpoints" / "tft_best.pt"
SEED = 42
N_VI = 3


# --------------------------------------------------------------------------- #
# Blocchi del TFT
# --------------------------------------------------------------------------- #
class GateAddNorm(nn.Module):
    """dropout -> GLU -> somma con lo skip -> LayerNorm. Il GLU puo' "spegnere" il blocco."""

    def __init__(self, d_in: int, d: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.glu = nn.Linear(d_in, 2 * d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, skip):
        return self.norm(skip + F.glu(self.glu(self.drop(x)), dim=-1))


class GRN(nn.Module):
    """Gated Residual Network: Linear -> ELU -> Linear -> GateAddNorm con skip."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.gate = GateAddNorm(d_hidden, d_out, dropout)

    def forward(self, x):
        return self.gate(self.fc2(F.elu(self.fc1(x))), self.skip(x))


def per_variable(x, w, b):
    """Una Linear diversa per ogni variabile: x (B,T,V,i), w (V,i,o), b (V,o) -> (B,T,V,o)."""
    return torch.einsum("btvi,vio->btvo", x, w) + b


class VariableGRNs(nn.Module):
    """Una GRN (d -> d) indipendente per ogni variabile, calcolate tutte insieme.
    Lo strato interno e' piccolo (d/4): basta per trasformare UNA variabile e tiene basso il
    numero di parametri (con d x d sarebbero ~640k solo qui, su 39 variabili)."""

    def __init__(self, n_var: int, d: int, dropout: float):
        super().__init__()
        dh = max(8, d // 4)
        init = lambda *s: nn.Parameter(torch.randn(*s) / s[-2] ** 0.5)
        self.w1, self.b1 = init(n_var, d, dh), nn.Parameter(torch.zeros(n_var, dh))
        self.w2, self.b2 = init(n_var, dh, dh), nn.Parameter(torch.zeros(n_var, dh))
        self.wg, self.bg = init(n_var, dh, 2 * d), nn.Parameter(torch.zeros(n_var, 2 * d))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                    # (B, T, V, d)
        h = per_variable(F.elu(per_variable(x, self.w1, self.b1)), self.w2, self.b2)
        return self.norm(x + F.glu(per_variable(self.drop(h), self.wg, self.bg), dim=-1))


class VariableSelection(nn.Module):
    """Pesi softmax sulle variabili (da una GRN su tutte insieme) * GRN di ogni variabile."""

    def __init__(self, n_var: int, d: int, dropout: float):
        super().__init__()
        # strato interno piccolo come in pytorch-forecasting: l'ingresso e' gia' n_var * d
        self.select = GRN(n_var * d, min(d, n_var), n_var, dropout)
        self.grns = VariableGRNs(n_var, d, dropout)

    def forward(self, emb):                                  # (B, T, V, d)
        w = torch.softmax(self.select(emb.flatten(-2)), dim=-1)          # (B, T, V)
        return (w.unsqueeze(-1) * self.grns(emb)).sum(-2), w           # (B, T, d)


class InterpretableAttention(nn.Module):
    """Multi-head attention del TFT: query/key per head, valori CONDIVISI tra le head e
    media delle head, cosi' i pesi medi si leggono come importanza dei giorni."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        assert d % heads == 0, "hidden deve essere divisibile per heads"
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, self.dk)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, keys, allowed):    # (B,Q,d), (B,K,d), allowed (B,Q,K) bool
        B, Q, K = query.size(0), query.size(1), keys.size(1)
        q = self.q(query).view(B, Q, self.h, self.dk).transpose(1, 2)     # (B, h, Q, dk)
        k = self.k(keys).view(B, K, self.h, self.dk).transpose(1, 2)      # (B, h, K, dk)
        scores = (q @ k.transpose(-1, -2)) / self.dk ** 0.5
        scores = scores.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        attn = torch.softmax(scores, dim=-1)                             # (B, h, Q, K)
        out = (self.drop(attn) @ self.v(keys).unsqueeze(1)).mean(1)      # (B, Q, dk)
        return self.out(out), attn.mean(1)


def days_since_observed(m: torch.Tensor) -> torch.Tensor:
    """m (B,T,V) 1 = osservato -> giorni dall'ultima osservazione (0 se osservato oggi;
    t+1 se l'indice non e' ancora mai stato osservato)."""
    t = torch.arange(m.size(1), device=m.device, dtype=m.dtype).view(1, -1, 1).expand_as(m)
    last = torch.where(m > 0, t, torch.full_like(t, -1)).cummax(dim=1).values
    return torch.where(last >= 0, t - last, t + 1)


# --------------------------------------------------------------------------- #
# Modello completo
# --------------------------------------------------------------------------- #
class TFT(nn.Module):
    name = NAME
    output_is_normalized = True      # contratto di src.Eval.evaluate_model

    def __init__(self, feature_names: list[str], scaler: ArcsinhScaler, hidden=64, heads=1,
                 dropout=0.1, n_steps=3):
        super().__init__()
        d = hidden
        self.meteo_idx = meteo_columns(feature_names)
        self.vi_idx = [feature_names.index(c) for c in VEGETATION_INDEX_COLUMNS]
        n_met = len(self.meteo_idx)

        # 1. embedding per variabile (meteo condiviso tra passato e futuro)
        self.met_w = nn.Parameter(torch.randn(n_met, 1, d))
        self.met_b = nn.Parameter(torch.zeros(n_met, d))
        self.vi_w = nn.Parameter(torch.randn(N_VI, 3, d) / 3 ** 0.5)
        self.vi_b = nn.Parameter(torch.zeros(N_VI, d))
        # 2. selezione delle variabili
        self.past_vsn = VariableSelection(n_met + N_VI, d, dropout)
        self.future_vsn = VariableSelection(n_met, d, dropout)
        # 3. encoder-decoder
        self.encoder = nn.LSTM(d, d, batch_first=True)
        self.decoder = nn.LSTM(d, d, batch_first=True)
        self.lstm_gate = GateAddNorm(d, d, dropout)
        # 4-5. attention e feed-forward
        self.attention = InterpretableAttention(d, heads, dropout)
        self.attn_gate = GateAddNorm(d, d, dropout)
        self.ff = GRN(d, d, d, dropout)
        self.out_gate = GateAddNorm(d, d, dropout)
        # 6. teste a quantili (come cnn_grud)
        self.heads = nn.ModuleList(nn.Linear(d + N_VI, 3 * N_VI) for _ in range(n_steps))

        for name, v in [("f_mean", scaler.feature_mean[self.vi_idx]),
                        ("f_std", scaler.feature_std[self.vi_idx]),
                        ("t_mean", scaler.target_mean), ("t_std", scaler.target_std)]:
            self.register_buffer(name, torch.tensor(v, dtype=torch.float32))
        self.interp: dict = {}

    def _feat_to_target_scale(self, x):
        raw = torch.sinh(x) * self.f_std + self.f_mean
        return torch.asinh((raw - self.t_mean) / self.t_std)

    def forward(self, b: dict) -> torch.Tensor:
        hist, fut = b["history"], b["future"]
        h_pad, f_pad = b["history_padding"], b["future_padding"]   # True = giorno aggiunto
        B, Th, Tf = hist.size(0), hist.size(1), fut.size(1)

        # 1. embedding: meteo scalare, indici con maschera e "eta'" dell'ultima osservazione
        vi = hist[..., self.vi_idx]                          # forward fill (0 = media)
        m = b["history_observed"][..., self.vi_idx]
        vi_in = torch.stack([vi, m, torch.log1p(days_since_observed(m))], dim=-1)
        embed_met = lambda x: per_variable(x[..., self.meteo_idx].unsqueeze(-1),
                                           self.met_w, self.met_b)
        past_emb = torch.cat([embed_met(hist), per_variable(vi_in, self.vi_w, self.vi_b)], 2)

        # 2. selezione delle variabili
        past, w_past = self.past_vsn(past_emb)               # (B, Th, d)
        future, w_fut = self.future_vsn(embed_met(fut))      # (B, Tf, d)

        # 3. LSTM: l'encoder si ferma all'ultimo giorno reale di ogni finestra
        lengths = (~h_pad).sum(1)
        packed = pack_padded_sequence(past, lengths.cpu(), batch_first=True, enforce_sorted=False)
        enc, state = self.encoder(packed)
        enc, _ = pad_packed_sequence(enc, batch_first=True, total_length=Th)
        dec, _ = self.decoder(future, state)
        temporal = self.lstm_gate(torch.cat([enc, dec], 1), torch.cat([past, future], 1))

        # 4. attention: query = giorni futuri; key = history reale + futuro fino a se stesso
        causal = torch.ones(Tf, Th + Tf, dtype=torch.bool, device=hist.device).tril(Th)
        allowed = causal.unsqueeze(0) & ~torch.cat([h_pad, f_pad], 1).unsqueeze(1)
        query = temporal[:, Th:]
        att, attn = self.attention(query, temporal, allowed)
        x = self.attn_gate(att, query)
        # 5. feed-forward + skip verso l'uscita delle LSTM
        x = self.out_gate(self.ff(x), query)                 # (B, Tf, d)

        # 6. giorni target + ultimo valore degli indici -> quantili
        idx = b["target_positions"].unsqueeze(-1).expand(-1, -1, x.size(-1))
        z = torch.gather(x, 1, idx)                          # (B, 3, d)
        x_last = vi[torch.arange(B, device=vi.device), lengths - 1]       # ultimo valore
        last = self._feat_to_target_scale(x_last)            # (B, 3) scala target
        z = torch.cat([z, last.unsqueeze(1).expand(-1, z.size(1), -1)], dim=-1)

        out = torch.stack([head(z[:, s]) for s, head in enumerate(self.heads)], 1)
        d_med, d_lo, d_hi = out.split(N_VI, dim=-1)
        med = last.unsqueeze(1) + d_med
        q = torch.stack([med - F.softplus(d_lo), med, med + F.softplus(d_hi)], dim=-1)

        if not self.training:      # per l'interpretazione (solo l'ultimo batch)
            self.interp = dict(past_weights=w_past.detach(), future_weights=w_fut.detach(),
                               attention=attn.detach(), history_padding=h_pad,
                               future_padding=f_pad)
        return q                                             # (B, 3, 3, 3)


# ===========================================================================
# TRAINING (stesso ciclo di cnn_grud)
# ===========================================================================
def build_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    ap = ap or argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4, help="epoche senza miglioramento prima di fermarsi")
    ap.add_argument("--lr-patience", type=int, default=2,
                    help="epoche senza miglioramento prima di ridurre il learning rate")
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=64, help="dimensione interna del TFT")
    ap.add_argument("--heads", type=int, default=1, help="head dell'attention")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=0, help="usa solo N finestre (debug)")
    ap.add_argument("--ckpt", type=Path, default=CKPT, help="dove salvare il modello migliore")
    return ap


def build_model(feature_names, scaler, hp: dict) -> TFT:
    return TFT(feature_names, scaler, hidden=hp.get("hidden", 64), heads=hp.get("heads", 1),
               dropout=hp.get("dropout", 0.1))


def fit(args, data: dict, device, verbose: bool = True):
    torch.manual_seed(args.seed)
    model = build_model(data["train"].feature_names, data["scaler"], vars(args)).to(device)
    return cnn_grud.fit(args, data, device, verbose, model=model, name=NAME)

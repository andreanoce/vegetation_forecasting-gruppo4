"""GRU compatta: tre acquisizioni storiche e tre step futuri, senza daily encoder."""
from __future__ import annotations
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.config import FEATURE_NAMES
from src.Prep.preprocessing import HIST_STEP_DIM, FUTURE_STEP_DIM
from Modelli.ablations import configure_model, mask_features

NAME = 'gru_compact'


class GRUCompact(nn.Module):
    name = NAME
    output_is_normalized = True

    def __init__(self, hidden=64, dropout=.1):
        super().__init__()
        if not isinstance(hidden, int) or hidden <= 0 or not 0 <= dropout < 1:
            raise ValueError('Hidden/dropout non validi.')
        self.ablation = 'none'
        self.encoder = nn.GRU(HIST_STEP_DIM, hidden, batch_first=True)
        self.decoder = nn.GRU(FUTURE_STEP_DIM, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList(nn.Linear(hidden+3, 9) for _ in range(3))

    def forward(self, batch):
        b = mask_features(batch, self.ablation)
        h, f, last = (b[k] for k in ('hist_clear_steps','future_step_features','last_clear_target_norm'))
        n = h.shape[0]
        if h.shape != (n,3,HIST_STEP_DIM) or f.shape != (n,3,FUTURE_STEP_DIM) or last.shape != (n,3):
            raise ValueError('Shape compact non conforme al Data Contract.')
        _, state = self.encoder(h)
        dec, _ = self.decoder(f, state.contiguous())
        z = torch.cat([self.drop(dec),last[:,None,:].expand(-1,3,-1)],dim=-1)
        d, lo, hi = torch.stack([head(z[:,i]) for i,head in enumerate(self.heads)],dim=1).split(3,dim=-1)
        med = last[:,None,:]+d
        return torch.stack([med-F.softplus(lo),med,med+F.softplus(hi)],dim=-1)


def build_parser(ap=None):
    ap = ap or argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--patience',type=int,default=5)
    ap.add_argument('--lr-patience',type=int,default=2)
    ap.add_argument('--lr-factor',type=float,default=.5)
    ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--wd',type=float,default=.0001)
    ap.add_argument('--hidden',type=int,default=64)
    ap.add_argument('--dropout',type=float,default=.1)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--ckpt',type=Path,default=None)
    return ap


def build_model(feature_names, scaler, hp):
    if list(feature_names) != list(FEATURE_NAMES) or (HIST_STEP_DIM,FUTURE_STEP_DIM) != (30,35):
        raise ValueError('Schema feature compact diverso dalla Foundation.')
    return configure_model(GRUCompact(hp.get('hidden',64),hp.get('dropout',.1)),NAME,hp)

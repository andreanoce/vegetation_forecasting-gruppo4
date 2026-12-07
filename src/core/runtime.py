"""Utility di runtime condivise dagli ingressi applicativi."""
from __future__ import annotations

import os
import random
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def set_seed(seed: int) -> None:
    """Seed globale; lo stesso seed viene passato al DataLoader."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_device(value):
    import torch

    device = get_device() if value == "auto" else torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS non disponibile.")
    return device


def run_child(command, project_root, *, stdout=None, stderr=None):
    """Esegue un comando nello stesso ambiente, con fallback MPS disattivato."""
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0')
    subprocess.run(command, cwd=project_root, env=env, check=True, stdout=stdout, stderr=stderr)

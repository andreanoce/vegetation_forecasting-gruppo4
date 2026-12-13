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
    # Import locali per non rallentare l'import del modulo quando numpy/torch non servono.
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Se è presente almeno una GPU CUDA, fissa il seed su tutti i dispositivi CUDA disponibili.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    # Seleziona automaticamente il miglior dispositivo disponibile con priorità: CUDA -> MPS (Mac) -> CPU.
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_device(value):
    # Risolve il dispositivo richiesto.
    import torch

    device = get_device() if value == "auto" else torch.device(value)
    # Verifica esplicita della disponibilità effettiva dell'acceleratore prima di avviare training/inferenza.
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS non disponibile.")
    return device


def run_child(command, project_root, *, stdout=None, stderr=None):
    # Copia le variabili d'ambiente correnti forzando il divieto di fallback silenzioso MPS -> CPU
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0')
    # Esegue il sottoprocesso nella root del progetto; check=True solleva CalledProcessError se exit code != 0
    subprocess.run(command, cwd=project_root, env=env, check=True, stdout=stdout, stderr=stderr)
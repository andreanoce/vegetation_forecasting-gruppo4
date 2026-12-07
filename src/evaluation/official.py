"""Accesso allo script ufficiale delle metriche fornito dai docenti (`src/Eval/metrics.py`).

Il file dei docenti NON va modificato: la valutazione del progetto chiama direttamente le sue
funzioni `metrics()` e `last_observation()`. L'impronta SHA-256 viene verificata al caricamento,
cosi' una modifica accidentale blocca la valutazione invece di produrre numeri non ufficiali.
Se i docenti distribuiscono una nuova versione, sostituire il file e aggiornare OFFICIAL_SHA256.
"""

from __future__ import annotations

import hashlib
import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

OFFICIAL_METRICS_PATH = Path(__file__).resolve().parents[1] / "Eval" / "metrics.py"
# SHA-256 del file distribuito dai docenti (fine riga LF).
OFFICIAL_SHA256 = "c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad"


def _digest(path: Path) -> str:
    # Normalizza CRLF -> LF: lo stesso file deve risultare identico su Windows e macOS.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@lru_cache(maxsize=1)
def load() -> ModuleType:
    """Carica `metrics.py` dei docenti dopo averne verificato l'integrita'."""
    path = OFFICIAL_METRICS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Script ufficiale delle metriche non trovato: {path}")
    digest = _digest(path)
    if digest != OFFICIAL_SHA256:
        raise RuntimeError(
            f"{path} e' diverso dallo script dei docenti (SHA-256 {digest}, atteso {OFFICIAL_SHA256}). "
            "Ripristinare il file originale: la valutazione deve usare lo script ufficiale.")
    spec = importlib.util.spec_from_file_location("official_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(pred, target, naive, quantiles, threshold=1.0) -> dict:
    """`metrics.metrics` dei docenti, invariata."""
    return load().metrics(pred, target, naive, quantiles, threshold=threshold)


def last_observation(histories, history_masks, feature_names):
    """`metrics.last_observation` dei docenti, invariata: ancora della persistenza."""
    return load().last_observation(histories, history_masks, feature_names)

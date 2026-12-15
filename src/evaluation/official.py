from __future__ import annotations

import hashlib
import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

OFFICIAL_METRICS_PATH = Path(__file__).resolve().parent / "metrics.py"
# SHA-256 del file distribuito dai docenti (fine riga LF).
OFFICIAL_SHA256 = "c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad"


def _digest(path: Path) -> str:
    """SHA-256 del file con fine riga normalizzati."""
    # Normalizza CRLF -> LF: lo stesso file deve risultare identico su Windows e macOS.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@lru_cache(maxsize=1)
def load() -> ModuleType:
    """Carica lo script delle metriche dei docenti dopo averne verificato l'hash."""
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
    """Chiama metrics() dello script dei docenti."""
    return load().metrics(pred, target, naive, quantiles, threshold=threshold)


def last_observation(histories, history_masks, feature_names):
    """Chiama last_observation() dello script dei docenti."""
    return load().last_observation(histories, history_masks, feature_names)

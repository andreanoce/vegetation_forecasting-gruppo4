"""Trasformazione di una finestra nelle rappresentazioni daily e compact."""

from typing import Any
import numpy as np
from src.config import (
    CLIMATE_TO_IDX, COV_COLS, FEATURE_NAMES, HIST_TARGET_COLS, WEATHER_COLS, WEATHER_FFILL_COLS,
    HISTORY_CLEAR_SKY_STEPS, FORECAST_CLEAR_SKY_STEPS,
)
from src.preprocessing.raw_data import checked_arrays
from src.preprocessing.scaler import ArcsinhScaler

# history_seq: 18 cov + 3 VI + 1 flag clear + 1 days_since_clear + 8 maschere meteo = 31 canali.
HISTORY_SEQ_DIM = 31
# future_seq: 18 cov + 1 flag target + 1 days_from_now + 8 maschere meteo = 28 canali.
FUTURE_SEQ_DIM = 28
# hist_clear_steps: 18 cov + 3 VI + 8 maschere meteo + 1 delta temporale = 30 canali.
HIST_STEP_DIM = 30
# future_step_features: 18 cov al giorno target + 8 medie meteo intervallo + 8 tassi missing + 1 delta = 35 canali.
FUTURE_STEP_DIM = 35

# Conteggi e offset posizionali usati per indicizzare i blocchi di canali nel dropout sensori.
_N_COV = len(COV_COLS)
_N_WEATHER = len(WEATHER_COLS)
_N_TARGETS = len(HIST_TARGET_COLS)
_HIST_SEQ_WMASK_START = _N_COV + _N_TARGETS + 2
_FUT_SEQ_WMASK_START = _N_COV + 2
_HIST_STEP_WMASK_START = _N_COV + _N_TARGETS
_FUT_STEP_WMEAN_START = _N_COV
_FUT_STEP_WMASK_START = _N_COV + _N_WEATHER


def _forward_fill_2d(arr: np.ndarray) -> np.ndarray:
    """Forward fill causale; prima della prima osservazione usa zero normalizzato."""
    # Propaga in avanti lungo l'asse temporale (asse 0) l'ultimo indice osservato per ciascuna colonna.
    observed = np.isfinite(arr)
    last = np.maximum.accumulate(np.where(observed, np.arange(len(arr))[:, None], 0), axis=0)
    filled = arr[last, np.arange(arr.shape[1])]
    # Se la colonna inizia con valori mancanti (o è interamente NaN), imposta 0.0 nello spazio normalizzato.
    return np.where(np.isfinite(filled), filled, 0.0).astype(np.float32)


def _safe_nanmean_axis0(arr: np.ndarray) -> np.ndarray:
    # Calcola la media per colonna ignorando i NaN e restituendo 0.0 se tutti i valori mancano.
    valid = np.isfinite(arr)
    sums = np.where(valid, arr, 0.0).sum(axis=0)
    counts = valid.sum(axis=0)
    return np.divide(sums, counts, out=np.zeros_like(sums, dtype=np.float32), where=counts > 0)


def _last_observed_indices_raw(history: np.ndarray, history_mask: np.ndarray) -> np.ndarray:
    """Ancora della persistenza: `last_observation()` dello script ufficiale dei docenti."""
    # Delega allo script ufficiale così che l'ancora dei residui coincida esattamente con la baseline dei docenti.
    from src.evaluation import official
    return official.last_observation([history], [history_mask], FEATURE_NAMES)[0]


def apply_weather_sensor_dropout(item: dict[str, Any], drop_mask: np.ndarray) -> dict[str, Any]:
    """Simula sensori indisponibili, mantenendo coerenti valori, maschere e cache."""
    # Valida la maschera booleana sulle 8 variabili meteorologiche ed esce subito se nessun sensore è oscurato.
    mask = np.asarray(drop_mask, dtype=bool)
    if mask.shape != (_N_WEATHER,):
        raise ValueError("Maschera weather dropout non valida.")
    dropped = np.flatnonzero(mask)
    if not len(dropped):
        return item

    # Crea una copia superficiale del dizionario e copia solo gli array modificati per non corrompere la cache RAM.
    cols = np.asarray(WEATHER_COLS)[dropped]
    out = dict(item)
    # Azzera i canali meteo oscurati, porta a 1.0 le relative maschere di missingness e azzera le medie di intervallo.
    for key, offset in (("history_seq", _HIST_SEQ_WMASK_START),
                        ("future_seq", _FUT_SEQ_WMASK_START),
                        ("hist_clear_steps", _HIST_STEP_WMASK_START),
                        ("future_step_features", _FUT_STEP_WMASK_START)):
        x = item[key].copy()
        x[:, cols] = 0.0
        x[:, offset + dropped] = 1.0
        if key == "future_step_features":
            x[:, _FUT_STEP_WMEAN_START + dropped] = 0.0
        out[key] = x
    # Aggiorna a False anche le maschere booleane di osservazione usate dai modelli giornalieri.
    for key in ("history_observed_mask", "future_observed_mask"):
        x = item[key].copy()
        x[:, cols] = False
        out[key] = x
    return out


def preprocess_window(
    history: np.ndarray, future: np.ndarray, target: np.ndarray | None,
    future_target_positions: np.ndarray, climate: str, scaler: ArcsinhScaler,
    target_mask: np.ndarray | None = None, *, history_mask: np.ndarray | None = None,
    future_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Preprocessa dati grezzi. Le maschere originali True=mancante prevalgono.
    Il Dataset verifica anche timestamp e metadati prima di chiamare questa
    funzione. Non si correggono artificialmente posizioni o acquisizioni."""
    # 1) Validazione degli array grezzi ed estrazione delle posizioni clear-sky (history) e target (future).
    h, f, t, hm, fm, tm, ftp, clear, has_target = checked_arrays(
        history, future, target, future_target_positions, history_mask, future_mask, target_mask)
    # Anche un eventuale valore finito mascherato non e' mai utilizzato.
    # Nel futuro si prelevano solo le 18 covariate esogene (COV_COLS), escludendo sempre le 3 colonne VI.
    h = np.where(hm, np.nan, h)
    f_cov = np.where(fm[:, COV_COLS], np.nan, f[:, COV_COLS])
    # Converte le maschere nella convenzione inversa usata dai modelli (True = osservato).
    h_observed = ~hm
    f_observed = ~fm[:, COV_COLS]

    # 2) Preparazione dei target (raw e normalizzati) e dell'ultima VI osservata come ancora di persistenza.
    target_valid = (~tm) & np.isfinite(t)
    target_raw = np.where(target_valid, t, 0.0).astype(np.float32)
    target_norm = np.where(target_valid, scaler.transform_target(np.where(target_valid, t, np.nan)),
                           0.0).astype(np.float32)
    last_raw = _last_observed_indices_raw(h, hm)
    last_norm = np.where(np.isfinite(last_raw), scaler.transform_target(last_raw), 0.0).astype(np.float32)

    # 3) Normalizzazione arcsinh delle feature storiche (21) e delle covariate future (18) con lo scaler del training.
    hist_norm = scaler.transform_features(h)
    fut_norm = scaler.transform_features(f_cov, COV_COLS)
    # Canali espliciti di missingness (1.0 = mancante) per le 8 variabili meteorologiche.
    hist_weather_missing = (~h_observed[:, WEATHER_COLS]).astype(np.float32)
    fut_weather_missing = (~f_observed[:, WEATHER_COLS]).astype(np.float32)

    # Meteo continuo: forward fill con continuita' history -> future.
    # Precipitazioni e nubi: zero normalizzato (= media), mai propagazione.
    hist_cov = np.where(np.isfinite(hist_norm[:, COV_COLS]), hist_norm[:, COV_COLS], 0.0).astype(np.float32)
    fut_cov = np.where(np.isfinite(fut_norm), fut_norm, 0.0).astype(np.float32)
    # Concatena history e future sulle sole colonne meteo continue così l'ultimo valore storico prosegue nel futuro.
    continuous = _forward_fill_2d(np.concatenate([hist_norm[:, WEATHER_FFILL_COLS],
                                                   fut_norm[:, WEATHER_FFILL_COLS]], axis=0))
    hist_cov[:, WEATHER_FFILL_COLS] = continuous[:len(h)]
    fut_cov[:, WEATHER_FFILL_COLS] = continuous[len(h):]
    # Le VI storiche vengono propagate in avanti tra un'acquisizione clear-sky e la successiva.
    hist_vi = _forward_fill_2d(hist_norm[:, HIST_TARGET_COLS])

    # 4) Costruzione della sequenza giornaliera storica (Th x 31): aggiunge flag clear-sky e giorni dall'ultimo clear-sky.
    is_clear = np.zeros(len(h), dtype=bool)
    is_clear[clear] = True
    last_clear_pos = np.maximum.accumulate(np.where(is_clear, np.arange(len(h)), -1))
    days_since_clear = (np.arange(len(h)) - last_clear_pos).astype(np.float32)[:, None] / 10.0
    history_seq = np.concatenate([hist_cov, hist_vi, is_clear[:, None], days_since_clear,
                                   hist_weather_missing], axis=1).astype(np.float32)

    # 5) Costruzione della sequenza giornaliera futura (Tf x 28): aggiunge flag target e distanza dall'ultimo clear-sky.
    is_target_day = np.zeros((len(f), 1), dtype=np.float32)
    is_target_day[ftp, 0] = 1.0
    # Giorni nuvolosi in coda alla history dopo l'ultima acquisizione clear-sky (0 sul train standard).
    trailing = len(h) - 1 - int(clear[-1])
    days_from_now = (np.arange(1, len(f) + 1, dtype=np.float32) + trailing)[:, None] / 15.0
    future_seq = np.concatenate([fut_cov, is_target_day, days_from_now, fut_weather_missing],
                                axis=1).astype(np.float32)

    # 6) Vista compatta storica (3 step clear-sky x 30): campiona i soli giorni clear-sky e aggiunge il gap in giorni / 10.
    hist_delta = np.zeros((HISTORY_CLEAR_SKY_STEPS, 1), dtype=np.float32)
    hist_delta[1:, 0] = np.diff(clear) / 10.0
    hist_clear_steps = np.concatenate([hist_cov[clear], hist_vi[clear],
                                       hist_weather_missing[clear], hist_delta], axis=1).astype(np.float32)

    # 7) Vista compatta futura (3 step target x 35): per ogni intervallo tra un target e il successivo
    #    combina covariate al giorno target, media meteo grezza dell'intervallo, frazione missing e durata dell'intervallo.
    future_steps = []
    prev = 0
    for i, pos in enumerate(ftp):
        pos = int(pos)
        # Usa fut_norm (non forward-filled) per non distorcere le medie con valori ripetuti nei giorni mancanti.
        raw_interval = fut_norm[prev:pos + 1, WEATHER_COLS]
        mean = _safe_nanmean_axis0(raw_interval)
        missing = (~f_observed[prev:pos + 1, WEATHER_COLS]).mean(axis=0).astype(np.float32)
        # Il primo intervallo include anche eventuali giorni trailing dopo l'ultimo clear-sky storico.
        delta = np.array([(pos - prev + 1 + (trailing if i == 0 else 0)) / 10.0], dtype=np.float32)
        future_steps.append(np.concatenate([fut_cov[pos], mean, missing, delta]))
        prev = pos + 1
    future_step_features = np.stack(future_steps, axis=0).astype(np.float32)

    # 8) Restituisce il campione completo conforme al Data Contract (entrambi i formati + maschere + metadati + target).
    return {
        "history_seq": history_seq,
        "future_seq": future_seq,
        "hist_clear_steps": hist_clear_steps,
        "future_step_features": future_step_features,
        "history_observed_mask": h_observed.astype(bool, copy=False),
        "future_observed_mask": f_observed.astype(bool, copy=False),
        "history_clear_positions": clear.astype(np.int64),
        "future_target_positions": ftp,
        "last_clear_target_norm": last_norm,
        "last_clear_target_raw": last_raw,
        "climate_idx": np.int64(CLIMATE_TO_IDX.get(str(climate), 0)),
        "target_norm": target_norm,
        "target_raw": target_raw,
        "target_valid": target_valid.astype(np.float32),
        "has_target": bool(has_target),
    }
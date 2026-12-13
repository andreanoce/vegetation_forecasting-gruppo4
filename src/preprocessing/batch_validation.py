"""Controlli strutturali sui batch giornalieri e compatti."""
import torch
from src.preprocessing.preprocessing import FUTURE_SEQ_DIM, FUTURE_STEP_DIM, HIST_STEP_DIM, HISTORY_SEQ_DIM

def verify_batch(batch: dict[str, torch.Tensor]) -> None:
    """Verifica forme, finitezza, padding, maschere e posizioni dei target."""
    # Dimensione del batch dedotta dal tensore delle sequenze storiche giornaliere,
    b = batch["history_seq"].shape[0]

    # 1) Controllo forma delle sequenze giornaliere 3D: (batch, lunghezza_max_batch, n_canali).
    for key, dim in (("history_seq", HISTORY_SEQ_DIM), ("future_seq", FUTURE_SEQ_DIM)):
        x = batch[key]
        if x.ndim != 3 or x.shape[0] != b or x.shape[-1] != dim:
            raise AssertionError(f"Shape errata: {key}: {tuple(x.shape)}")

    # 2) Controllo forma esatta di tutti i tensori a lunghezza fissa (3 step storici, 3 step target, 3 indici VI).
    expected = {
        "hist_clear_steps": (b, 3, HIST_STEP_DIM), "future_step_features": (b, 3, FUTURE_STEP_DIM),
        "history_clear_positions": (b, 3), "future_target_positions": (b, 3),
        "last_clear_target_raw": (b, 3), "last_clear_target_norm": (b, 3),
        "target_raw": (b, 3, 3), "target_norm": (b, 3, 3), "target_valid": (b, 3, 3),
        "climate_idx": (b,), "is_spatial_val": (b,), "has_target": (b,),
    }
    for key, shape in expected.items():
        if tuple(batch[key].shape) != shape:
            raise AssertionError(f"Shape errata: {key}: {tuple(batch[key].shape)} != {shape}")

    # 3) Controllo finitezza su tutti i tensori floating-point del batch.
    # `last_clear_target_raw` può contenere NaN (vieta solo +/-Inf), tutti gli altri devono essere finiti.
    for key, x in batch.items():
        if torch.is_tensor(x) and x.is_floating_point():
            good = ~torch.isinf(x) if key == "last_clear_target_raw" else torch.isfinite(x)
            if not good.all():
                raise AssertionError(f"Valori non finiti in {key}")

    # 4) Controllo maschere temporali, lunghezze reali, azzeramento del padding e posizioni clear-sky/target.
    for prefix, obs_dim, pos_key in (("history", 21, "history_clear_positions"),
                                     ("future", 18, "future_target_positions")):
        seq = batch[f"{prefix}_seq"]
        valid = batch[f"{prefix}_valid_mask"]
        observed = batch[f"{prefix}_observed_mask"]
        lengths = batch[f"{prefix}_lengths"]
        # Le maschere di validità temporale e di osservazione per canale devono essere booleane.
        if valid.dtype != torch.bool or observed.dtype != torch.bool:
            raise AssertionError("Maschere non booleane.")
        if tuple(valid.shape) != tuple(seq.shape[:2]) or tuple(observed.shape) != (*seq.shape[:2], obs_dim):
            raise AssertionError("Shape delle maschere non valida.")
        # `valid_mask` deve essere True esattamente sui primi `lengths[i]` giorni e False sul padding a destra.
        expected_valid = torch.arange(seq.shape[1], device=seq.device)[None, :] < lengths[:, None]
        if not torch.equal(valid, expected_valid) or torch.any(lengths <= 0) or torch.any(lengths > seq.shape[1]):
            raise AssertionError("Padding o lunghezze non coerenti.")
        # Nei giorni di padding (`~valid`) non devono esistere osservazioni né valori numerici diversi da 0.
        if observed[~valid].any() or (seq[~valid] != 0).any():
            raise AssertionError("Il padding contiene osservazioni o valori non nulli.")
        # Gli indici dei 3 giorni clear-sky/target devono essere interi long, dentro [0, length-1] e strettamente crescenti.
        pos = batch[pos_key]
        if pos.dtype != torch.long or not ((pos >= 0) & (pos < lengths[:, None])).all() or not (pos.diff(dim=1) > 0).all():
            raise AssertionError(f"Posizioni non valide: {pos_key}")

    # 5) Coerenza tra le maschere individuali, i canali derivati e le due rappresentazioni.
    #    - history: flag acquisizione clear-sky al canale 21; maschere missing delle 8 meteo ai canali 23..30.
    #    - future:  flag giorno target al canale 18; maschere missing delle 8 meteo ai canali 20..27.
    for prefix, offset, flag, pos_key in (("history", 23, 21, "history_clear_positions"),
                                          ("future", 20, 18, "future_target_positions")):
        seq = batch[f"{prefix}_seq"]
        valid_days = batch[f"{prefix}_valid_mask"]
        observed = batch[f"{prefix}_observed_mask"]
        # Nei giorni validi i canali di missingness meteo in `seq` devono coincidere con `~observed[..., :8]`.
        if not torch.equal(seq[..., offset:offset + 8][valid_days], (~observed[..., :8][valid_days]).float()):
            raise AssertionError(f"Maschere meteo non coerenti: {prefix}")
        # Il canale flag deve valere 1.0 esattamente nelle 3 posizioni di `pos_key` e 0.0 altrove.
        flags = torch.zeros_like(valid_days)
        flags.scatter_(1, batch[pos_key], True)
        if not torch.equal(seq[..., flag], flags.float()):
            raise AssertionError(f"Flag acquisizioni non coerenti: {prefix}")

    # 6) Coerenza tra vista compatta (3 step) e vista giornaliera: i canali base estratti via `gather` devono coincidere.
    h_idx = batch["history_clear_positions"].unsqueeze(-1).expand(-1, -1, 21)
    f_idx = batch["future_target_positions"].unsqueeze(-1).expand(-1, -1, 18)
    if not torch.equal(batch["hist_clear_steps"][..., :21], batch["history_seq"][..., :21].gather(1, h_idx)):
        raise AssertionError("Rappresentazioni storiche non coerenti.")
    if not torch.equal(batch["future_step_features"][..., :18], batch["future_seq"][..., :18].gather(1, f_idx)):
        raise AssertionError("Rappresentazioni future non coerenti.")

    # 7) Controllo etichette target: `target_valid` binaria (0/1), nulla se `has_target` è False, e valori placeholder
    # (`target_raw`/`target_norm`) rigorosamente azzerati dove `target_valid == 0`.
    valid = batch["target_valid"]
    if not ((valid == 0) | (valid == 1)).all():
        raise AssertionError("target_valid non binaria.")
    if (valid[~batch["has_target"]] != 0).any():
        raise AssertionError("Target presenti in una finestra senza etichette.")
    if (batch["target_raw"][valid == 0] != 0).any() or (batch["target_norm"][valid == 0] != 0).any():
        raise AssertionError("Placeholder dei target mancanti non nulli.")
"""Ablation P.5.5: un solo intervento per ricetta, senza modificare il Dataset."""

from __future__ import annotations
from src.modeling.registry import AVAILABLE_MODELS as FAMILIES

# Elenco chiuso delle ablation supportate dal protocollo (incluso 'none' per il modello base).
ABLATIONS = ('none', 'no_decay', 'no_attention', 'no_calendar', 'no_future_weather', 'fixed_delays',
             'contrastive_aux')

def validate_ablation(family, value):
    # Verifica che la famiglia e l'ablation esistano e che gli interventi architetturali siano applicati solo al modello corretto.
    if family not in FAMILIES or value not in ABLATIONS:
        raise ValueError(f'Famiglia o ablation sconosciuta: {family}/{value}')
    if ((value == 'no_decay' and family != 'cnn_grud') or (value == 'no_attention' and family != 'tft')
            or (value in ('fixed_delays', 'contrastive_aux') and family != 'tcn_delay')):
        raise ValueError(f'Ablation {value} incompatibile con {family}.')
    return value


def mask_features(batch, value):
    """Interviene dopo il preprocessing, con copie: nessun inquinamento di cache.
    Daily history 31, future 28; compact history 30, future 35.
    Disabilita anche i canali derivati e le maschere del blocco interessato."""
    # Accetta solo ablation note e restituisce il batch invariato per gli interventi che non mascherano feature.
    if value not in ABLATIONS:
        raise ValueError('Ablation sconosciuta.')
    if value not in ('no_calendar', 'no_future_weather'):
        return batch
    # Definisce per ciascun tensore del batch la dimensione attesa dell'ultimo asse e gli intervalli di colonne da azzerare.
    if value == 'no_calendar':
        # Azzera le 7 colonne temporali/calendario (11..17) sia nella vista giornaliera sia in quella compatta e nelle maschere.
        blocks = {'history_seq': (31, ((11,18),)), 'future_seq': (28, ((11,18),)),
                  'hist_clear_steps': (30, ((11,18),)), 'future_step_features': (35, ((11,18),)),
                  'history_observed_mask': (21, ((11,18),)), 'future_observed_mask': (18, ((11,18),))}
    else:
        # Azzera gli 8 canali meteo futuri (0..7), le relative maschere di missingness/osservazione e le medie meteo di intervallo.
        blocks = {'future_seq': (28, ((0,8),(20,28))),
                  'future_step_features': (35, ((0,8),(18,34))),
                  'future_observed_mask': (18, ((0,8),))}
    # Clona solo i tensori interessati prima di azzerarli per non modificare il batch originale in-place.
    result = dict(batch)
    for key, (width, ranges) in blocks.items():
        x = batch[key]
        if x.ndim != 3 or x.shape[-1] != width:
            raise ValueError(f'Contratto ablation non valido: {key}.')
        x = x.clone()
        for start, stop in ranges:
            x[...,start:stop] = 0
        result[key] = x
    return result


def configure_model(model, family, hp):
    """Il checkpoint ricostruisce anche il comportamento non tensoriale."""
    # Valida l'ablation dalla configurazione `hp` e la registra come attributo sul modello.
    value = validate_ablation(family, hp.get('ablation', 'none'))
    model.ablation = value
    # Per `cnn_grud`: disattiva il decadimento temporale GRU-D e congela i relativi parametri gamma.
    if value == 'no_decay':
        model.encoder.disable_decay = True
        model.encoder.gamma_x_w.requires_grad_(False)
        model.encoder.gamma_x_b.requires_grad_(False)
        model.encoder.gamma_h.requires_grad_(False)
    # Per `tft`: rimuove il blocco di attenzione e il relativo gate dopo l'inizializzazione dei pesi condivisi.
    if value == 'no_attention':
        # I moduli sono costruiti prima del bypass: non cambia l'inizializzazione
        # dei blocchi condivisi a parita' di seed; non restano parametri inattivi.
        model.attention = None
        model.attn_gate = None
    # Per `tcn_delay`: blocca l'apprendimento dei ritardi mantenendo fissa la griglia iniziale dei tap.
    if value == 'fixed_delays':
        # Posizioni dei tap congelate alla griglia uniforme iniziale: stessi parametri, ritardi fissi.
        for delay in model.delay_parameters():
            delay.requires_grad_(False)
    # Per `tcn_delay`: abilita il ramo ausiliario contrastivo (InfoNCE) durante il training.
    if value == 'contrastive_aux':
        # Intervento additivo (non una rimozione): pinball + lambda * InfoNCE in training.
        # Il riferimento con lambda = 0 e' la ricetta 'none' della stessa famiglia.
        model.enable_contrastive()
    return model
# Data Contract — Preprocessing comune

Contratto del rilascio candidato `v0.1.0` (Preprocessing Foundation). Il dataset distribuito non viene modificato. La verifica del rilascio e i risultati disponibili sono documentati in [validation.md](validation.md).

## Provenienza e partizioni

- `train`: solo finestre fit del train ufficiale, non delle otto aree riservate, con ultimo giorno futuro e ultimo target precedenti al 1° luglio 2019.
- `train_val_s`: finestre delle otto aree riservate del train ufficiale.
- `train_val_t`: altre aree, con primo giorno storico dall'8 luglio 2019.
- `train_val`: unione disgiunta delle due validazioni interne.
- `val_id` (alias `id`), `ood_s` (alias `ood-s`), `ood_t` (alias `ood-t`): esclusivamente valutazione.
- `custom`: percorso esterno per inferenza (anche un singolo NPZ). Non abilita shuffle da training o augmentation.

Gli split noti si risolvono nelle rispettive directory ufficiali configurate; un percorso arbitrario non puo' diventare `train`. La root DATA puo' essere indicata via `GREENEARTHNET_DATA_DIR` oppure con la risoluzione automatica, anche attraverso un link simbolico. I file NPZ del fit devono risolversi all'interno del train ufficiale. Queste protezioni non certificano la provenienza di dati copiati o rinominati manualmente.

## Formato in ingresso

Gli NPZ ufficiali devono contenere history e future (21 colonne, ordine `FEATURE_NAMES`), history_mask, future_mask, history_timestamps, future_timestamps, target (3,3), target_mask, future_target_positions (3), target_timestamps, climate. Le maschere originali sono booleane (`True = mancante`). I JSON associati devono concordare su area, ordine di feature e target, numero e contenuto dei record. Le tre posizioni future devono essere intere, distinte, crescenti, nei limiti del future, con l'ultima nell'ultimo giorno futuro. I timestamp giornalieri devono essere consecutivi; le posizioni devono coincidere con le date target. La history deve contenere tre giorni con almeno un indice vegetativo osservato. Non vengono ricostruite arbitrariamente osservazioni mancanti e non si effettuano clipping delle posizioni. Le variabili di calendario devono essere disponibili.

Il campo `future_noise` non viene letto. Il futuro usa soltanto le 18 covariate gia' perturbate; le tre colonne vegetative future non sono input del modello. In caso di dati esterni, le maschere assenti possono essere inferite dai valori finiti, ma una maschera presente ha precedenza sui valori. Una cella non finita dichiarata osservata genera errore. I file ufficiali sono controllati piu' strettamente: maschere coerenti con finitezza, nessun infinito, nessun indice vegetativo futuro finito. I metadati JSON sono obbligatori negli split ufficiali; per custom, se assenti non si puo' certificare l'ordine dei campi e si assume l'ordine ufficiale. Sono ammessi file custom con future di 18 colonne e con target/target_mask/target_timestamps assenti, purché history, future, timeline e posizioni rispettino il contratto. Se target assente, `has_target=False` e `target_valid=0` per tutti gli elementi: i target sono soltanto placeholder, non misure. L'Hidden Test reale non e' ancora disponibile; la compatibilita' con uno schema diverso non e' garantita.

I file NPZ con array object richiedono `allow_pickle=True`: caricare solo dati attendibili.

## Scaler

La trasformazione e' `arcsinh((x - mean) / sqrt(var + eps))`, con `eps=1e-5` per gli scaler ufficiale e fit-only. Le 21 statistiche di feature sono distinte dalle tre statistiche di target. La stima fit-only usa le osservazioni valide non imputate delle finestre di fit, con history + 18 covariate future perturbate; varianza di popolazione (ddof=0), accumulo incrementale float64. Giorni ripetuti in finestre sovrapposte sono conteggiati piu' volte: la pesatura e' per riga-finestra, non per giorno unico. Lo scaler ufficiale resta disponibile. `ArcsinhScaler()` usa il file ufficiale (verificato contro le statistiche integrate), oppure il fallback integrato se il file non e' presente. `ArcsinhScaler.fit_on_train()` stima solo sul train ufficiale. Lo scaler va passato esplicitamente a ogni Dataset/DataLoader e riutilizzato per training, validazione e inferenza. Nell'orchestratore il default per check/train e' `fit_only`; l'inferenza richiede una scelta esplicita, preferibilmente il JSON o le statistiche salvate nel checkpoint di training.

`to_dict()`/`from_dict()` e `to_json()`/`from_json()` conservano statistiche, eps e provenienza. Per fit-only vengono registrati protocollo di split, conteggio delle finestre, SHA256 degli identificativi posizionali del fit e conteggi validi. L'hash degli ID non certifica l'integrita' del contenuto numerico. La stima non avviene negli split di evaluation. I percorsi di output dello scaler devono essere esterni alla directory DATA. Non si applica clipping implicito nell'inversa: overflow o input infiniti generano errore.

Per `inverse_transform_target()` specificare `target_axis=-1` su `(B,3,3)` e `target_axis=-2` su `(B,3,3,3)` (o `(3,3,3)` senza batch). Da tre dimensioni in su l'asse e' obbligatorio per evitare ambiguita'. Per vettori e matrici semplici il default e' l'ultimo asse. I NaN che rappresentano missing restano NaN nello scaler; il preprocessing applica le maschere.

## Rappresentazione di un campione

`T_h` e `T_f` sono variabili. I valori sono `float32`, salvo tipi specificati. Tutti gli input numerici sono finiti; `last_clear_target_raw` puo' contenere NaN se un indice non e' mai stato osservato.

| Chiave | Shape per finestra | Significato |
|---|---|---|
| `history_seq` | `(T_h,31)` | 18 covariate normalizzate e imputate; 3 indici storici normalizzati e imputati; flag clear-sky; tempo dall'ultima acquisizione (/10); 8 flag meteo mancante |
| `future_seq` | `(T_f,28)` | 18 covariate; flag giorno target; tempo dall'ultima acquisizione storica (/15); 8 flag meteo mancante |
| `hist_clear_steps` | `(3,30)` | 18 covariate; 3 indici storici; 8 flag meteo mancante; intervallo fra acquisizioni (/10), primo intervallo zero |
| `future_step_features` | `(3,35)` | 18 covariate del giorno target; 8 medie meteo normalizzate su valori osservati nell'intervallo; 8 frazioni di missing meteo; durata intervallo (/10), inclusi eventuali giorni storici dopo l'ultima acquisizione nel primo intervallo |
| `history_observed_mask` | `(T_h,21)` bool | `True` = osservazione disponibile, prima dell'imputazione (dopo eventuale dropout) |
| `future_observed_mask` | `(T_f,18)` bool | Idem, solo covariate ammesse |
| `history_clear_positions` | `(3,)` int64 | Posizioni delle acquisizioni nella history |
| `future_target_positions` | `(3,)` int64 | Posizioni dei target nel future |
| `last_clear_target_raw` | `(3,)` | Ultimo valore effettivamente osservato per indice, scala originale |
| `last_clear_target_norm` | `(3,)` | Lo stesso nella scala dei target, zero se mancante |
| `climate_idx` | scalare int64 | Codifica `CLIMATE_CLASSES`; 0 = unknown |
| `is_spatial_val` | scalare bool | Appartenenza alla validation spaziale interna, non OOD-S ufficiale |
| `target_norm` | `(3,3)` | Step, indice; target normalizzati, zero dove non validi |
| `target_raw` | `(3,3)` | Step, indice; scala originale, zero dove non validi |
| `target_valid` | `(3,3)` | Float binario: 1 = valido, 0 = da escludere |
| `has_target` | scalare bool | Presenza del campo target nel file; non garantisce che ogni target sia valido |

Il forward fill e' causale per le sette variabili meteo continue e gli indici storici; i mancanti all'inizio restano zero normalizzato (= media nello spazio originale). Il forward fill meteo prosegue dalla history nel future. Pioggia e nubi mancanti assumono zero normalizzato con maschera. Lo zero normalizzato non indica zero fisico. Il dropout meteo opzionale imposta a zero i canali selezionati, aggiorna maschere e aggregati, senza mutare la cache. Il dropout climatico e meteo sono disabilitati di default e applicabili solo al fit.

## Batch PyTorch

`collate_greenearthnet` aggiunge il padding a destra, a zero, per `history_seq` e `future_seq` e per le corrispondenti maschere. Le dimensioni massime sono calcolate nel singolo batch. Tutti gli altri tensori vengono impilati lungo l'asse batch. `history_lengths` e `future_lengths` sono `(B,)` int64. `history_valid_mask` e `future_valid_mask` sono `(B,T_max)` bool, **True = giorno reale**, non padding. `history_observed_mask` e `future_observed_mask` sono False sui giorni di padding. `target_valid` rimane float32 per compatibilita' con la loss esistente. Ground truth `(B,3,3)`, predizioni `(B,3,3,3)` con ordine batch, step, indice, quantile (0.1, 0.5, 0.9).

Non passare al modello `target_norm`, `target_raw`, `target_valid` o `has_target`; servono a loss ed evaluation, non alla generazione della previsione. I placeholder non devono essere valutati come osservazioni. L'evaluator dovra' gestire esplicitamente l'inferenza senza etichette (A.4/A.5).

`sample_ids`, `semantic_keys`, `partitions`, `area`, `climate` sono metadati sul Dataset, non nei batch. L'ID posizionale `split/cartella_relativa/file.npz:indice` e' univoco nello snapshot e non e' un ID geografico universale. La chiave semantica combina area, CSV, inizio/fine history e date target. Non tutte le chiavi semantiche degli split ufficiali sono univoche; il benchmark conserva ogni finestra originale. La diagnostica segnala le collisioni. La validazione interna al train richiede chiavi semantiche uniche. Preprocessing lazy, dati grezzi in RAM, cache delle finestre trasformate opzionale (default False); `num_workers=0` consigliato inizialmente su Mac/Windows per evitare copie dei dati tra processi.

## Compatibilita' da completare con modeling ed evaluation

L'interfaccia di Andrea mantiene nomi e dimensioni originali. Gabriele usa history/future, observed, padding e target_positions: l'adattamento deve derivare `history` dai primi 21 canali di `history_seq`, `future` dai primi 18 di `future_seq` (eventuali tre colonne segnaposto esplicitamente non osservate solo se necessarie), `history_observed` dalle maschere individuali, `history_padding`/`future_padding` come negazione delle valid_mask, `target_positions` da `future_target_positions`, `target` da `target_norm`, `last_observed_raw` da `last_clear_target_raw`. I modelli non sono ancora integrati e l'adattatore definitivo verra' verificato con i colleghi in A.5.

## Verifica del contratto

La suite `unittest` verifica casi sintetici e regressioni. `scripts/verifica_integrazione.py` controlla ogni batch delle sei partizioni assegnate, inclusi padding, maschere, forme, coerenza daily/compact, inversa sui target validi, unicita' posizionale e unione della validation interna. Non certifica la compatibilita' di architetture non ancora integrate. I risultati e i limiti sono in [validation.md](validation.md).

---

## Estensione A.5.1a validata

`src/Eval/contracts.py` definisce la allowlist `model_inputs(batch, device)`. Le reti importate ricevono il batch comune e internamente derivano `history`, `future`, observed numeriche, padding booleano e posizioni target. Non vengono ricreate colonne vegetative future. Le teste residuali leggono `last_clear_target_norm` (zero se l'indice non e' mai stato osservato). `target_raw`, `target_norm`, `target_valid`, `has_target`, `is_spatial_val` e gli ID non entrano nel forward. Il wrapper `IndexedDataset` aggiunge `sample_ids` ai batch di evaluation, senza cambiare il Dataset o la cache originali. I nomi e le dimensioni della Foundation non cambiano.

Output `(B,3,3,3)`: modelli neurali in scala target normalizzata, baseline in scala originale; evaluator verifica forma, finitezza e monotonia prima e dopo l'inversa. In `predict` non si utilizzano etichette; l'NPZ contiene soltanto `y_pred` e `sample_ids`, con diagnostiche indipendenti dai target. In `eval` tutte le finestre devono dichiarare `has_target=True` e la maschera deve essere presente e binaria; dataset misti senza etichette vanno usati in predict. `fit` ed evaluation interna condividono il protocollo originale. Scaler e architetture vengono ricostruiti dal checkpoint; i checkpoint precedenti non sono accettati automaticamente. Test sui sorgenti integrati, CPU e MPS superati.

---

## Estensione A.5.1b (validata)

Nessuna variazione al batch comune: i target non entrano nel forward. Il wrapper `CalibratedModel` applica l'inversa dei target una sola volta e restituisce predizioni raw, stessa shape (B, 3, 3, 3), `output_is_normalized=False`. La mediana e' invariata e i fattori per indice sono finiti e non negativi. Il checkpoint conserva il modello generale non wrappato, scaler, provenienza e un record `calibration` con schema, scala, ordine di target/quantili, fattori, conteggi, hash del checkpoint genitore e reservation. La provenienza `calibration_reserved` e' separata dalla validation utilizzata per early stopping; ricostruzione delle partizioni per area, seed e hash degli ID prima del fit di calibration. Il checkpoint del fine-tuning conserva la provenienza delle finestre effettivamente utilizzate, il riferimento al genitore, il budget di step e la ricetta per ricostruire la selection. I checkpoint di debug rimangono tali anche nelle varianti derivate.

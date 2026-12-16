# Forecasting Vegetation Health from Satellite Time Series

**Deep Learning Project · Gruppo 4**

Gianluca Addorisio · Gabriele Di Marzio · Andrea Nocera

## Obiettivo

Prevedere NDVI, GNDVI ed EVI alle prossime tre acquisizioni satellitari clear-sky, a partire dalle tre acquisizioni storiche, dal meteo osservato e dalle covariate future perturbate fornite dal benchmark derivato da GreenEarthNet. Le acquisizioni sono irregolari: circa 14 giorni è un orizzonte indicativo, non tre giorni consecutivi. I modelli elaborano serie temporali aggregate sui pixel agricoli validi, non immagini satellitari. Gli indici sono proxy dello stato vegetativo, non misure dirette della resa o dello stress idrico.

Ogni rete produce i quantili 0.1, 0.5 e 0.9 per ciascun indice e step per un totale di 27 valori per finestra (output `(B,3,3,3)`). La mediana è la previsione puntuale. Q10–q90 definisce un intervallo predittivo di livello nominale 80%.

## Installazione

Eseguire i comandi dalla radice del progetto, dove si trova `run_evaluation.py`. L'ambiente di riferimento del repository usa Python 3.13. Creare e attivare un ambiente virtuale con i comandi per il proprio sistema.

**Windows · PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux e macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

**Tutti i sistemi**

```bash
python -m pip install -r requirements.txt
python -m pip check
python run_evaluation.py --help
```

L'ultimo comando mostra le opzioni disponibili anche senza dataset. Per eseguire la suite di test seguire la sezione [Verifiche e riproducibilità](#verifiche-e-riproducibilità).

## Valutazione su un test set esterno

Il modello finale è **`ensemble_calibrated`**. Per valutarlo su CPU, sostituire `./test_esterno` con il percorso della cartella che contiene i dati del test.

```bash
python run_evaluation.py --test "./test_esterno" --model ensemble_calibrated --device cpu --out "./risultati_valutazione"
```

### Dati richiesti

Il dataset va fornito separatamente. Per ogni area servono due file con lo stesso nome di base, pari al codice dell'area, ad esempio `29SPC.npz` e `29SPC.json`: il nome dei file deve coincidere con il campo `area` del JSON, come nei file distribuiti con il dataset. Il programma cerca le coppie anche nelle sottocartelle. Usare una cartella dedicata allo split da valutare e salvare i risultati fuori da questa cartella.

- Il file NPZ contiene le serie storiche e future, le maschere, i riferimenti temporali, il clima e le posizioni delle acquisizioni da prevedere.
- Il file JSON descrive le feature, i target e i metadati delle finestre.
- Per calcolare le metriche, il programma richiede anche `target` e `target_mask` di forma `(N, 3, 3)`. Una maschera vera esclude il valore dal calcolo. Se in tutti i file mancano entrambi i campi, il programma salva solo le previsioni (`sample_ids`, `y_pred`, `naive`) e stampa un riepilogo, senza creare `metrics.csv`. Se i file sono misti (alcuni con target e altri senza) o se ne è presente uno solo dei due campi, il programma termina con un messaggio di errore.

Per l'elenco completo dei campi e il loro ordine consultare [Dataset e preprocessing](docs/data.md). I nomi `val_id`, `ood_s` e `ood_t` sono riservati agli split ufficiali. Per una cartella esterna usare un nome diverso.

### Checkpoint e scelta del modello

La cartella [checkpoints_finali/ensemble/](checkpoints_finali/ensemble/) contiene i tre file necessari per la valutazione.

| File | Contenuto |
|---|---|
| `cnn_grud.pt` | CNN-GRU-D con configurazione `no_calendar` |
| `gru_compact.pt` | GRU Compact |
| `ensemble_calibration.json` | Nomi e impronte SHA-256 dei membri, pesi e fattori di calibrazione |

Il programma ricostruisce le reti dai checkpoint e controlla che condividano lo stesso scaler. Per l'inferenza bastano i checkpoint, il JSON di calibrazione e i dati del test. La cartella `checkpoints_finali/ensemblefull/` contiene un esperimento aggiuntivo a cinque reti che il programma ignora.

| Opzione | Effetto |
|---|---|
| `--model ensemble_calibrated` | Valuta il modello finale con intervalli calibrati. |
| `--model ensemble` | Valuta la media dei quantili prima della calibrazione. |
| Senza `--model` | Valuta entrambe le versioni sugli stessi campioni. |
| `--device auto` | Seleziona in ordine CUDA, MPS o CPU. È la modalità predefinita. |
| `--batch 128` | Imposta il numero di finestre per batch. Il valore predefinito è 128. |
| `--checkpoint-dir` | Indica un percorso alternativo per la cartella dei checkpoint. |
| `--out` | Indica la cartella in cui creare una sottocartella per ogni esecuzione. |

Per scegliere il test da menu, eseguire `python run_evaluation.py`. L'opzione **1** permette di indicare il percorso del test esterno. Con `--test hidden` lo script cerca il percorso tramite `HIDDEN_TEST_DIR`, `GREENEARTHNET_HIDDEN_TEST_DIR` o una cartella `hidden*` e lo chiede se la ricerca fallisce. Per un'esecuzione automatica specificare direttamente il percorso.

### Come leggere i risultati

Per impostazione predefinita ogni esecuzione crea `risultati_valutazione/valutazione_AAAAMMGG_HHMMSS/`.

| File | Contenuto |
|---|---|
| `metrics.csv` | Una riga per modello, split e indice vegetativo. Con il comando iniziale si ottengono tre righe, una per indice. Non viene creato se il test non ha target. |
| `<modello>_<split>_predictions.npz` | Identificativi delle finestre (`sample_ids`), previsioni (`y_pred`), osservazioni (`y_true`, solo se il test ha target) e baseline di persistenza (`naive`). |
| `run_info.json` | Percorsi dei dati e dei checkpoint, modelli valutati, pesi, fattori di calibrazione, impronte dei file, quantili e test senza target (`unlabelled_tests`). |

`y_pred` ha forma `(N, 3, 3, 3)`. Gli assi corrispondono a finestra, acquisizione futura, indice (NDVI, GNDVI, EVI) e quantile (0.1, 0.5, 0.9). Per esempio, `y_pred[:, 0, 0, 1]` restituisce la mediana dell'NDVI per la prima acquisizione futura di ogni finestra.

## Verifiche e riproducibilità

### Test sintetici

Con l'ambiente virtuale attivo, installare le dipendenze di sviluppo ed eseguire i controlli dalla radice del progetto.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m src.scripts.campaign plan
```

La suite usa dati sintetici. Il comando `plan` verifica il piano degli esperimenti e mostra le configurazioni previste senza avviare l'addestramento.

### Dataset e split ufficiali

Estrarre i dati in `DATA/` nella radice del progetto oppure impostare `GREENEARTHNET_DATA_DIR` sul percorso della directory che contiene le seguenti sottocartelle.

| Uso | Sottocartella |
|---|---|
| Addestramento | `train_multi_output_clear_sky/` |
| ID | `val_chopped_multi_output_clear_sky/` |
| OOD-S | `ood-s_chopped_multi_output_clear_sky/` |
| OOD-T | `ood-t_chopped_multi_output_clear_sky/` |

Quando tutti e tre gli split di valutazione sono disponibili, il comando seguente calcola le metriche del modello finale per ciascuno split.

```bash
python run_evaluation.py --test ufficiale --model ensemble_calibrated
```

La valutazione usa [lo script delle metriche fornito dai docenti](src/evaluation/metrics.py). La tabella dei risultati riportata sotto deriva dalla campagna sperimentale completa. Per riprodurre le aggregazioni, il WIS e le analisi bootstrap consultare [Protocollo ed esperimenti](docs/experiments.md), che descrive anche i comandi di training, la selezione delle configurazioni e la calibrazione. La campagna su Colab ha usato versioni diverse da quelle fissate in `requirements.txt`, tra cui PyTorch 2.14.1+cu130 e NumPy 2.4.6. I dettagli dell'ambiente sono nella sezione 6 della stessa guida.

## Modelli e protocollo

| Famiglia | Rappresentazione | Parametri di riferimento | Ruolo effettivo |
|---|---|---:|---|
| CNN-GRU-D (`cnn_grud`) | Giornaliera | 182.898 | Finalista, configurazione ridotta senza calendario |
| TFT (`tft`) | Giornaliera | 366.996 | Confronto e ablation attention |
| GRU Compact (`gru_compact`) | Per acquisizione | 39.660 | Finalista |
| TSMixer (`tsmixer`) | Per acquisizione | 75.492 | Confronto |
| TCN-Delay (`tcn_delay`) | Giornaliera | 59.202 | Confronto e variante InfoNCE |

Le baseline sono Persistence puntuale/probabilistica, Ridge History puntuale/OOF/calibrata e Ridge Weather Future puntuale (diagnostica).

Il TRAIN distribuito contiene 104.699 finestre. 55.298 appartengono alle 31 aree crop60. Il protocollo usa 40.408 finestre fit, 5.491 selection e 5.520 calibration. 3.879 sono escluse al taglio temporale e 49.401 sono fuori crop60. Scaler, coefficienti delle baseline e pesi neurali sono stimati sul fit. Gli intervalli sono calibrati dopo la selezione. ID/OOD-S/OOD-T non sono filtrati crop60 e non guidano tuning o scelta del modello.

La campagna M0–M4 è stata completata il 12 dicembre 2026: 20 training scientifici M1–M4, 279 epoche, 44.082 aggiornamenti, Tesla T4 (CUDA), batch 256. M5 (specializzazione climatica) non è stata eseguita. Il commit del training è [`bd3f20db9220f4e8934e0d1601a63f20e9876c6c`](https://github.com/andreanoce/vegetation_forecasting-gruppo4/commit/bd3f20db9220f4e8934e0d1601a63f20e9876c6c), distinto dalle revisioni successive del software.

## Risultati

Prima dei test ufficiali abbiamo scelto **`ensemble_calibrated`** come modello finale. Combina CNN-GRU-D `no_calendar` (hidden 96, 48 canali, 105.714 parametri) e GRU Compact (hidden 64, 39.660 parametri), entrambe addestrate con seed 42. Per ogni finestra, le due reti producono i quantili separatamente. Il programma ne calcola la media con pesi uguali e applica i fattori di calibrazione agli intervalli di ciascun indice. Le due reti hanno complessivamente 145.374 parametri.

| Metrica pooled | ID | OOD-S | OOD-T |
|---|---:|---:|---:|
| Finestre | 3.336 | 25.576 | 6.511 |
| MAE | 0,05294 | 0,06856 | 0,05735 |
| RMSE | 0,08702 | 0,11327 | 0,09478 |
| WIS | 0,03541 | 0,04606 | 0,03900 |
| CRPS (trapezoidale) | 0,03183 | 0,04135 | 0,03487 |
| Coverage | 75,96% | 74,05% | 73,24% |
| Riduzione MAE vs Persistence | 23,57% | 25,47% | 21,35% |
| Riduzione MAE vs migliore baseline statistica per split | 16,00% | 16,44% | 13,01% |

Le metriche pooled sono in unità VI originali (eccetto le quantità adimensionali) e sono diagnostiche aggiuntive. Non sostituiscono le metriche per VI/split richieste dai docenti. Il CRPS è l'approssimazione dello script docente sui tre quantili. Il confronto con la migliore baseline per split è descrittivo, non una nuova selezione.

Tutte le cinque reti superano le baseline probabilistiche sulla selection M1. La CNN è la migliore rete individuale per WIS sulla selection in tutti e tre i seed. L'ensemble raw migliora la sua WIS dell'1,51%. La calibrazione migliora gli score probabilistici dell'ensemble nei test, ma rimane undercoverage rispetto all'80%. Nessuna superiorità rispetto al modello di riferimento dei docenti è qui attestata. Per risultati per VI, ablation, robustezza, limiti e provenienza: [esperimenti](docs/experiments.md).

## Struttura software

```text
src/
  core/          # identità, runtime, artifact I/O, percorsi, launcher (run_campaign, main_interattivo, ensemblefull)
  preprocessing/ # split, dataset, scaler, Data Contract
  modeling/      # registry, reti, loss, training, checkpoint, ensemble
  evaluation/    # baseline, Ridge, metriche, report, grafici
  protocol/      # manifest, campagna, gate, freeze, recovery
  scripts/       # ingressi CLI
configs/         # piano, manifest e lista crop60
scripts/eda/     # analisi storiche
tests/          # suite sintetica
docs/           # documentazione
checkpoints_finali/ # checkpoint e file di calibrazione
run_evaluation.py
```

## Documentazione

- [Architettura software ed evaluation](docs/architecture.md)
- [Dataset, preprocessing e partizioni](docs/data.md)
- [Modelli e baseline](docs/models.md)
- [Protocollo, risultati e riproducibilità](docs/experiments.md)
- [EDA storica, precedente a crop60](docs/eda.md)
- [Decision Log e cronologia](decision_log.md)

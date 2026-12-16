# Forecasting Vegetation Health from Satellite Time Series

**Deep Learning Project · Gruppo 4**

Gianluca Addorisio · Gabriele Di Marzio · Andrea Nocera

## Valutazione rapida sul test esterno

Per valutare il modello consegnato basta eseguire **`run_evaluation.py`** dalla root del repository: i checkpoint addestrati sono già inclusi in `checkpoints_finali/` e non serve né il training né il dataset di train.

```bash
python -m pip install -r requirements.txt
python run_evaluation.py --test /percorso/cartella_test
```

- La cartella di test deve contenere le coppie `<area>.npz` + `<area>.json` nel formato del dataset (con `target` e `target_mask` per calcolare le metriche).
- Se il test non contiene `target`/`target_mask`, lo script non si ferma: salva solo le predizioni (`*_predictions.npz` con `sample_ids` e `y_pred` di shape `(N, 3 step, 3 VI, 3 quantili)`) e stampa un riepilogo, senza `metrics.csv`.
- Senza `--test` lo script chiede interattivamente: `[1] Hidden test` (percorso della cartella) oppure `[2] Test ufficiali` (val_id, ood_s, ood_t presenti in `DATA/`).
- Viene valutato l'endpoint finale, l'ensemble a 2 membri di `checkpoints_finali/ensemble/`, nelle versioni `ensemble` ed `ensemble_calibrated`.
- I risultati (`metrics.csv` per indice/split, predizioni NPZ, `run_info.json`) sono salvati in `risultati_valutazione/valutazione_<data_ora>/` (cambiabile con `--out`). `--device auto|cpu|cuda|mps` sceglie il dispositivo.

Dettagli in [Evaluation del modello finale](#evaluation-del-modello-finale).

## Obiettivo

Prevedere NDVI, GNDVI ed EVI alle prossime tre acquisizioni satellitari clear-sky, a partire dalle tre acquisizioni storiche, dal meteo osservato e dalle covariate future perturbate fornite dal benchmark derivato da GreenEarthNet. Le acquisizioni sono irregolari: circa 14 giorni è un orizzonte indicativo, non tre giorni consecutivi. I modelli elaborano serie temporali aggregate sui pixel agricoli validi, non immagini satellitari. Gli indici sono proxy dello stato vegetativo, non misure dirette della resa o dello stress idrico.

Ogni rete produce i quantili 0.1, 0.5 e 0.9 per ciascun indice e step (27 valori per finestra; output `(B,3,3,3)`). La mediana è la previsione puntuale; q10–q90 definisce un intervallo predittivo di livello nominale 80%.

## Modelli e protocollo

| Famiglia | Rappresentazione | Parametri di riferimento | Ruolo effettivo |
|---|---|---:|---|
| CNN-GRU-D (`cnn_grud`) | Giornaliera | 182.898 | Finalista, configurazione ridotta senza calendario |
| TFT (`tft`) | Giornaliera | 366.996 | Confronto e ablation attention |
| GRU Compact (`gru_compact`) | Per acquisizione | 39.660 | Finalista |
| TSMixer (`tsmixer`) | Per acquisizione | 75.492 | Confronto |
| TCN-Delay (`tcn_delay`) | Giornaliera | 59.202 | Confronto e variante InfoNCE |

Le baseline sono Persistence puntuale/probabilistica, Ridge History puntuale/OOF/calibrata e Ridge Weather Future puntuale (diagnostica).

Il TRAIN distribuito contiene 104.699 finestre; 55.298 appartengono alle 31 aree crop60. Il protocollo usa 40.408 finestre fit, 5.491 selection e 5.520 calibration; 3.879 sono escluse al taglio temporale e 49.401 sono fuori crop60. Scaler, coefficienti delle baseline e pesi neurali sono stimati sul fit; gli intervalli sono calibrati dopo la selezione. ID/OOD-S/OOD-T non sono filtrati crop60 e non guidano tuning o scelta del modello.

La campagna M0–M4 è stata completata il 12 dicembre 2026: 20 training scientifici M1–M4, 279 epoche, 44.082 aggiornamenti, Tesla T4 (CUDA), batch 256. M5 (specializzazione climatica) non è stata eseguita. Il commit del training è [`bd3f20db9220f4e8934e0d1601a63f20e9876c6c`](https://github.com/andreanoce/vegetation_forecasting-gruppo4/commit/bd3f20db9220f4e8934e0d1601a63f20e9876c6c), distinto dalle revisioni successive del software.

## Risultati

L'endpoint designato nel freeze, prima dei test ufficiali, è **`ensemble_calibrated`**: CNN-GRU-D `no_calendar` (hidden 96, 48 canali; 105.714 parametri) e GRU Compact (hidden 64; 39.660 parametri), entrambe seed 42. Media 50/50 dei quantili raw, seguita da calibrazione empirica degli intervalli per indice. I due membri richiedono complessivamente 145.374 parametri e due forward; non è una media dei pesi delle reti.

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

Le metriche pooled sono in unità VI originali (eccetto le quantità adimensionali) e sono diagnostiche aggiuntive; non sostituiscono le metriche per VI/split richieste dai docenti. Il CRPS è l'approssimazione dello script docente sui tre quantili. Il confronto con la migliore baseline per split è descrittivo, non una nuova selezione.

Tutte le cinque reti superano le baseline probabilistiche sulla selection M1. La CNN è la migliore rete individuale per WIS sulla selection in tutti e tre i seed; l'ensemble raw migliora la sua WIS dell'1,51%. La calibrazione migliora gli score probabilistici dell'ensemble nei test, ma rimane undercoverage rispetto all'80%. Nessuna superiorità rispetto al modello di riferimento dei docenti è qui attestata. Per risultati per VI, ablation, robustezza, limiti e provenienza: [esperimenti](docs/experiments.md).

## Installazione e quick start senza dati reali

Dalla root del repository, con Python 3.13 (3.13.7 nell'ambiente R.4 macOS arm64):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python run_evaluation.py --help
```

Su Windows, usare `py -3.13 -m venv .venv` e `.\.venv\Scripts\Activate.ps1` in PowerShell. Per la suite sintetica installare `requirements-dev.txt` (include i requisiti runtime, pytest e Jupyter). I pin della repository e le versioni registrate nel training Colab non coincidono integralmente: vedere [riproducibilità](docs/experiments.md#6-riproducibilità-e-consegna). Non sostituire arbitrariamente i pin.

Controllo sintetico facoltativo (shell POSIX/macOS/Linux; non avvia il training scientifico):

```bash
SYNTH=$(mktemp -d)
mkdir -p "$SYNTH/data" "$SYNTH/mpl"
GREENEARTHNET_DATA_DIR="$SYNTH/data" A51_TEST_DEVICE=cpu \
  PYTORCH_ENABLE_MPS_FALLBACK=0 MPLBACKEND=Agg MPLCONFIGDIR="$SYNTH/mpl" \
  python -m pytest -q
python -m src.scripts.campaign plan
python -m src.scripts.pipeline --mode pipeline --device cpu \
  --run-dir "$SYNTH/dry-run-only" --dry-run
```

`all` nella CLI pipeline conserva il significato storico CNN-GRU-D + TFT, non l'intera campagna. Le evidenze storiche R.4 non costituiscono un nuovo collaudo del branch corrente.

## Dati e training

Il dataset non è incluso. Estrarlo nella directory `DATA/` o impostare `GREENEARTHNET_DATA_DIR` sulla root autorizzata. Consultare [dataset e preprocessing](docs/data.md) per formato, partizioni, maschere e tensori. Per la ricetta di training, i comandi e il doppio freeze consultare [esperimenti](docs/experiments.md#5-esecuzione-e-artefatti). La procedura è documentata per riproducibilità: non occorre addestrare di nuovo, ricalibrare o rieseguire la sessione ufficiale completata.

## Evaluation del modello finale

Il launcher [`run_evaluation.py`](run_evaluation.py) consente di valutare checkpoint esistenti su dati esterni autorizzati con etichette (`<area>.npz` e `<area>.json`, inclusi `target` e `target_mask`). Non richiede il TRAIN per ricostruire lo scaler, perché questo è incorporato nei checkpoint. Il runner è distinto dal Final Protocol che ha prodotto la campagna ufficiale.

I checkpoint sono inclusi nel repository, in `checkpoints_finali/` (ogni sottocartella con `ensemble_calibration.json` è un ensemble):

```text
checkpoints_finali/
  ensemble/        cnn_grud.pt, gru_compact.pt, ensemble_calibration.json        # endpoint designato
  ensemblefull/    cnn_grud.pt, gru_compact.pt, tcn_delay.pt, tft.pt, tsmixer.pt,
                   ensemble_calibration.json                                      # analisi aggiuntiva
```

I membri sono i checkpoint non calibrati seed 42; ciascun JSON contiene membri, pesi, fattori e digest dei membri. `ensemblefull/` è prodotto da [`src/core/ensemblefull.py`](src/core/ensemblefull.py), che riusa i checkpoint della campagna (miglior run per famiglia in M1–M4) e calibra l'ensemble a cinque sulla metà riservata della validation: è un'analisi successiva al freeze, l'endpoint designato resta `ensemble_calibrated`. Vedere [architettura](docs/architecture.md#3-evaluation-di-consegna).

Da root:

```bash
python run_evaluation.py
```

All'avvio il runner mostra due opzioni: `[1] Hidden test`, che chiede il percorso della cartella del test (se trova già una cartella `hidden*`, o `HIDDEN_TEST_DIR` / `GREENEARTHNET_HIDDEN_TEST_DIR`, la propone come default), e `[2] Test ufficiali`, che usa val_id, ood_s e ood_t già presenti in DATA. Senza domande: `--test hidden|ufficiale|<percorso>`. Valuta solo l'ensemble a 2 finalisti di `checkpoints_finali/ensemble/`, nelle versioni `ensemble` ed `ensemble_calibrated` (`--model` per limitarle); `ensemblefull/` viene ignorato. `--device auto` seleziona CUDA, MPS o CPU. Il runner salva `metrics.csv` per indice/split, NPZ delle predizioni e `run_info.json` in `risultati_valutazione/valutazione_<data_ora>/` (o sotto `--out`); non produce i report WIS/bootstrap completi del Final Protocol.

Il test nascosto dei docenti usa, secondo la comunicazione del 4 dicembre 2026, il medesimo formato NPZ/JSON con target e maschera. Il runner è stato verificato da un clone pulito del repository con i checkpoint inclusi, sia su un hidden test simulato nello stesso formato sia sui tre test ufficiali, dove riproduce le metriche riportate in [Risultati](#risultati).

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
checkpoints_finali/ # checkpoint addestrati consegnati (ensemble/ = endpoint finale, ensemblefull/ = analisi aggiuntiva)
run_evaluation.py
```

Lo script originale dei docenti è [`src/evaluation/metrics.py`](src/evaluation/metrics.py). Non modificarlo. I launcher di campagna e interattivo delegano a `src.scripts.campaign` e `src.scripts.interactive`; l'evaluation di consegna ha un ingresso autonomo.

## Stato della consegna e documentazione

Campagna, freeze, calibrazione e valutazione dei tre split ufficiali sono completati. I checkpoint finali sono inclusi nel repository in `checkpoints_finali/` e sono compatibili con la revisione corrente del codice, verificata con `run_evaluation.py` e con la suite di test. Nessuna relazione scientifica separata è prevista.

- [Architettura software ed evaluation](docs/architecture.md)
- [Dataset, preprocessing e partizioni](docs/data.md)
- [Modelli e baseline](docs/models.md)
- [Protocollo, risultati e riproducibilità](docs/experiments.md)
- [EDA storica, precedente a crop60](docs/eda.md)
- [Decision Log e cronologia](decision_log.md)

Le evidenze storiche non costituiscono istruzioni operative correnti. Dati grezzi, archivi congelati della campagna e risultati completi non sono inclusi nel repository; i checkpoint necessari alla valutazione sono in `checkpoints_finali/`.

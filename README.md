# Forecasting Vegetation Health from Satellite Time Series

**Deep Learning Project · Gruppo 4**

Gianluca Addorisio · Gabriele Di Marzio · Andrea Nocera

## Obiettivo

Il progetto usa le serie temporali di GreenEarthNet per prevedere NDVI, GNDVI ed EVI nelle tre acquisizioni satellitari successive a cielo sereno. Per ogni finestra, i modelli ricevono tre acquisizioni storiche, i dati meteorologici osservati e le covariate future perturbate del benchmark. Le serie aggregano i valori dei pixel agricoli validi. La distanza tra le acquisizioni varia e l'orizzonte di previsione è indicativamente di 14 giorni.

Per ciascun indice e acquisizione, le reti stimano i quantili 0,1, 0,5 e 0,9. La mediana fornisce la previsione puntuale e i due quantili estremi delimitano un intervallo predittivo di livello nominale 80%.

## Valutazione rapida sul test esterno

Dalla radice del repository, sostituire `./test_esterno` con il percorso della cartella del test. Per ogni area servono i file `<area>.npz` e `<area>.json` nel [formato del dataset](docs/data.md). Il nome dei file deve coincidere con il campo `area` del JSON (ad esempio `29SPC.npz` e `29SPC.json`), come nei file originali del dataset.

```bash
python -m pip install -r requirements.txt
python run_evaluation.py --test "./test_esterno" --model ensemble_calibrated
```

Lo script carica i due modelli e lo scaler da `checkpoints_finali/ensemble/`. Salva le previsioni e i parametri dell'esecuzione in `risultati_valutazione/valutazione_<data_ora>/`. Con dati etichettati calcola anche le metriche per indice. Per le opzioni e il formato degli output, vedere [Evaluation del modello finale](#evaluation-del-modello-finale).

## Modelli e protocollo

| Famiglia | Rappresentazione | Parametri di riferimento | Ruolo |
|---|---|---:|---|
| CNN-GRU-D (`cnn_grud`) | Giornaliera | 182.898 | Finalista, configurazione ridotta senza calendario |
| TFT (`tft`) | Giornaliera | 366.996 | Confronto e ablation attention |
| GRU Compact (`gru_compact`) | Per acquisizione | 39.660 | Finalista |
| TSMixer (`tsmixer`) | Per acquisizione | 75.492 | Confronto |
| TCN-Delay (`tcn_delay`) | Giornaliera | 59.202 | Confronto e variante InfoNCE |

Le baseline sono Persistence puntuale/probabilistica, Ridge History puntuale/OOF/calibrata e Ridge Weather Future puntuale (diagnostica).

Delle 104.699 finestre di training, 55.298 appartengono alle 31 aree crop60. Il taglio temporale esclude 3.879 finestre. Le restanti si suddividono in 40.408 per l’addestramento, 5.491 per la selezione del modello e 5.520 per la calibrazione degli intervalli. Lo scaler, i coefficienti delle baseline e i pesi delle reti sono stimati sulla sola partizione di addestramento. Gli split ID, OOD-S e OOD-T sono riservati alla valutazione e mantengono tutte le aree.

Gli esperimenti M1–M4 comprendono 20 addestramenti, per un totale di 279 epoche e 44.082 aggiornamenti su Tesla T4 (CUDA), con batch di 256 finestre. [Codice usato per il training](https://github.com/andreanoce/vegetation_forecasting-gruppo4/commit/bd3f20db9220f4e8934e0d1601a63f20e9876c6c)

## Risultati

Il modello finale **`ensemble_calibrated`** combina CNN-GRU-D `no_calendar` (hidden 96, 48 canali, 105.714 parametri) e GRU Compact (hidden 64, 39.660 parametri). Le due reti, addestrate con seed 42, hanno complessivamente 145.374 parametri. Per ogni finestra si calcola la media dei rispettivi quantili con pesi uguali, poi si calibrano gli intervalli separatamente per ciascun indice.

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

La tabella aggrega i risultati dei tre indici per split. MAE e RMSE sono espressi nella scala originale degli indici. Il CRPS è approssimato con il metodo dei trapezi sui tre quantili. La copertura osservata degli intervalli varia dal 73,24% al 75,96%, a fronte di un livello nominale dell'80%.

Sul set di selezione, CNN-GRU-D ottiene il WIS più basso tra le singole reti per tutti e tre i seed. La media dei quantili delle due reti riduce ulteriormente il WIS dell'1,51% prima della calibrazione. [Risultati per indice e studi di ablazione](docs/experiments.md)

## Installazione

Il progetto è stato testato dal gruppo con Python 3.12. I comandi seguenti usano Python 3.13, la versione adottata per il training su Colab. Le versioni delle librerie utilizzate durante gli esperimenti sono riportate nel [protocollo sperimentale](docs/experiments.md).

### Creazione dell'ambiente

Eseguire il blocco per il proprio sistema dalla radice del repository.

**Windows · PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux e macOS · Bash**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### Installazione e verifica

Con l'ambiente attivo, eseguire questi comandi in PowerShell o Bash.

```text
python -m pip install -r requirements.txt
python -m pip check
python run_evaluation.py --help
```

### Controllo sintetico facoltativo

Per la suite di test installare anche le dipendenze di sviluppo con `python -m pip install -r requirements-dev.txt`. Il file include le dipendenze di runtime e pytest per l'esecuzione della suite di test. I blocchi seguenti eseguono i test su CPU, verificano il piano e mostrano i comandi della pipeline in modalità `--dry-run`, senza avviare il training.

**Windows · PowerShell**

Usare una sessione dedicata con l'ambiente virtuale attivo. Chiuderla dopo il controllo, perché le variabili impostate in questo blocco indirizzano la sessione verso dati temporanei.

```powershell
$synth = Join-Path $env:TEMP ("greenearthnet-" + [guid]::NewGuid().ToString())
$env:GREENEARTHNET_DATA_DIR = Join-Path $synth "data"
$env:MPLCONFIGDIR = Join-Path $synth "mpl"
New-Item -ItemType Directory -Force -Path $env:GREENEARTHNET_DATA_DIR, $env:MPLCONFIGDIR | Out-Null
$env:A51_TEST_DEVICE = "cpu"
$env:PYTORCH_ENABLE_MPS_FALLBACK = "0"
$env:MPLBACKEND = "Agg"
python -m pytest -q
python -m src.scripts.campaign plan
python -m src.scripts.pipeline --mode pipeline --device cpu --run-dir (Join-Path $synth "dry-run-only") --dry-run
```

**Linux e macOS · Bash**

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

Nella pipeline, l'opzione `all` seleziona CNN-GRU-D e TFT.

## Dati e training

Estrarre il dataset in `DATA/` oppure impostare `GREENEARTHNET_DATA_DIR` sul percorso della directory dei dati. La [guida al dataset](docs/data.md) descrive partizioni, maschere e tensori. Il [protocollo sperimentale](docs/experiments.md#5-esecuzione-e-artefatti) riporta i comandi di addestramento, selezione e calibrazione.

## Evaluation del modello finale

[`run_evaluation.py`](run_evaluation.py) usa i due checkpoint di `ensemble/`. Il file `ensemble_calibration.json` contiene i pesi, i fattori di calibrazione e le impronte SHA-256 dei modelli. La cartella `ensemblefull/` raccoglie i checkpoint dell'esperimento separato con cinque reti.

```text
checkpoints_finali/
  ensemble/        cnn_grud.pt, gru_compact.pt, ensemble_calibration.json        # modello finale
  ensemblefull/    cnn_grud.pt, gru_compact.pt, tcn_delay.pt, tft.pt, tsmixer.pt,
                   ensemble_calibration.json                                      # analisi aggiuntiva
```

Per scegliere il test dal menu, eseguire il comando seguente dalla radice del repository.

```bash
python run_evaluation.py
```

Il menu propone `[1] Hidden test` per indicare una cartella esterna e `[2] Test ufficiali` per valutare `val_id`, `ood_s` e `ood_t` in `DATA/`. Per evitare richieste interattive, specificare il percorso con `--test` oppure usare `--test ufficiale`. Con `--test hidden` lo script cerca una directory tramite la costante `HIDDEN_TEST_DIR`, la variabile d'ambiente `GREENEARTHNET_HIDDEN_TEST_DIR` e le cartelle `hidden*`. Se la ricerca fallisce, chiede il percorso.

- `--model ensemble_calibrated` seleziona il modello finale. Omettendo `--model`, lo script salva anche le previsioni prima della calibrazione (`ensemble`).
- `--device auto` seleziona in ordine CUDA, MPS o CPU. Per scegliere esplicitamente il dispositivo usare `--device cpu`, `--device cuda` o `--device mps`.
- `--out` imposta la directory in cui salvare i risultati.

### Formato degli output

Ogni split deve contenere file omogenei. Per la sola inferenza si usano coppie NPZ/JSON senza etichette. Per la valutazione quantitativa ogni NPZ deve contenere sia `target` sia `target_mask`.

| File | Contenuto |
|---|---|
| `<modello>_<split>_predictions.npz` | Identificativi (`sample_ids`), previsioni (`y_pred`), persistenza (`naive`) e, per i test etichettati, osservazioni (`y_true`). |
| `run_info.json` | Percorsi dei dati e dei checkpoint, modelli, pesi, fattori di calibrazione e quantili. |
| `metrics.csv` | Metriche per modello, split e indice sui test etichettati. |

L'array `y_pred` ha forma `(N, 3, 3, 3)`. Gli assi corrispondono alla finestra, all'acquisizione futura, all'indice (NDVI, GNDVI, EVI) e al quantile (0,1, 0,5, 0,9). Ad esempio, `y_pred[:, 0, 0, 1]` restituisce la mediana dell'NDVI per la prima acquisizione futura di ogni finestra.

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
checkpoints_finali/ # modelli addestrati e parametri di calibrazione
run_evaluation.py
```

Le metriche sono implementate in [`src/evaluation/metrics.py`](src/evaluation/metrics.py).

## Documentazione

- [Architettura software ed evaluation](docs/architecture.md)
- [Dataset, preprocessing e partizioni](docs/data.md)
- [Modelli e baseline](docs/models.md)
- [Protocollo, risultati e riproducibilità](docs/experiments.md)
- [EDA storica, precedente a crop60](docs/eda.md)
- [Decision Log e cronologia](decision_log.md)

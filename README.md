# Forecasting Vegetation Health from Satellite Time Series

**Deep Learning Project · Gruppo 4**

Gianluca Addorisio · Gabriele Di Marzio · Andrea Nocera

## Obiettivo

Prevedere NDVI, GNDVI ed EVI alle prossime tre acquisizioni satellitari clear-sky, a partire dalle tre acquisizioni storiche, dal meteo osservato e dalle covariate future perturbate fornite dal benchmark derivato da GreenEarthNet. Le acquisizioni sono irregolari: i tre orizzonti non rappresentano tre giorni consecutivi. Ogni rete produce quantili 0.1, 0.5 e 0.9 per ciascun indice e step; l'intervallo q10-q90 ha copertura nominale dell'80%, non garantita a priori.

## Modelli e protocollo

| Famiglia | Rappresentazione | Ruolo nel piano corrente |
|---|---|---|
| CNN-GRU-D (`cnn_grud`) | Giornaliera | C |
| TFT (`tft`) | Giornaliera | T |
| GRU Compact (`gru_compact`) | Compatta, per acquisizione | G |
| TSMixer (`tsmixer`) | Compatta, mixing causale | M |
| TCN-Delay (`tcn_delay`) | Giornaliera, ritardi apprendibili | Disponibile, fuori da M0-M4 |

Le baseline sono Persistence puntuale e probabilistica, Ridge History puntuale e OOF probabilistica, e Ridge Weather Future puntuale (diagnostica). L'eventuale Ridge calibrata appartiene al Final Protocol. Nessun modello vincitore è stato ancora determinato.

Il train ufficiale contiene 104.699 finestre: 55.298 appartengono alle 31 aree crop60. Il protocollo usa 40.408 finestre fit, 5.491 selection e 5.520 calibration; 3.879 sono escluse dal taglio temporale e 49.401 sono fuori crop60. Scaler e pesi sono stimati solo sul fit. Gli split ID/OOD-S/OOD-T sono riservati alla valutazione dopo il doppio freeze. Il piano corrente prevede quattro pilot M0, 18 training M1-M4 (al massimo 264 epoche) e M5 opzionale. Le famiglie ammesse definitivamente, il supporto WIS e M5 richiedono decisione collegiale.

## Installazione e quick start senza dati reali

Dalla root del repository, con Python 3.13 (3.13.7 nell'ambiente R.4 su macOS arm64):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
```

Su Windows, usare `py -3.13 -m venv .venv` e `.\.venv\Scripts\Activate.ps1` in PowerShell. `requirements-dev.txt` include i requisiti runtime e pytest; per il solo runtime usare `python -m pip install -r requirements.txt`.

Controllo sintetico isolato (shell POSIX/macOS/Linux):

```bash
SYNTH=$(mktemp -d)
mkdir -p "$SYNTH/data" "$SYNTH/mpl"
export GREENEARTHNET_DATA_DIR="$SYNTH/data"
export A51_TEST_DEVICE=cpu PYTORCH_ENABLE_MPS_FALLBACK=0
export MPLBACKEND=Agg MPLCONFIGDIR="$SYNTH/mpl"
python -m pytest -q
python -m src.cli.campaign plan
python -m src.cli.pipeline --mode pipeline --device cpu \
    --run-dir "$SYNTH/dry-run-only" --dry-run
```

La suite usa fixture sintetiche; il dry-run stampa comandi senza avviare training o creare il run. `all` nella CLI pipeline conserva il significato storico CNN-GRU-D + TFT, non l'intera campagna. L'oracolo originale è [src/evaluation/metrics.py](src/evaluation/metrics.py); i test E.3 accettano `TEACHER_METRICS_PATH` solo per una copia conforme alla sua impronta. Non impostare quella variabile per sostituire arbitrariamente l'oracolo.

### Dati reali e campagne (solo dopo autorizzazione)

Il dataset non è incluso. Estrarlo nella directory `DATA/` o impostare `GREENEARTHNET_DATA_DIR` sulla root autorizzata (dopo il quick start, sostituire il percorso sintetico). In PowerShell: `$env:GREENEARTHNET_DATA_DIR = "C:\percorso\DATA"`.

Le istruzioni per verificare lo snapshot, preparare lo scaler, eseguire il pilot, la campagna M0-M5 e il Final Protocol sono nella [guida agli esperimenti](docs/experiments.md). Anche lo smoke su subset reali richiede autorizzazione: non è la suite sintetica. La campagna non-debug e il freeze richiedono un worktree committato e pulito. Il candidato R.4/R.5 non autorizza queste operazioni.

## Struttura software

```text
src/
  core/          # identita, runtime, artifact I/O, percorsi
  preprocessing/ # split, dataset, scaler, Data Contract
  modeling/      # registry, reti, loss, training, checkpoint
  evaluation/    # baseline, Ridge, metriche, report, grafici
  protocol/      # manifest, campagna, gate, freeze, recovery
  cli/           # parser e dispatch
  evaluation/metrics.py  # script originale dei docenti (non modificare)
Modelli/, scripts/  # compatibilita storica e diagnostiche
configs/         # piano, manifest e lista crop60
scripts/eda/     # analisi storiche
tests/          # suite sintetica
docs/           # documentazione
```

Gli ingressi storici `run_campaign.py`, `main_interattivo.py`, `Modelli.main`, `Modelli.pipeline` e `scripts.final_protocol` sono compatibili con le implementazioni canoniche. Dettagli: [architettura software](docs/architecture.md).

## Stato delle evidenze

R.4 ratificata il 7 dicembre 2026: **222 test e 65 sottotest** sintetici CPU, 52/52 ingressi migrati verificati per import, rendering e artefatti sintetici verificati. Le cinque reti hanno superato forward, backward, aggiornamento AdamW e ripetizione a seed fissato su CPU e Apple MPS (fallback disabilitato). Determinismo globale non garantito; CUDA, training full-scale, attestazione numerica dello snapshot reale e valutazione ufficiale non ancora certificati.

La [EDA storica](docs/eda.md) conserva 44 evidenze raccolte sul precedente split; non rappresenta una valutazione sul protocollo crop60 attuale. Le sue popolazioni, metriche e risultati non vanno trasferiti direttamente alla nuova campagna. Le convenzioni E.3 sono conservate nel [protocollo](docs/experiments.md) e nel [Decision Log](decision_log.md). Restano aperte la dipendenza selection/calibration, le coincidenze TRAIN/ID e le altre decisioni scientifiche elencate nella guida.

## Documentazione

- [Architettura software e ingressi](docs/architecture.md)
- [Dataset, preprocessing e partizioni correnti](docs/data.md)
- [Modelli e baseline](docs/models.md)
- [Campagna, metriche, validazione e Final Protocol](docs/experiments.md)
- [Analisi esplorativa storica (EDA)](docs/eda.md)
- [Decision Log e registro cumulativo dei rilievi](decision_log.md)

Dati grezzi, checkpoint, ambienti virtuali e risultati rimangono locali. Il Decision Log conserva la cronologia: i passaggi storici non sono istruzioni operative correnti.

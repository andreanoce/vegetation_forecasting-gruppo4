# Forecasting Vegetation Health from Satellite Time Series

**Deep Learning Project · Gruppo 4**

Gianluca Addorisio · Gabriele Di Marzio · Andrea Nocera

## Il progetto

L'obiettivo è prevedere l'evoluzione della vegetazione a partire da osservazioni satellitari e informazioni meteorologiche. Il progetto utilizza un dataset derivato da GreenEarthNet e confronta modelli statistici e reti neurali per serie temporali.

La sfida è prevedere tre indici vegetativi (NDVI, GNDVI ed EVI) alle prossime tre acquisizioni satellitari senza nubi, utilizzando le tre acquisizioni precedenti, il meteo storico e le informazioni meteorologiche future fornite dal benchmark (già perturbate). Le acquisizioni non sono necessariamente equidistanti nel tempo.

Per ogni indice e orizzonte il modello restituisce tre quantili: il 10°, il 50° e il 90° percentile. Oltre alla previsione centrale, otteniamo così un intervallo predittivo nominale dell'80%, con cui valutare l'incertezza della previsione.

## Metodologia

Il progetto si articola in quattro componenti:

1. **Preprocessing:** gestione delle osservazioni mancanti, normalizzazione e costruzione delle sequenze temporali a partire dai dati satellitari e meteorologici.
2. **Analisi esplorativa:** studio delle dinamiche vegetative, della stagionalità, delle informazioni meteorologiche, delle differenze geografiche e della prevedibilità degli indici.
3. **Modeling:** confronto tra architetture neurali e baseline statistiche, con esperimenti controllati sul contributo delle singole componenti.
4. **Evaluation:** valutazione dell'accuratezza, della qualità degli intervalli predittivi e della capacità di generalizzare a nuove aree geografiche e periodi temporali.

## Modelli

| Modello | Descrizione |
| --- | --- |
| Persistence | Utilizza l'ultima osservazione vegetativa come riferimento, anche in versione probabilistica. |
| Ridge Regression | Baseline statistica basata sulla storia degli indici; include una variante probabilistica e un confronto con il meteo futuro. |
| CNN-GRU-D | Combina convoluzioni temporali e unità ricorrenti con decadimento per gestire sequenze irregolari. |
| TFT | Temporal Fusion Transformer semplificato, con selezione delle variabili, LSTM e attention. |
| GRU Compact | Architettura ricorrente più leggera, basata sulle acquisizioni satellitari e su feature meteorologiche aggregate. |

Il confronto mira a capire se la maggiore complessità delle reti neurali produca un vantaggio effettivo rispetto a modelli più semplici. Gli esperimenti di ablation, ossia confronti in cui si rimuove una componente alla volta, studiano il contributo del decadimento temporale, dell'attention, delle informazioni stagionali e del meteo futuro.

## Dataset e valutazione

Il training set distribuito contiene 104.699 finestre temporali. Come indicato dai docenti, si usano solo le finestre delle 31 aree con terreno coltivabile pari o superiore al 60% ([`configs/train_tiles_crop60.txt`](configs/train_tiles_crop60.txt)) e circa il 20% di queste finestre è la validation interna. La validation è temporale: le finestre più recenti (dal 13 maggio 2019), separate dal fit (finestre concluse prima del 6 maggio 2019); è divisa a metà fra selezione e calibrazione.

| Partizione interna | Finestre |
| --- | ---: |
| Addestramento (fit) | 40.408 |
| Selezione (early stopping e iperparametri) | 5.491 |
| Calibrazione | 5.520 |
| Escluse (aree fuori elenco o finestre a cavallo del taglio) | 53.280 |

Gli split ufficiali ID, OOD-S e OOD-T sono riservati alla valutazione finale. La normalizzazione è stimata soltanto sul fit; la calibrazione degli intervalli avviene dopo il congelamento dei modelli selezionati.

La valutazione misura sia l'errore delle previsioni centrali (ad esempio MAE e RMSE), sia la qualità degli intervalli predittivi (ad esempio WIS, copertura e ampiezza). I risultati sono analizzati per indice, orizzonte in giorni, area geografica e classe climatica. L'elenco completo delle metriche è nel [protocollo sperimentale](docs/experiments.md).

## Analisi esplorativa

L'analisi esplorativa dei dati (EDA) comprende 44 evidenze documentate. Tra i principali risultati preliminari, la persistenza costituisce un riferimento competitivo, la storia degli indici è informativa e il contributo del meteo futuro e della stagionalità varia tra contesti spaziali e temporali.

Queste osservazioni motivano le baseline, la GRU Compact e gli esperimenti di ablation. Non costituiscono una graduatoria finale dei modelli.

[Consulta l'analisi esplorativa completa](docs/eda.md).

## Installazione e utilizzo

### Ambiente e dati

Dalla root del repository, con Python 3.13 (versione verificata: 3.13.7):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Su Windows, creare l'ambiente con `py -3.13 -m venv .venv` e attivarlo con `.\.venv\Scripts\Activate.ps1` in PowerShell.

Il dataset ufficiale, non incluso nel repository, deve essere estratto nella directory `DATA/` oppure indicato mediante la variabile d'ambiente:

```bash
export GREENEARTHNET_DATA_DIR="/percorso/locale/DATA"
```

In PowerShell: `$env:GREENEARTHNET_DATA_DIR = "C:\percorso\DATA"`.

### Verifica della pipeline

I test automatici si possono eseguire anche senza il dataset ufficiale:

```bash
python -m unittest discover -s tests -v
```

Con i dati disponibili, stimare e salvare lo scaler sulle finestre di addestramento e verificare il preprocessing:

```bash
python -m scripts.orchestrator --mode check --save-scaler runs/scaler_fit_only.json --batch-size 8
```

Se lo scaler esiste già, utilizzare `--scaler-path` al posto di `--save-scaler`.

### Esperimento diagnostico

Per verificare il flusso completo su un piccolo sottoinsieme, senza avviare gli esperimenti scientifici:

```bash
python run_campaign.py init --run-dir runs/smoke \
    --scaler-path runs/scaler_fit_only.json --device mps --batch 8 --smoke
python run_campaign.py run --run-dir runs/smoke --stage M0
python run_campaign.py verify --run-dir runs/smoke
```

L'esempio usa Apple Silicon; su altri dispositivi scegliere un backend supportato (CPU o CUDA). Utilizzare una nuova directory per ogni sessione. Il test esegue le tre architetture neurali e Ridge e salva predizioni, checkpoint e report in `runs/`.

Per gli esperimenti completi, la calibrazione e la valutazione finale consultare la [guida agli esperimenti](docs/experiments.md).

## Struttura del repository

```text
.
├── Modelli/         # Architetture, training e calibrazione
├── src/
│   ├── Prep/       # Preprocessing e DataLoader
│   └── Eval/       # Baseline, loss e metriche
├── configs/         # Partizioni e piano sperimentale
├── scripts/         # Orchestrator, runner, diagnostiche e analisi esplorative
├── tests/           # Test automatici
├── docs/            # Documentazione tecnica e scientifica
├── run_campaign.py  # Punto di ingresso unico della pipeline
└── requirements.txt
```

Dati grezzi, ambienti virtuali, checkpoint e risultati delle esecuzioni restano locali.

## Stato del progetto

La pipeline integrata, i modelli, le baseline e il runner sperimentale sono implementati. La verifica da ambiente pulito su macOS con Python 3.13.7 e PyTorch 2.15.0 ha superato **123 test automatici**; gli esperimenti diagnostici su Apple Silicon hanno verificato il funzionamento end-to-end delle tre architetture.

La campagna scientifica completa, la calibrazione definitiva e la valutazione ufficiale sono ancora da eseguire. Non sono pertanto disponibili risultati previsionali conclusivi.

## Documentazione

- [Dataset e preprocessing](docs/data.md)
- [Analisi esplorativa del dataset](docs/eda.md)
- [Modelli e architetture](docs/models.md)
- [Esperimenti e valutazione](docs/experiments.md)
- [Decisioni progettuali](decision_log.md) · cronologia dello sviluppo

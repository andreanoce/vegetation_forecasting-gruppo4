# Forecasting Vegetation Health from Satellite Time Series

## Integrazione comune P.5.2 (candidata, revisione del gruppo richiesta)

La Foundation, CNN-GRU-D e TFT (Gabriele), e l'Evaluation comune (Andrea) sono collegati nel branch locale di integrazione. A.5.1 e P.5.1 hanno superato le verifiche tecniche sul Mac; il nuovo entry point P.5.2 deve ancora essere verificato end-to-end. Nessuna prestazione scientifica e nessun merge sono dichiarati. Le sezioni successive relative a v0.1.0, A.5.1 e P.5.1 conservano il contesto storico.

Dalla root, con l'ambiente e `GREENEARTHNET_DATA_DIR` configurati come indicato sotto:

```bash
python -m unittest discover -s tests -v
python orchestrator.py --mode check --save-scaler runs/scaler_fit_only.json --batch-size 8
python orchestrator.py --mode pipeline --model all --device auto --limit 128 --epochs 1 --batch 8 --val-batch 8 --scaler-path runs/scaler_fit_only.json --run-dir runs/integrazione
```

Se lo scaler fit-only e' gia' disponibile, usare il suo percorso in `--scaler-path` anche per `check` invece di `--save-scaler`. Omettendo `--scaler-path` in `pipeline`, lo scaler viene stimato una sola volta sul fit e salvato nel nuovo run. Il limite di 128 finestre e l'epoca singola costituiscono un test tecnico, non una comparazione scientifica. `--dry-run` mostra i comandi senza leggere DATA o scrivere output. L'output deve essere una directory nuova, esterna ai dati. `--mode train` e' un alias di `pipeline`. Per eval interna: `python orchestrator.py --mode eval --split train_val_s --ckpt runs/integrazione/tft/best.pt --device auto --val-batch 8 --run-dir runs/reload_tft`. Usare lo stesso backend/batch del training per la verifica numerica di reload.

Entrambi i modelli usano lo stesso scaler, fit e selection, con baseline di persistenza stimate solo sul fit. `session.json` registra comando, stato, tempo, codice, checkpoint e manifest. Si producono tabelle aggregate solo se i run risultano appaiati. I checkpoint precedenti a P.5.2 hanno un hash del codice diverso: rigenerare gli smoke test. La calibrazione definitiva e ID/OOD rimangono bloccati fino al freeze. Gli esperimenti M0-M5, Ridge, GRU Compact e ablation non sono ancora automatizzati.

Vedere [P.5.2](docs/p52_pipeline.md) per i dettagli e le limitazioni.

---

**Deep Learning Project · Gruppo 4**

Addorisio Gianluca · Di Marzio Gabriele · Nocera Andrea

**Milestone:** `v0.1.0` · Preprocessing Foundation

## Obiettivo

Prevedere probabilisticamente tre indici di salute della vegetazione (NDVI, GNDVI ed EVI) alle prossime tre acquisizioni satellitari clear-sky, a partire da tre acquisizioni storiche, dalla sequenza giornaliera di osservazioni e dalle covariate meteorologiche future già perturbate del dataset distribuito, derivato da GreenEarthNet. Le sequenze hanno lunghezza variabile; il forecast contiene i quantili 0.1, 0.5 e 0.9 per ciascun indice e ciascuno step futuro.

La Preprocessing Foundation (`v0.1.0`) consolida esclusivamente il preprocessing. I modelli CNN-GRU-D e TFT e i moduli di evaluation già sviluppati nei branch dedicati non sono ancora integrati in questa versione. Non vengono riportate prestazioni previsionali non verificate.

## Stato del progetto

| Verifica | Risultato |
|---|---:|
| Test automatici (Linux e Mac) | **22/22** |
| Finestre trasformate e controllate | **133.612** |
| Batch verificati | **1.046** |
| Split controllati | **6/6** |
| Errore massimo dell'inversa dei target | **2,384 × 10⁻⁷** |
| Round-trip dello scaler su Apple Silicon | **MPS verificato** |

Tutte le finestre assegnate al protocollo sperimentale sono state trasformate e controllate. Il rilascio nel branch `main` richiede la revisione del gruppo e l'integrazione autorizzata; lo stato della pubblicazione è consultabile nelle [pull request](https://github.com/andreanoce/vegetation_forecasting-gruppo4/pulls) e nei [tag](https://github.com/andreanoce/vegetation_forecasting-gruppo4/tags).

**Navigazione:** [Contributi](#contributi-e-collaborazione) · [Protocollo](#protocollo-sperimentale) · [Setup](#setup-locale) · [Verifiche](#verifica-e-utilizzo) · [Roadmap](#roadmap-fino-alla-consegna)

## Contributi e collaborazione

### Responsabilità iniziali e contributi effettivi

| Membro | Assegnazione iniziale | Contributi realizzati |
|---|---|---|
| **Andrea Nocera** | Preprocessing | Pipeline modulare originale, split spazio-temporale, imputazione differenziata, rappresentazioni daily/compact; sviluppo di baseline, loss, metriche ed evaluation nei branch dedicati. |
| **Gabriele Di Marzio** | Modeling | CNN-GRU-D e TFT, training, fine-tuning e calibrazione; preprocessing alternativo con maschere individuali, metadati JSON e stima dello scaler sul fit. |
| **Gianluca Addorisio** | Modeling con Gabriele | Audit comparativo e revisione metodologica; consolidamento delle due pipeline, protocollo sperimentale, controlli anti-leakage, scaler fit-only incrementale, validazione dei dati, test, Data Contract e documentazione. |

Il consolidamento conserva la struttura di Andrea e incorpora soluzioni sviluppate da Gabriele. Il contributo originale dei colleghi rimane nella storia Git. Le componenti di modeling ed evaluation non vengono sostituite da questo rilascio.

### Organizzazione proposta per le prossime fasi

La seguente distribuzione è una proposta operativa da concordare nel gruppo, non un'assegnazione definitiva.

| Area di lavoro | Referente proposto | Collaborazione |
|---|---|---|
| Modeling, architetture e training | Gabriele | Gianluca |
| Preprocessing, baseline e evaluation | Andrea | Gabriele e Gianluca |
| Audit metodologico, integrazione e riproducibilità | Gianluca | Andrea e Gabriele |
| EDA avanzata e progettazione degli esperimenti | Gianluca | Tutto il gruppo |
| Analisi conclusiva, slide ed eventuale report | Tutto il gruppo | Responsabilità da concordare |

La partecipazione di Gianluca allo sviluppo dei modelli resta aperta, da definire dopo audit ed EDA. Le scelte sperimentali e l'interpretazione dei risultati sono condivise.

**Convenzioni:** mantenere una sola pipeline di dati e un'unica implementazione condivisa di loss e metriche. Registrare nel [Decision Log](decision_log.md) ogni decisione metodologica rilevante e la relativa evidenza, nello stesso commit del codice. Conservare la storia Git; evitare merge indiscriminati, force push, dati grezzi, checkpoint e ambienti virtuali nel repository.

## Protocollo sperimentale

Il dataset originale rimane immutato. Solo lo split ufficiale di training può essere usato per fit, selezione di modelli, iperparametri e calibrazione. Gli split ID, OOD-S e OOD-T sono riservati alla valutazione; l'Hidden Test è riservato alla valutazione finale secondo le modalità stabilite dai docenti.

| Partizione | Finestre | Utilizzo |
|---|---:|---|
| Train ufficiale | 104.699 | Insieme di partenza |
| `train` | 81.476 | Fit di scaler e modelli |
| `train_val_s` | 4.209 | Generalizzazione spaziale interna |
| `train_val_t` | 12.504 | Generalizzazione temporale interna |
| `train_val` | 16.713 | Unione delle due validazioni, non partizione aggiuntiva |
| Escluse | 6.510 | Finestre a cavallo dei limiti temporali |
| `val_id` | 3.336 | Evaluation ID |
| `ood_s` | 25.576 | Evaluation OOD spaziale |
| `ood_t` | 6.511 | Evaluation OOD temporale |

Le otto aree riservate sono `29TPH`, `30TYR`, `31TDH`, `32TNR`, `32VMM`, `32VPP`, `34TDQ`, `34TEL`. Nelle restanti aree, l'ultimo giorno futuro e l'ultimo target del fit precedono il 1° luglio 2019; la history della validation temporale inizia dall'8 luglio 2019. Le finestre intermedie sono escluse. Il gap effettivo osservato è di otto giorni. La configurazione è in `src/config.py`; la logica condivisa è in `src/Prep/splitting.py`.

Scaler di riferimento per gli esperimenti: **fit-only**, stimato sulle sole 81.476 finestre di fit. Lo scaler ufficiale resta disponibile per confronti. In entrambi i casi si applica la trasformazione arcsinh con statistiche distinte per feature e target. Lo stesso scaler va riutilizzato per training, validation e inferenza; i checkpoint dovranno conservarne statistiche e provenienza.

## Struttura del repository

Struttura della Preprocessing Foundation, senza i moduli dei branch ancora da integrare:

```text
.
├── README.md
├── decision_log.md
├── requirements.txt
├── orchestrator.py
├── src/
│   ├── config.py
│   └── Prep/
│       ├── raw_data.py
│       ├── splitting.py
│       ├── scaler.py
│       ├── preprocessing.py
│       └── dataset.py
├── scripts/
│   ├── split_diagnostico.py
│   ├── scaler_diagnostico.py
│   ├── dataset_diagnostico.py
│   └── verifica_integrazione.py
├── tests/
│   ├── test_preprocessing_foundation.py
│   └── test_preprocessing_regressions.py
└── docs/
    ├── data_contract.md
    └── validation.md
```

Il codice `src/Prep` costituisce l'unica implementazione di riferimento per i futuri adattamenti di modeling ed evaluation. `scripts` contiene diagnostiche riproducibili, non componenti necessari alla rete neurale. Il [Data Contract](docs/data_contract.md) definisce shape, dtype, maschere, padding, scala e semantica delle chiavi; il [Decision Log](decision_log.md) conserva le motivazioni delle scelte. Le verifiche e le limitazioni sono raccolte in [Validation](docs/validation.md).

## Setup locale

Dalla root del repository, con Python 3.13 (ambiente verificato in sviluppo):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Su Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Le versioni delle dipendenze condivise rimangono in `requirements.txt`.

Il dataset non è versionato. Posizionare la directory dei dati ufficiali sotto `DATA/` oppure impostare la variabile d'ambiente `GREENEARTHNET_DATA_DIR` sulla sua root, contenente le quattro directory ufficiali. Su Mac/Linux, è possibile usare un collegamento simbolico locale `DATA` (da escludere in `.git/info/exclude` con `/DATA` prima di crearlo). Non copiare file di dati o percorsi personali nel codice.

```bash
export GREENEARTHNET_DATA_DIR="/percorso/locale/DATA"
```

Su Windows (PowerShell): `$env:GREENEARTHNET_DATA_DIR = "C:\percorso\DATA"`.

## Verifica e utilizzo

Eseguire i test sintetici anche senza i dati ufficiali:

```bash
python -m unittest discover -s tests -v
```

Con i dati disponibili, eseguire la diagnostica dello split e stimare lo scaler in una directory temporanea esterna al dataset:

```bash
python -m scripts.split_diagnostico
SCALER_PATH="$(mktemp -d)/scaler_fit_only.json"
python -m scripts.scaler_diagnostico --save "$SCALER_PATH"
python orchestrator.py --mode check --scaler-path "$SCALER_PATH" --batch-size 32
```

Su PowerShell, sostituire l'assegnazione di `SCALER_PATH` con `$SCALER_PATH = Join-Path ([System.IO.Path]::GetTempPath()) ("scaler_fit_only_" + [guid]::NewGuid().ToString() + ".json")` e usare gli stessi comandi Python.

La verifica esaustiva delle 133.612 finestre assegnate (senza doppio conteggio della validation combinata) si esegue con:

```bash
python -m scripts.verifica_integrazione --scaler-path "$SCALER_PATH"
```

La diagnostica strutturale di tutti i file, comprese le finestre escluse dallo split, è disponibile con `python -m scripts.dataset_diagnostico`. Usare `--transform --scaler-path "$SCALER_PATH"` per trasformare anche ogni finestra originale, incluse le escluse. Non è necessario ripetere entrambe le verifiche di trasformazione per ogni modifica minore. L'orchestratore in modalità `check` verifica manifest e primo batch per fit e selection interne; non effettua forward sulla calibration o evaluation ufficiale. Il round-trip dello scaler su MPS non certifica la compatibilità delle architetture neurali.

Esempio di API comune:

```python
from src.Prep.scaler import ArcsinhScaler
from src.Prep.dataset import create_dataloader

scaler = ArcsinhScaler.fit_on_train()
train_loader = create_dataloader("train", scaler=scaler, batch_size=128)
val_t_loader = create_dataloader("train_val_t", scaler=scaler, batch_size=128)
val_s_loader = create_dataloader("train_val_s", scaler=scaler, batch_size=128)
```

Per verificare un percorso di inferenza esterno, riusare lo scaler effettivo del training:

```bash
python orchestrator.py --mode predict --split custom --data-dir "/percorso/hidden_test" --ckpt runs/integrazione/cnn_grud/best.pt --run-dir runs/predict_debug
```

Le modalità `train` ed `eval` dell'orchestratore preparano i dati; non addestrano ancora un modello e non calcolano metriche. Per l'Hidden Test senza etichette, il dataset produce `has_target=False` e `target_valid=0`: i placeholder non devono essere valutati come osservazioni reali.

## Roadmap fino alla consegna

### Fase P · Preprocessing Foundation (`v0.1.0`)

- [x] P.0: setup locale, branch personale, ambiente e dataset.
- [x] P.1: configurazione sperimentale e Decision Log.
- [x] A.2-bis: audit comparativo delle due pipeline e verifica della consegna.
- [x] P.2: splitting, protezione dei percorsi, identificativi, scaler ufficiale/fit-only.
- [x] P.3: validazione NPZ/JSON, imputazione, maschere, daily/compact, DataLoader.
- [x] P.4: test di regressione, verifica esaustiva su Linux e Mac, round-trip MPS, documentazione e revisione del diff.
- [x] P.5a: pubblicazione del branch di consolidamento e verifica degli aggiornamenti concorrenti (1 dicembre 2026).
- P.5b: verifica finale da worktree pulito, revisione del gruppo, merge autorizzato in `main` e tag `v0.1.0`. Lo stato del rilascio è documentato nelle pull request e nei tag del repository.

### Fase A · Audit e integrazione delle componenti successive

- [ ] A.3: revisionare in dettaglio CNN-GRU-D, TFT, training, fine-tuning, shape e scaling delle uscite.
- [ ] A.4: verificare baseline, loss, metriche, calibrazione, gestione di target mancanti e inferenza senza etichette.
- [ ] A.5: unificare le interfacce di dati e metrica, risolvere import e conflitti, aggiungere test end-to-end con modelli reali e checkpoint.

### Fase EDA · Analisi esplorativa avanzata

- [ ] E.1: popolazione, granularità, copertura temporale/geografica e dipendenze fra finestre; collisioni semantiche e squilibri climatici.
- [ ] E.2: distribuzioni di feature/target, missingness per sensore, clima, area e periodo, relazione tra missingness e copertura satellitare.
- [ ] E.3: dinamica NDVI/GNDVI/EVI, stagionalità, autocorrelazioni, cambiamenti e differenze fra orizzonti di previsione.
- [ ] E.4: associazioni contemporanee e ritardate fra meteo e vegetazione; stabilità per area/clima/stagione, senza inferire causalità da semplici correlazioni.
- [ ] E.5: predictability e benchmark di persistenza sul fit/validation interna; analisi per orizzonte e classe climatica.
- [ ] E.6: documentare lo shift degli split ufficiali a fini di valutazione, senza utilizzarli per scegliere feature, modelli, iperparametri o calibrazione.
- [ ] E.7: sintetizzare evidenze e ipotesi da testare prima di fissare definitivamente architetture e ablation study.

### Fase M · Modeling sperimentale

- [ ] M.1: definire baseline deterministica e probabilistica, protocollo di confronto e loss comune.
- [ ] M.2: selezionare le architetture candidate alla luce di audit ed EDA; uniformare l'interfaccia e il formato dei checkpoint.
- [ ] M.3: addestrare sul fit, monitorare validation temporale/spaziale, early stopping e seed.
- [ ] M.4: confrontare scaler, rappresentazioni daily/compact, imputazione e augmentation tramite ablation controllate; valutare fine-tuning per clima soltanto su fit e validation interna.
- [ ] M.5: selezionare modello, iperparametri e calibrazione usando soltanto le partizioni interne; congelare protocollo e checkpoint prima dell'evaluation ufficiale.

### Fase V · Evaluation e analisi dei risultati

- [ ] V.1: metriche nella scala originale, gestione delle maschere, confronto con baseline e verifica della monotonia dei quantili.
- [ ] V.2: valutazione finale ID, OOD-S, OOD-T con il protocollo congelato; metriche aggregate e disaggregate per indice, orizzonte e clima.
- [ ] V.3: diagnostica degli intervalli, calibrazione, errori, casi difficili e limiti di generalizzazione; non usare i risultati ufficiali per ritoccare il modello.
- [ ] V.4: preparare pipeline di inferenza e validarla sull'Hidden Test quando disponibile secondo le istruzioni dei docenti.

### Fase C · Consegna

- [ ] C.1: riproducibilità da clone pulito, README aggiornato, dipendenze, checkpoint e comandi di inferenza, secondo le regole della consegna.
- [ ] C.2: preparare figure e tabelle finali, motivare scelte sperimentali e limiti, verificare numeri e fonti.
- [ ] C.3: preparare la presentazione: problema, dataset, metodologia, architetture, esperimenti, risultati e conclusioni; concordare esposizione tra i membri del gruppo.
- [ ] C.4: eventuale report scritto, se utile o richiesto, e controllo incrociato delle evidenze.
- [ ] C.5: verifica finale di repository, slide, eventuale report e materiali richiesti; consegna nei formati e nei termini indicati dai docenti.

Lo stato della roadmap viene aggiornato soltanto quando le attività sono state effettivamente completate. Le prestazioni previsionali, il funzionamento dell'Hidden Test reale e l'integrazione end-to-end dei modelli non sono ancora risultati acquisiti.

---

## Integrazione A.5.1a validata (1 dicembre 2026)

Nel branch dedicato `gianluca/integration` il preprocessing rimane quello della Foundation. Sono importati e adattati i modelli dal commit `dbc403f6` e l'evaluation dal commit `d57f7f9a`. La nuova CLI provvisoria `python -m Modelli.main` usa esclusivamente `src/Prep` e `src/Eval`; `orchestrator.py` rimane il punto di ingresso dei controlli di preprocessing fino alla revisione P.5. Le precedenti indicazioni sullo stato della Foundation si riferiscono alla milestone v0.1.0, non a questa integrazione validata.

Vedere [Integration A.5.1a](docs/integration_a51.md) per i comandi di verifica e le limitazioni. Calibrazione e fine-tuning non sono ancora collegati: manca il modulo di collegamento originario `Modelli/evaluation.py`. Le architetture, il criterio di selezione e le convenzioni metriche sono provvisori; non sono dichiarati risultati predittivi verificati.

---

## Estensione A.5.1b (validata)

La pipeline A.5.1a rimane la base. Si aggiungono reservation delle aree interne, calibrazione empirica in scala originale e fine-tuning climatico CNN-GRU-D a budget fisso. Non si introduce il preprocessing alternativo. La CLI provvisoria accetta `--calibration-fraction` durante il training; `python -m Modelli.calibration` e `python -m Modelli.finetune` utilizzano il checkpoint generale. Vedere [Integration A.5.1b](docs/integration_a51b.md). L'estensione supera operativamente la precedente sospensione, ma il modulo originale `Modelli/evaluation.py` manca ancora nel branch modeling: il calibratore e' una nuova implementazione di riferimento, validata tecnicamente sul worktree, da confrontare con l'originale. Nessuna scelta sperimentale definitiva.

---

## Protocollo sperimentale P.5.1 (candidato)

Il manifest A.5.2.8 e' versionato in `configs/split_manifest.json`; `configs/experiment_plan.json` e' la specifica della campagna, non ancora un runner. Per i nuovi training usare `--fixed-manifest` (obbligatorio senza `--limit`) e `--val-reduction equal`, senza `--calibration-fraction`. Il seed 2026 dei subset pilot non dipende dal seed della rete. Prima del fit si verifica il metadata snapshot e si controllano gli ID del Dataset reale. Le partizioni riservate non sono usate per early stopping, baseline o ranking. La calibrazione del protocollo fisso, la valutazione ufficiale e la valutazione custom sono sospese fino al freeze P.5.6. I vecchi smoke test con reservation casuale restano supportati come debug, non come evidenza scientifica. Per verificare il Dataset: `python -m scripts.verify_experiment_manifest --scaler-path runs/a51_scaler/scaler.json`. Dettagli in `docs/p51_manifest.md`.

## P.5.3 - Baseline Ridge

Estensione scientifica validata sul Mac. Vedi [protocollo Ridge](docs/p53_ridge.md). Smoke interno:

```bash
python -m scripts.run_ridge --scaler-path runs/a51_scaler/scaler.json --limit 128 --run-dir runs/ridge_debug
python -m scripts.verify_ridge --run-dir runs/ridge_debug
```

Il fit completo e' riservato alla campagna scientifica approvata. Nessun accesso agli split ufficiali o fit sulla calibration.

## P.5.4 - Evaluation avanzata

Postprocessing su sessioni interne P.5.2/P.5.3 gia' completate e appaiate. Vedi [Evaluation avanzata](docs/p54_evaluation.md). Non riaddestra i modelli, non accede agli split ufficiali e non ricalibra.

```bash
python -m scripts.run_advanced_evaluation --neural-run runs/pipeline_debug --ridge-run runs/ridge_debug --run-dir runs/advanced_eval_debug
python -m scripts.verify_advanced_evaluation --run-dir runs/advanced_eval_debug
```

Output: metriche per step/indice/area/clima/lead, pooled e macro, code, bootstrap appaiato, confronto equal-split e provenienza. Le metriche probabilistiche delle baseline point-only sono N/A. I risultati debug non sono risultati scientifici definitivi.

## P.5.5 - GRU Compact e ablation

Terza famiglia `gru_compact` e quattro interventi controllati. Vedi [Modelli e ablation](docs/p55_variants.md). `Modelli.main` accetta `--ablation none|no_decay|no_attention|no_calendar|no_future_weather` e `--fixed-budget` (solo training). La modalita' `--model all` dell'orchestrator mantiene il formato storico P.5.2; per il nuovo modello singolo usare `--model gru_compact`.

Smoke test appaiato delle sette ricette (non campagna scientifica):

```bash
python -m scripts.run_p55_smoke --scaler-path runs/a51_scaler/scaler.json --run-dir runs/p55_debug --device mps --limit 128 --batch 8 --val-batch 8
```

Il manifest, la loss, le partizioni e lo scaler rimangono comuni. Nessun accesso alla calibration per fit/metriche e nessuna evaluation ufficiale. Validazione reale sul Mac richiesta prima di committare.


### Freeze sperimentale (P.5.6)

Il workflow [freeze e valutazione ufficiale](docs/p56_freeze.md) separa il congelamento dei modelli, la calibrazione delle reservation e il congelamento degli endpoint finali. I vecchi ingressi restano bloccati sugli split ufficiali; non usare `--official-final` per aggirare il protocollo. Il nuovo ingresso `python -m scripts.final_protocol` richiede la campagna completa e verificata di P.5.7, l'approvazione del gruppo e gli hash espliciti. La campagna M non e' ancora stata eseguita. La calibrazione e la fase V reali restano future, non fanno parte degli smoke test. Consultare la documentazione per convenzioni metriche e formato hidden da confermare.

## P.5.7 — Campagna sperimentale ed EDA

Il piano `configs/experiment_plan.json` è implementato in `scripts/run_campaign.py` (M0–M4) e `scripts/run_m5.py` (opzionale). Consultare [procedura e controlli P.5.7](docs/p57_campaign.md) prima di eseguire qualsiasi stage. [Documento EDA](docs/eda.md): 44 evidenze, risultati numerici, motivazioni e script originali riproducibili in `scripts/eda/`.

La pipeline tecnica è candidata alla chiusura dopo suite cumulativa e smoke reale P.5.7. Per validarla usare **solo** `--smoke`; la campagna scientifica richiede worktree pulito, approvazione del gruppo, M0 e consenso esplicito per ciascuno stage M1–M4. Il doppio freeze P.5.6 richiede il summary completo non-debug verificato. Nessun test ufficiale durante consolidamento. Le precedenti sezioni del README documentano le milestone storiche; per la campagna utilizzare il runner P.5.7 e non i comandi diagnostici legacy.

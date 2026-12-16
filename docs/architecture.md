# Architettura software e ingressi

**GreenEarthNet · Gruppo 4 | Allineamento al 12 dicembre 2026**

Questa guida descrive l'organizzazione software del progetto,
i moduli principali e i rispettivi punti di ingresso.
Il [README](../README.md) contiene le istruzioni di installazione
ed esecuzione. La documentazione relativa al [dataset](data.md),
ai [modelli](models.md) e agli [esperimenti](experiments.md)
approfondisce gli aspetti metodologici e sperimentali.

## 1. Responsabilità e flusso

| Pacchetto | Responsabilità | File di riferimento |
|---|---|---|
| `src/core/` | Identità, hash, JSON, seed, device, percorsi, validazioni | [identity.py](../src/core/identity.py), [runtime.py](../src/core/runtime.py), [artifacts.py](../src/core/artifacts.py), [paths.py](../src/core/paths.py) |
| `src/preprocessing/` | Lettura NPZ/JSON, split, fit-only scaler, preprocessing e batch | [raw_data.py](../src/preprocessing/raw_data.py), [splitting.py](../src/preprocessing/splitting.py), [scaler.py](../src/preprocessing/scaler.py), [preprocessing.py](../src/preprocessing/preprocessing.py), [dataset.py](../src/preprocessing/dataset.py), [contracts.py](../src/preprocessing/contracts.py) |
| `src/modeling/` | Registry, cinque reti, ablation, teste quantiliche, loss, training, checkpoint, ensemble, calibratore | [registry.py](../src/modeling/registry.py), [models/](../src/modeling/models/), [quantiles.py](../src/modeling/quantiles.py), [training.py](../src/modeling/training.py), [integrated.py](../src/modeling/integrated.py), [ensemble.py](../src/modeling/ensemble.py), [calibration.py](../src/modeling/calibration.py) |
| `src/evaluation/` | Persistence e Ridge, evaluator, metriche, report, grafici, controllo artefatti | [evaluator.py](../src/evaluation/evaluator.py), [report_metrics.py](../src/evaluation/report_metrics.py), [service.py](../src/evaluation/service.py), [advanced_metrics.py](../src/evaluation/advanced_metrics.py), [ridge_runner.py](../src/evaluation/ridge_runner.py), [plots.py](../src/evaluation/plots.py) |
| `src/protocol/` | Identità e verifica delle popolazioni, ricette, campagna, gate, workflow e recovery | [experiment_manifest.py](../src/protocol/experiment_manifest.py), [campaign_design.py](../src/protocol/campaign_design.py), [campaign.py](../src/protocol/campaign.py), [final_protocol.py](../src/protocol/final_protocol.py), [final_workflow.py](../src/protocol/final_workflow.py), [session_recovery.py](../src/protocol/session_recovery.py) |
| `src/scripts/` | Punti di ingresso: parsing e dispatch verso i servizi | [scripts/](../src/scripts/) |

Il flusso della campagna è CLI → protocollo e servizi → Data Contract → modelli → evaluator → artefatti e verificatori. `src/core/` fornisce utility condivise. I servizi cooperano; non si tratta di una gerarchia di import strettamente lineare. Non occorre importare una CLI per riusare i servizi applicativi.

`src/config.py` centralizza le feature, i percorsi e i valori comuni. I tre file in [configs/](../configs/) fissano lista crop60, manifest e piano. Le label di supervisione e gli ID non entrano in `model_inputs`; le reti ricevono solo le feature ammesse. Il trainer usa una loss comune; l'evaluator produce metriche raw, applicando l'inversa quando necessario.

Per la consegna, `run_evaluation.py` carica i due checkpoint seed 42 e lo scaler, allinea le predizioni per identificativo, combina i quantili e applica la calibrazione richiesta. Quando sono disponibili le etichette, calcola anche le metriche dei docenti.

## 2. Ingressi pubblici

| Operazione | Comando |
|---|---|
| Piano, init, stage M0–M4, status, verify, template e ratifica WIS | `python -m src.scripts.campaign` oppure `python -m src.core.run_campaign` |
| Check del preprocessing, pipeline/train esplorativi, eval interna, predict custom debug | `python -m src.scripts.pipeline`, `python -m src.scripts.orchestrator` |
| Trainer/inferenza di una rete e parser specifici | `python -m src.scripts.train` |
| Launcher interattivo | `python -m src.scripts.interactive` oppure `python -m src.core.main_interattivo` |
| Baseline Ridge fit-only e report | `python -m src.scripts.run_ridge` |
| Evaluation avanzata interna | `python -m src.scripts.run_advanced_evaluation` |
| M5 opzionale (non eseguita) | `python -m src.scripts.run_m5` |
| Freeze, calibrazione, V ufficiale, predizione Hidden senza metriche | `python -m src.scripts.final_protocol` |
| Verifica offline V | `python -m src.scripts.verify_official_evaluation` |
| Recovery tecnico | `python -m src.scripts.recover_session` |
| Manifest da metadati | `python -m src.scripts.build_experiment_manifest` |
| Inferenza esterna con o senza etichette | `python run_evaluation.py` |

Tutto il codice dei servizi si importa da `src/`; i vecchi pacchetti ponte (`Modelli/`, `src/Prep/`, `src/Eval/`, wrapper in `scripts/`) sono stati rimossi. In radice è presente solo `run_evaluation.py`; i launcher `run_campaign.py`, `main_interattivo.py` ed `ensemblefull.py` sono in `src/core/`. `scripts/eda/` contiene le analisi esplorative storiche. Non si promette compatibilità con qualunque checkpoint precedente.

Tre insiemi del registry non vanno confusi:

- `AVAILABLE_MODELS`: CNN-GRU-D, TFT, GRU Compact, TSMixer, TCN-Delay.
- `HISTORICAL_MODELS`: CNN-GRU-D e TFT, espansione di `all` nella pipeline P.5.2.
- `CAMPAIGN_REFERENCES`: C/T/G/M/D, i cinque riferimenti della campagna eseguita.

Il launcher distingue esperimento libero e protocollo completo. Nel primo il riepilogo mantiene run e ricette distinti, inclusi ID di fit/selection, scaler e checkpoint; non media indiscriminatamente per nome di modello. Nel secondo coordina le CLI di campagna, il doppio freeze e la valutazione. Il launcher può copiare i due checkpoint finalisti non calibrati
(`cnn_grud.pt` e `gru_compact.pt`) e il file
`ensemble_calibration.json` nella directory
`checkpoints_finali/ensemble/`, quindi avviare `run_evaluation.py`.
La calibrazione viene applicata durante l'inferenza utilizzando
i fattori memorizzati nel file JSON. L'eventuale sostituzione di file preesistenti passa da una richiesta interattiva. Per questa consegna non occorre rilanciare il launcher di training; usare copie verificate degli artefatti già prodotti. Il gate WIS corrente può registrare la ratifica automaticamente; ciò non attesta un'approvazione umana.

## 3. Evaluation di consegna

### File richiesti e caricamento

[`run_evaluation.py`](../run_evaluation.py) cerca `ensemble_calibration.json` in `checkpoints_finali/` e nelle sue sottocartelle immediate. `--checkpoint-dir` permette di indicare una directory alternativa. La funzione `find_ensembles` seleziona soltanto il record con `name` uguale a `ensemble`, valore assunto anche quando il campo manca. Nel repository questo criterio seleziona `ensemble/`, con i due finalisti CNN-GRU-D e GRU Compact. Il programma ignora `ensemblefull/`, che contiene l'analisi aggiuntiva a cinque reti.

Il programma confronta i nomi dei file `.pt` con `members`, escludendo i file con suffisso `_calibrated.pt`. Se il JSON contiene `member_sha256`, confronta anche le impronte dei checkpoint con quelle registrate. Il JSON fornito include queste impronte. `load_checkpoint` ricostruisce architettura e scaler, verifica lo schema e l'ordine di feature, target e quantili, carica i pesi con `strict=True` e imposta la rete in modalità `eval()`. Il launcher verifica la famiglia di ciascun modello, l'assenza di calibrazione individuale e la corrispondenza degli scaler.

La tabella riporta i tre file usati dal launcher in `checkpoints_finali/ensemble/`.

| File | Origine nel protocollo congelato | SHA-256 |
|---|---|---|
| `cnn_grud.pt` | `freeze/` | `e81eaf07aa3e212a23b1102b40d094006345c00371fb9b37e64488998978f77b` |
| `gru_compact.pt` | `freeze/` | `980c6696ac3e985f2655de1f91e5a7a94fde5e8ef97645fa8dd3a6d015da2600` |
| `ensemble_calibration.json` | `calibrazione/` | `9b715ec36cea09be55eecf17079caf16ebe186eddf8118669f3fcc9ceb43e831` |

Per verificare le impronte dalla radice del repository, usare `Get-FileHash -Algorithm SHA256 -Path .\checkpoints_finali\ensemble\*` in PowerShell, `shasum -a 256 checkpoints_finali/ensemble/*` su macOS o `sha256sum checkpoints_finali/ensemble/*` su Linux.

Il launcher legge `weights` e `factors` dal JSON. L'evaluator riporta le predizioni nella scala originale. Dopo l'allineamento per identificativo, il programma calcola la media dei quantili con pesi 0,5 e 0,5 (`ensemble`). Per `ensemble_calibrated` applica `scale_intervals` una sola volta alla media, mantenendo invariata la mediana.

### Input, comandi e output

Senza `--test`, il menu propone `[1] Hidden test` e `[2] Test ufficiali`. La prima opzione chiede il percorso esterno e propone una cartella se rilevata. La seconda usa gli split configurati in `DATA/` con `allow_official_evaluation=True`. Per un test esterno, indicare direttamente il percorso al posto di `./test_esterno` nel comando seguente.

```bash
python run_evaluation.py --test "./test_esterno" --model ensemble_calibrated --device auto
```

Per i dati esterni il programma usa `GreenEarthNetDataset("custom", ...)` con dropout climatico e meteorologico disabilitati. Prima del caricamento del dataset, `load_references` legge le coppie NPZ/JSON, ricava la persistenza da `history` e `history_mask` e legge i target quando disponibili. Il programma usa `sample_ids` per associare i riferimenti alle previsioni. Usare archivi di provenienza verificata, perché la lettura degli array di oggetti abilita pickle.

Il nome della cartella identifica lo split negli output. Il runner confronta anche il percorso risolto con le directory ufficiali configurate. Una cartella esterna omonima in un altro percorso viene quindi letta come test esterno. Omettendo `--model` si ottengono entrambe le versioni, `ensemble` ed `ensemble_calibrated`. Il batch predefinito è 128 (`--batch`). `--device auto` seleziona CUDA, MPS o CPU in ordine di disponibilità.

### Output con e senza etichette

Ogni esecuzione completata salva `run_info.json` e un archivio `<modello>_<split>_predictions.npz` per ogni versione e split. La directory è `risultati_valutazione/valutazione_<data_ora>/` oppure una nuova sottocartella della destinazione indicata con `--out`. Scegliere una destinazione esterna alla cartella di test.

| Campi negli NPZ dello split | Contenuto delle predizioni | Metriche |
|---|---|---|
| Tutti i file contengono `target` e `target_mask` di forma `(N, 3, 3)` | `sample_ids`, `y_pred`, `naive`, `y_true` | `metrics.csv` con una riga per versione, split e indice |
| Entrambi i campi sono assenti in tutti i file | `sample_ids`, `y_pred`, `naive` | Solo riepilogo delle predizioni a terminale |

Se le etichette sono disponibili solo per alcune aree o se manca uno solo dei due campi, lo script segnala l'incoerenza e interrompe la valutazione. In entrambe le modalità valide, `y_pred` ha forma `(N, 3, 3, 3)`. Gli assi rappresentano finestra, acquisizione futura, indice (NDVI, GNDVI, EVI) e quantile (0.1, 0.5, 0.9).

### Rapporto con il protocollo sperimentale

Per l'inferenza esterna, con o senza etichette, bastano `run_evaluation.py`, i tre file dell'ensemble e i dati di test nel [formato previsto](data.md). Il comando `predict-hidden` del Final Protocol offre una procedura separata per la sola predizione, con manifest congelato e verifica della sua impronta. La campagna ufficiale gestisce la verifica di `final.json`, il controllo delle sessioni, Ridge, WIS, le aggregazioni per area e il bootstrap. I dettagli sono in [Esperimenti](experiments.md).

## 4. Artefatti, identità e protezioni

- I checkpoint sono di inferenza (state dict, ricetta, scaler, ordine feature/target/quantili, provenance e identità del codice); non sono resume dell'optimizer o dell'epoca. I tentativi falliti si conservano; recovery/retry segue il [protocollo](experiments.md).
- `code_identity()` comprende sorgenti Python sotto `src/` e `scripts/`, i launcher in `src/core/`, i JSON sotto `configs/` e la lista crop60. Il root `run_evaluation.py` non è incluso in questo hash; per la consegna va quindi controllato esplicitamente tramite commit/digest. La funzione sul `main` esaminato considera dirty le modifiche tracciate, non i file non tracciati; l'hash del codice comprende comunque i file che soddisfano i pattern. Il protocollo aggiunge l'hash di `requirements.txt`; la campagna registra inoltre versioni, interprete e piattaforma. Non è una certificazione universale del runtime o dei dati.
- L'adapter [official.py](../src/evaluation/official.py) carica l'oracolo originale [metrics.py](../src/evaluation/metrics.py), che conserva i byte originali (SHA-256 `c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad`). Non usare un wrapper al posto dello script fisico quando si verifica l'oracolo.
- `greenearthnet.metrics.e32.v1` identifica MASE docente, RelMAE, CRPS trapezoidale e WIS distinti. `greenearthnet.window_counts.v1` distingue popolazione, finestre valutate e target validi; i campi legacy mantengono le proprie semantiche. I report storici non sono convertiti in artefatti nuovi per autorizzare il freeze.
- Il codice della campagna ha SHA-256 `ef16b9ae5ecbff572f654f507a0c902b4bf938ff276da331a23869bf99cc563b` secondo il manifest, non l'identità delle revisioni R.4 o del software successivo. Piano e manifest vincolanti sono indicati in [esperimenti](experiments.md).

Le protezioni sono controlli di processo e provenienza, non una sandbox. Gli hash degli ID e del manifest non dimostrano l'integrità numerica degli NPZ. Le approvazioni registrate non provano autonomamente il consenso umano. Per i test esterni, il dataset in modalità `custom` esclude le etichette dagli input della rete. Il launcher le legge separatamente quando sono disponibili per il calcolo delle metriche.

## 5. Validazione e manutenzione

La suite in [tests/](../tests/) usa pytest, anche per i casi unittest. R.4 ha attestato 222 test, 65 sottotest, rendering e output sintetici, ripetizioni CPU/MPS delle cinque reti. La campagna successiva ha usato CUDA/Tesla T4 secondo i log; non dimostra equivalenza fra backend o determinismo globale. Questi sono controlli storici distinti. Sulla revisione di consegna la suite sintetica è stata rieseguita e `run_evaluation.py` è stato verificato da un clone pulito con i checkpoint inclusi.

Per la revisione di consegna sono stati verificati installazione dei requirements, import, CLI e percorsi, caricamento dei checkpoint con ricette e scaler incorporati, controllo dei digest, modalità `ensemble_calibrated` e output per VI/split, su un hidden test simulato e sui test ufficiali (metriche coincidenti con quelle riportate). Una modifica documentale non giustifica riaddestramento; una modifica funzionale richiede regressioni adeguate. Non modificare la campagna congelata per adattarla alla struttura attuale.

# Architettura software e ingressi

**Forecasting Vegetation Health from Satellite Time Series · Gruppo 4**

Per valutare il modello finale su un test esterno, seguire il [README](../README.md) per l'installazione e la [sezione 3](#3-evaluation-di-consegna) per l'esecuzione. Le sezioni 1 e 2 descrivono i moduli e i comandi della campagna sperimentale. Le sezioni 4 e 5 spiegano come verificare gli artefatti e gli output.

## 1. Responsabilità e flusso

| Pacchetto | Responsabilità | File di riferimento |
|---|---|---|
| `src/core/` | Identità, hash, JSON, seed, device, percorsi, validazioni | [identity.py](../src/core/identity.py), [runtime.py](../src/core/runtime.py), [artifacts.py](../src/core/artifacts.py), [paths.py](../src/core/paths.py) |
| `src/preprocessing/` | Lettura NPZ/JSON, split, fit-only scaler, preprocessing e batch | [raw_data.py](../src/preprocessing/raw_data.py), [splitting.py](../src/preprocessing/splitting.py), [scaler.py](../src/preprocessing/scaler.py), [preprocessing.py](../src/preprocessing/preprocessing.py), [dataset.py](../src/preprocessing/dataset.py), [contracts.py](../src/preprocessing/contracts.py) |
| `src/modeling/` | Registry, cinque reti, ablation, teste quantiliche, loss, training, checkpoint, ensemble, calibratore | [registry.py](../src/modeling/registry.py), [models/](../src/modeling/models/), [quantiles.py](../src/modeling/quantiles.py), [training.py](../src/modeling/training.py), [integrated.py](../src/modeling/integrated.py), [ensemble.py](../src/modeling/ensemble.py), [calibration.py](../src/modeling/calibration.py) |
| `src/evaluation/` | Persistence e Ridge, evaluator, metriche, report, grafici, controllo artefatti | [evaluator.py](../src/evaluation/evaluator.py), [report_metrics.py](../src/evaluation/report_metrics.py), [service.py](../src/evaluation/service.py), [advanced_metrics.py](../src/evaluation/advanced_metrics.py), [ridge_runner.py](../src/evaluation/ridge_runner.py), [plots.py](../src/evaluation/plots.py) |
| `src/protocol/` | Identità e verifica delle popolazioni, ricette, campagna, gate, workflow e recovery | [experiment_manifest.py](../src/protocol/experiment_manifest.py), [campaign_design.py](../src/protocol/campaign_design.py), [campaign.py](../src/protocol/campaign.py), [final_protocol.py](../src/protocol/final_protocol.py), [final_workflow.py](../src/protocol/final_workflow.py), [session_recovery.py](../src/protocol/session_recovery.py) |
| `src/scripts/` | Lettura degli argomenti e chiamata dei servizi | [scripts/](../src/scripts/) |

### Dalla preparazione dei dati alla valutazione

1. [config.py](../src/config.py) definisce percorsi, feature, indici vegetativi e quantili. La cartella [configs/](../configs/) contiene la lista delle aree crop60, il manifest delle partizioni e il piano degli esperimenti.
2. Il preprocessing assegna le finestre alle partizioni e stima lo scaler sui soli dati di fit. Il dataset costruisce i batch. Il campo `model_inputs` contiene le feature ammesse, mentre target e identificativi restano separati. Il [contratto dei dati](data.md) specifica forme, maschere e ordine delle variabili.
3. Il registro dei [modelli](models.md) associa a ciascuna famiglia la configurazione della rete. Il trainer ottimizza la loss e salva i checkpoint. Il protocollo usa le partizioni di selezione e calibrazione in momenti distinti.
4. L'evaluator riporta le predizioni nella scala originale degli indici. La campagna produce metriche, report e artefatti di verifica secondo il [protocollo sperimentale](experiments.md).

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
| Valutazione del modello finale su un test esterno (metriche se il test è etichettato) | `python run_evaluation.py` |

Eseguire i comandi dalla radice del progetto. Per i moduli che richiedono argomenti, aggiungere `--help` per consultarne la sintassi. Ad esempio, `python -m src.scripts.campaign plan` verifica il piano e riepiloga gli esperimenti previsti.

### Famiglie di modelli

- `AVAILABLE_MODELS`: CNN-GRU-D, TFT, GRU Compact, TSMixer, TCN-Delay.
- `HISTORICAL_MODELS`: CNN-GRU-D e TFT, espansione di `all` nella pipeline P.5.2.
- `CAMPAIGN_REFERENCES`: C/T/G/M/D, i cinque riferimenti della campagna eseguita.

Il launcher interattivo gestisce sia esperimenti liberi sia la campagna completa. La campagna registra configurazioni e partizioni, congela la selezione, calibra gli intervalli e congela il modello finale prima della valutazione. Per riprodurre le predizioni con i pesi forniti è sufficiente il comando della sezione seguente.

## 3. Evaluation di consegna

### Comando per il modello finale

Dalla radice del progetto, sostituire `./test_esterno` con la directory dello split da valutare. Il percorso esplicito permette di eseguire il comando senza interazione.

```bash
python run_evaluation.py --test "./test_esterno" --model ensemble_calibrated --device cpu --out "./risultati_valutazione"
```

[run_evaluation.py](../run_evaluation.py) usa i due modelli finalisti con seed 42. L'opzione `--model ensemble_calibrated` seleziona la previsione finale. Con `--model ensemble` si ottiene la media dei quantili prima della calibrazione. Omettendo `--model` si salvano entrambe le versioni con una sola esecuzione di ciascuna rete per batch.

### Selezione del test

| Modalità | Comportamento |
|---|---|
| `python run_evaluation.py` | Il menu propone `[1] Hidden test` e `[2] Test ufficiali`. La prima opzione chiede il percorso e propone quello rilevato, se disponibile. |
| `--test "./test_esterno"` | Legge la cartella indicata e usa il suo nome come identificativo dello split. |
| `--test hidden` | Usa il primo percorso valido trovato. Se la ricerca fallisce, chiede il percorso. |
| `--test ufficiale` | Richiede tutti e tre gli split configurati in `DATA/` o sotto `GREENEARTHNET_DATA_DIR`. Li valuta come `val_id`, `ood_s` e `ood_t`. |

La ricerca automatica consulta, nell'ordine, la costante Python `HIDDEN_TEST_DIR` (inizialmente `None`), la variabile d'ambiente `GREENEARTHNET_HIDDEN_TEST_DIR` e le cartelle con prefisso `hidden` nella directory dei dati, nella radice del progetto e nella sua directory padre. Per i test esterni scegliere un nome di cartella diverso da `val_id`, `ood_s` e `ood_t`, riservati agli split configurati.

### Checkpoint e controlli di integrità

La ricerca parte da [checkpoints_finali/](../checkpoints_finali/) oppure dalla directory indicata con `--checkpoint-dir`. La funzione `find_ensembles` esamina la directory indicata e le sottocartelle immediate. Seleziona il record `ensemble_calibration.json` con nome `ensemble`, valore predefinito anche quando il campo `name` è assente. La cartella `ensemblefull/` contiene un esperimento separato a cinque reti e viene ignorata.

I tre file utilizzati si trovano in [checkpoints_finali/ensemble/](../checkpoints_finali/ensemble/).

| File | Origine nel protocollo congelato | SHA-256 |
|---|---|---|
| `cnn_grud.pt` | `freeze/` | `e81eaf07aa3e212a23b1102b40d094006345c00371fb9b37e64488998978f77b` |
| `gru_compact.pt` | `freeze/` | `980c6696ac3e985f2655de1f91e5a7a94fde5e8ef97645fa8dd3a6d015da2600` |
| `ensemble_calibration.json` | `calibrazione/` | `9b715ec36cea09be55eecf17079caf16ebe186eddf8118669f3fcc9ceb43e831` |

Il programma confronta i nomi dei file `.pt` con `members`, escludendo i file che terminano in `_calibrated.pt`. Verifica le impronte dei pesi quando il JSON contiene `member_sha256`, come nel record fornito. L'impronta del JSON può essere controllata separatamente con il comando seguente in PowerShell.

```powershell
Get-FileHash -Algorithm SHA256 -Path .\checkpoints_finali\ensemble\*
```

La funzione `load_members` richiama `load_checkpoint` per ricostruire architettura, pesi e scaler. Controlla la corrispondenza tra nome del file e famiglia, l'assenza di calibrazione individuale e l'uguaglianza degli scaler. Il caricamento usa i parametri di normalizzazione già stimati durante il training.

### Dalle finestre alle previsioni

1. **Lettura dei riferimenti.** Per ogni file `<area>.npz`, `load_references` cerca il corrispondente `<area>.json`; il nome del file deve coincidere con il campo `area` del JSON. Usa `feature_names`, `history` e `history_mask` per calcolare la persistenza. Se presenti, legge `target` di forma `(N, 3, 3)` e imposta a `NaN` i valori esclusi da `target_mask`. Se in tutti i file mancano entrambi i campi, il test è trattato come non etichettato. Un test misto, o un file con uno solo dei due campi, interrompe l'esecuzione.
2. **Costruzione del dataset.** `make_dataset` usa la modalità `custom` per i dati esterni e abilita la valutazione esplicita per gli split ufficiali. Il dropout climatico e meteorologico è disattivato. Gli archivi NPZ possono contenere array di oggetti letti con pickle, quindi usare dati di provenienza verificata. Per tutti i campi necessari consultare [Dataset e preprocessing](data.md).
3. **Inferenza e allineamento.** `predict` richiama l'evaluator con `inference_only=True`. Il programma verifica che le reti restituiscano gli stessi identificativi nello stesso ordine. La funzione `align` abbina ogni previsione al target (se presente) e alla persistenza tramite il percorso relativo del file e l'indice della finestra. Controlla anche il numero complessivo di finestre.
4. **Media e calibrazione.** [combine_raw_predictions](../src/modeling/ensemble.py) calcola la media dei quantili in scala originale con pesi 0,5 e 0,5. [scale_intervals](../src/modeling/calibration.py) moltiplica le distanze di q10 e q90 dalla mediana per il fattore dell'indice. La mediana resta invariata. I fattori arrotondati sono 1,0580 per NDVI, 1,0368 per GNDVI e 1,0790 per EVI. Il calcolo usa i valori completi del JSON.
5. **Metriche.** Per i test etichettati, `metric_rows` applica le [metriche dei docenti](../src/evaluation/metrics.py) separatamente per indice, split e versione dell'ensemble. Per i test non etichettati questo passo è saltato e il programma stampa un riepilogo dei file di previsione salvati.

Il batch predefinito contiene 128 finestre ed è configurabile con `--batch`. La modalità predefinita `--device auto` seleziona in ordine di disponibilità CUDA, MPS o CPU.

### Output e interpretazione

Ogni esecuzione crea una cartella `valutazione_AAAAMMGG_HHMMSS/` sotto `risultati_valutazione/` o sotto il percorso passato a `--out`. Tenere gli output fuori dalla directory del test perché lo script cerca ricorsivamente tutti i file NPZ.

| File | Contenuto |
|---|---|
| `metrics.csv` | Tre righe per split e versione, una per ciascun indice vegetativo. Assente se il test non ha target. |
| `<modello>_<split>_predictions.npz` | `sample_ids` identifica le finestre, `y_pred` contiene le previsioni, `y_true` i target osservati (solo per test etichettati) e `naive` la persistenza. |
| `run_info.json` | Percorsi dei dati e dei checkpoint, versioni valutate, membri, pesi, fattori, impronte, quantili e test non etichettati (`unlabelled_tests`). |

Gli assi di `y_pred` sono finestra, acquisizione futura, indice (NDVI, GNDVI, EVI) e quantile (0.1, 0.5, 0.9). Per esempio, `y_pred[:, 1, 2, 1]` estrae la mediana dell'EVI alla seconda acquisizione futura per tutte le finestre.

### Ambito della valutazione

Il programma autonomo calcola le metriche solo su dati etichettati; su dati privi di etichette salva soltanto le previsioni. Il comando `python -m src.scripts.final_protocol predict-hidden --help` descrive la procedura alternativa del protocollo completo, che richiede anche il manifest congelato e la sua impronta. L'opzione per il percorso del test in `run_evaluation.py` è `--test`. L'opzione `--data-dir` appartiene al comando `predict-hidden`.

La campagna scientifica gestisce separatamente la verifica di `final.json`, il controllo delle sessioni ufficiali, le baseline Ridge, il WIS e le analisi bootstrap. Per i risultati aggregati della campagna consultare [Esperimenti](experiments.md).

## 4. Artefatti, identità e protezioni

I checkpoint contengono i pesi e i metadati per ricostruire la rete in inferenza. Il recupero di una sessione di training segue la procedura descritta nel [protocollo](experiments.md).

- `code_identity()` comprende sorgenti Python sotto `src/` e `scripts/`, i launcher in `src/core/`, i JSON sotto `configs/` e la lista crop60. Il root `run_evaluation.py` non è incluso in questo hash. Per la consegna va quindi controllato esplicitamente tramite commit/digest. La funzione sul `main` esaminato considera dirty le modifiche tracciate, non i file non tracciati. L'hash del codice comprende comunque i file che soddisfano i pattern. Il protocollo aggiunge l'hash di `requirements.txt`. La campagna registra inoltre versioni, interprete e piattaforma. Non è una certificazione universale del runtime o dei dati.
- L'adapter [official.py](../src/evaluation/official.py) carica l'oracolo originale [metrics.py](../src/evaluation/metrics.py), che conserva i byte originali (SHA-256 `c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad`). Non usare un wrapper al posto dello script fisico quando si verifica l'oracolo.
- `greenearthnet.metrics.e32.v1` identifica MASE docente, RelMAE, CRPS trapezoidale e WIS distinti. `greenearthnet.window_counts.v1` distingue popolazione, finestre valutate e target validi. I campi legacy mantengono le proprie semantiche. I report storici non sono convertiti in artefatti nuovi per autorizzare il freeze.
- Il codice della campagna ha SHA-256 `ef16b9ae5ecbff572f654f507a0c902b4bf938ff276da331a23869bf99cc563b` secondo il manifest, non l'identità delle revisioni R.4 o del software successivo. Piano e manifest vincolanti sono indicati in [esperimenti](experiments.md).

## 5. Validazione e manutenzione

Per eseguire la [suite sintetica](../tests/) nell'ambiente descritto nel README, usare i seguenti comandi dalla radice del progetto.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Per verificare entrambe le versioni su un singolo split etichettato, omettere `--model` nel comando della sezione 3. Confrontare i due archivi NPZ e il CSV.

- Gli identificativi devono apparire nello stesso ordine nei due archivi.
- Entrambi gli array `y_pred` devono avere forma `(N, 3, 3, 3)` e quantili ordinati.
- Le mediane devono coincidere. I fattori di calibrazione modificano soltanto le distanze degli estremi dalla mediana.
- Il CSV deve contenere sei righe di dati, tre per ciascuna versione.

Il controllo su CPU con i checkpoint forniti e due finestre sintetiche etichettate ha prodotto due archivi con forma `(2, 3, 3, 3)`, mediane coincidenti e sei righe di metriche. Questa prova verifica il percorso di inferenza. La valutazione delle prestazioni sui dati reali è documentata in [Esperimenti](experiments.md).

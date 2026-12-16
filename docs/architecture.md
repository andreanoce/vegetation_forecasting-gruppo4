# Architettura software e ingressi

**GreenEarthNet · Gruppo 4 | Allineamento al 12 dicembre 2026**

Questa guida descrive l'organizzazione software consolidata in R.3–R.4 e gli ingressi presenti su `main` al commit [`0501026d600f526aa4d7ff213cd434d728a8c16d`](https://github.com/andreanoce/vegetation_forecasting-gruppo4/commit/0501026d600f526aa4d7ff213cd434d728a8c16d). Il training è stato eseguito su una revisione precedente. Non è una nuova architettura predittiva. Il [README](../README.md) contiene il quick start; [dataset](data.md), [modelli](models.md) e [esperimenti](experiments.md) contengono i dettagli scientifici.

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

Il flusso di consegna è distinto: `run_evaluation.py` → due checkpoint seed 42 con scaler → dataset custom → inferenza raw allineata per ID → media dei quantili → eventuale calibrazione → metriche dei docenti sulle etichette lette separatamente.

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
| Evaluation supervisionata di consegna su dati esterni | `python run_evaluation.py` |

Tutto il codice dei servizi si importa da `src/`; i vecchi pacchetti ponte (`Modelli/`, `src/Prep/`, `src/Eval/`, wrapper in `scripts/`) sono stati rimossi. In radice è presente solo `run_evaluation.py`; i launcher `run_campaign.py`, `main_interattivo.py` ed `ensemblefull.py` sono in `src/core/`. `scripts/eda/` contiene le analisi esplorative storiche. Non si promette compatibilità con qualunque checkpoint precedente.

Tre insiemi del registry non vanno confusi:

- `AVAILABLE_MODELS`: CNN-GRU-D, TFT, GRU Compact, TSMixer, TCN-Delay.
- `HISTORICAL_MODELS`: CNN-GRU-D e TFT, espansione di `all` nella pipeline P.5.2.
- `CAMPAIGN_REFERENCES`: C/T/G/M/D, i cinque riferimenti della campagna eseguita.

Il launcher distingue esperimento libero e protocollo completo. Nel primo il riepilogo mantiene run e ricette distinti, inclusi ID di fit/selection, scaler e checkpoint; non media indiscriminatamente per nome di modello. Nel secondo coordina le CLI di campagna, il doppio freeze e la valutazione. Può copiare i due checkpoint finalisti, le versioni calibrate e il JSON dell'ensemble in `checkpoints_finali/` e avviare il runner di consegna. L'eventuale sostituzione di file preesistenti passa da una richiesta interattiva. Per questa consegna non occorre rilanciare il launcher di training; usare copie verificate degli artefatti già prodotti. Il gate WIS corrente può registrare la ratifica automaticamente; ciò non attesta un'approvazione umana.

## 3. Evaluation di consegna

### File richiesti e caricamento

`run_evaluation.py` usa per default `checkpoints_finali/`. Considera ensemble la cartella stessa e ogni sottocartella che contiene `ensemble_calibration.json` (consegna: `ensemble/` con i due finalisti, `ensemblefull/` con le cinque famiglie prodotto da `src/core/ensemblefull.py`). Per ciascuno richiede che i `.pt` non terminanti in `_calibrated` coincidano con `members` e con `member_sha256` del JSON, che ogni file contenga la famiglia del suo nome, che i membri siano non calibrati e che tutti gli scaler incorporati coincidano. I membri con lo stesso digest sono caricati ed eseguiti una sola volta. `load_checkpoint` ricostruisce ricetta, architettura e scaler dal checkpoint, verifica schema, ordine di feature/target/quantili, provenienza e compatibilità del manifest; carica i pesi con `strict=True` e pone il modello in `eval()`. Non occorre ricalcolare lo scaler, né allenare le reti.

File di `checkpoints_finali/ensemble/`, inclusi nel repository e copiati byte per byte dagli archivi originali (le versioni `_calibrated.pt` individuali non sono più usate dal runner e non sono incluse):

| File | Origine nel protocollo congelato | SHA-256 |
|---|---|---|
| `cnn_grud.pt` | `freeze/` | `e81eaf07aa3e212a23b1102b40d094006345c00371fb9b37e64488998978f77b` |
| `gru_compact.pt` | `freeze/` | `980c6696ac3e985f2655de1f91e5a7a94fde5e8ef97645fa8dd3a6d015da2600` |
| `ensemble_calibration.json` | `calibrazione/` | `9b715ec36cea09be55eecf17079caf16ebe186eddf8118669f3fcc9ceb43e831` |
| `cnn_grud_calibrated.pt` (opzionale) | `calibrazione/` | `4c6479d6821c85372ad4cfe9dd76e6bf896b691856d1e79cf55c002935d3729b` |
| `gru_compact_calibrated.pt` (opzionale) | `calibrazione/` | `0de6ea1d73e19e221f2363a4ebc00ddaefa7b972adffbdb6c222fcdefae71fad` |

Verifica: `shasum -a 256 checkpoints_finali/ensemble/*` (macOS) oppure `sha256sum` (Linux/Git Bash); i file consegnati corrispondono alla tabella. È possibile indicare una directory di checkpoint diversa con `--checkpoint-dir`.

Il runner legge `weights` e `factors` dal JSON di ciascun ensemble. Esegue sempre i membri non calibrati, denormalizza in raw tramite l'evaluator, combina gli array allineati per ID con i pesi del JSON (`<nome>`) e applica `scale_intervals` una sola volta con i fattori del JSON (`<nome>_calibrated`).

### Input, comandi e output

Il runner legge i target e la persistenza con `load_references`, separatamente dall'inferenza, e li riconcilia in base a `sample_ids`. Il test è chiesto all'avvio (`[1] Hidden test`: percorso della cartella, con proposta automatica se esiste già una cartella `hidden*`; `[2] Test ufficiali`: val_id/ood-s/ood-t di DATA) oppure passato con `--test hidden|ufficiale|<percorso>`. Hidden test e percorsi manuali sono letti con `GreenEarthNetDataset("custom", ...)`, che rifiuta le cartelle degli split ufficiali; il test ufficiale usa gli split configurati con `allow_official_evaluation=True`. Dropout disabilitati. Ogni cartella deve contenere coppie NPZ/JSON con `history`, `history_mask` e, per le metriche, `target`, `target_mask` (shape `(N,3,3)`). Se tutti gli NPZ sono privi di `target`/`target_mask` il runner salva solo le predizioni (`sample_ids`, `y_pred`, `naive`) e stampa un riepilogo senza `metrics.csv`; un test misto è rifiutato. I dati esterni devono essere fidati: il runner abilita pickle per NPZ object.

```bash
python run_evaluation.py --test /percorso/test_autorizzato --device auto --out /percorso/output_esterno
```

Lo split prende il nome della cartella (per il test ufficiale `val_id`, `ood_s`, `ood_t`). `--model` limita gli endpoint (default entrambi: `ensemble`, `ensemble_calibrated`); `ensemblefull/` non viene valutato dal runner. `auto` preferisce CUDA, poi MPS, poi CPU. Batch inference 128 (`--batch`). L'output è `risultati_valutazione/valutazione_<timestamp>/` di default, oppure sotto `--out`. Produce `metrics.csv` per split e VI, `run_info.json` e NPZ con `sample_ids`, `y_pred`, `y_true`, `naive`. Scegliere una destinazione nuova, fuori da DATA e dalle sorgenti congelate.

**Limiti del runner e verifica di consegna.** Non carica `final.json` e non sostituisce le verifiche di provenienza del Final Protocol. Il controllo dei digest dei membri nel JSON è condizionato alla presenza del campo; per la consegna usare il record originale, non un JSON ricostruito. Il runner non calcola WIS, macro-area o bootstrap, non valuta Ridge e non applica il blocco di sessione V completata. `Dataset.custom` rifiuta percorsi sovrapposti agli split ufficiali configurati; `load_references` viene però chiamato prima del Dataset e legge le label. Per gli split ufficiali già valutati non usare questo ingresso, non copiare/rinominare i dati per aggirare il controllo, non ripetere V. L'ingresso destinato a dati senza etichette è `final_protocol predict-hidden`, che richiede il freeze e i relativi controlli ed esporta predizioni, non metriche. Il test annunciato dai docenti il 4 dicembre è etichettato, quindi si valuta con `run_evaluation.py`.

## 4. Artefatti, identità e protezioni

- I checkpoint sono di inferenza (state dict, ricetta, scaler, ordine feature/target/quantili, provenance e identità del codice); non sono resume dell'optimizer o dell'epoca. I tentativi falliti si conservano; recovery/retry segue il [protocollo](experiments.md).
- `code_identity()` comprende sorgenti Python sotto `src/` e `scripts/`, i launcher in `src/core/`, i JSON sotto `configs/` e la lista crop60. Il root `run_evaluation.py` non è incluso in questo hash; per la consegna va quindi controllato esplicitamente tramite commit/digest. La funzione sul `main` esaminato considera dirty le modifiche tracciate, non i file non tracciati; l'hash del codice comprende comunque i file che soddisfano i pattern. Il protocollo aggiunge l'hash di `requirements.txt`; la campagna registra inoltre versioni, interprete e piattaforma. Non è una certificazione universale del runtime o dei dati.
- L'adapter [official.py](../src/evaluation/official.py) carica l'oracolo originale [metrics.py](../src/evaluation/metrics.py), che conserva i byte originali (SHA-256 `c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad`). Non usare un wrapper al posto dello script fisico quando si verifica l'oracolo.
- `greenearthnet.metrics.e32.v1` identifica MASE docente, RelMAE, CRPS trapezoidale e WIS distinti. `greenearthnet.window_counts.v1` distingue popolazione, finestre valutate e target validi; i campi legacy mantengono le proprie semantiche. I report storici non sono convertiti in artefatti nuovi per autorizzare il freeze.
- Il codice della campagna ha SHA-256 `ef16b9ae5ecbff572f654f507a0c902b4bf938ff276da331a23869bf99cc563b` secondo il manifest, non l'identità delle revisioni R.4 o del software successivo. Piano e manifest vincolanti sono indicati in [esperimenti](experiments.md).

Le protezioni sono controlli di processo e provenienza, non una sandbox. Gli hash degli ID e del manifest non dimostrano l'integrità numerica degli NPZ. Le approvazioni registrate non provano autonomamente il consenso umano. L'inferenza custom/Hidden non legge le etichette nel Dataset; il runner supervisionato separato le legge per le metriche.

## 5. Validazione e manutenzione

La suite in [tests/](../tests/) usa pytest, anche per i casi unittest. R.4 ha attestato 222 test, 65 sottotest, rendering e output sintetici, ripetizioni CPU/MPS delle cinque reti. La campagna successiva ha usato CUDA/Tesla T4 secondo i log; non dimostra equivalenza fra backend o determinismo globale. Questi sono controlli storici distinti. Sulla revisione di consegna la suite sintetica è stata rieseguita e `run_evaluation.py` è stato verificato da un clone pulito con i checkpoint inclusi.

Per la revisione di consegna sono stati verificati installazione dei requirements, import, CLI e percorsi, caricamento dei checkpoint con ricette e scaler incorporati, controllo dei digest, modalità `ensemble_calibrated` e output per VI/split, su un hidden test simulato e sui test ufficiali (metriche coincidenti con quelle riportate). Una modifica documentale non giustifica riaddestramento; una modifica funzionale richiede regressioni adeguate. Non modificare la campagna congelata per adattarla alla struttura attuale.

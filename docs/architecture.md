# Architettura software e ingressi

**GreenEarthNet · Gruppo 4 | Candidato R.4, 7 dicembre 2026**

Questa guida descrive l'organizzazione consolidata in R.3-R.4, non una nuova architettura predittiva. Il [README](../README.md) contiene il quick start; [dataset](data.md), [modelli](models.md) e [esperimenti](experiments.md) contengono i dettagli scientifici.

## 1. Responsabilità e flusso

| Pacchetto | Responsabilità | File di riferimento |
|---|---|---|
| `src/core/` | Identità, hash, JSON, seed, device, percorsi, validazioni | [identity.py](../src/core/identity.py), [runtime.py](../src/core/runtime.py), [artifacts.py](../src/core/artifacts.py), [paths.py](../src/core/paths.py) |
| `src/preprocessing/` | Lettura NPZ/JSON, split, fit-only scaler, preprocessing e batch | [raw_data.py](../src/preprocessing/raw_data.py), [splitting.py](../src/preprocessing/splitting.py), [scaler.py](../src/preprocessing/scaler.py), [preprocessing.py](../src/preprocessing/preprocessing.py), [dataset.py](../src/preprocessing/dataset.py), [contracts.py](../src/preprocessing/contracts.py) |
| `src/modeling/` | Registry, cinque reti, ablation, teste quantiliche, loss, training, checkpoint, calibratore | [registry.py](../src/modeling/registry.py), [models/](../src/modeling/models/), [quantiles.py](../src/modeling/quantiles.py), [training.py](../src/modeling/training.py), [integrated.py](../src/modeling/integrated.py), [checkpoints.py](../src/modeling/checkpoints.py) |
| `src/evaluation/` | Persistence e Ridge, evaluator, metriche, report, grafici, controllo artefatti | [evaluator.py](../src/evaluation/evaluator.py), [report_metrics.py](../src/evaluation/report_metrics.py), [service.py](../src/evaluation/service.py), [advanced_metrics.py](../src/evaluation/advanced_metrics.py), [ridge_runner.py](../src/evaluation/ridge_runner.py), [plots.py](../src/evaluation/plots.py) |
| `src/protocol/` | Identità e verifica delle popolazioni, ricette, campagna, gate, workflow e recovery | [experiment_manifest.py](../src/protocol/experiment_manifest.py), [campaign_design.py](../src/protocol/campaign_design.py), [campaign.py](../src/protocol/campaign.py), [final_protocol.py](../src/protocol/final_protocol.py), [final_workflow.py](../src/protocol/final_workflow.py), [session_recovery.py](../src/protocol/session_recovery.py) |
| `src/cli/` | Parsing degli argomenti e dispatch verso i servizi | [cli/](../src/cli/) |

Il flusso logico è: CLI -> protocollo e servizi -> Data Contract e modelli -> evaluator -> artefatti e verificatori. `src/core/` fornisce utility condivise. Non si tratta di una gerarchia di import strettamente lineare: i servizi cooperano e il protocollo invoca i runner; non occorre importare una CLI per riusare i servizi applicativi. I wrapper storici non duplicano il trainer o il calcolo delle metriche.

`src/config.py` centralizza le feature, i percorsi e i valori comuni. I tre file in [configs/](../configs/) fissano lista crop60, manifest e piano. Le label di supervisione e gli ID non entrano in `model_inputs`; le reti ricevono solo le feature ammesse. Il training usa una loss comune; l'evaluator produce metriche raw, applicando l'inversa quando necessario.

## 2. Ingressi pubblici e compatibilità

| Operazione | Ingresso canonico | Ingresso storico |
|---|---|---|
| Piano, init, stage M0-M4, status, verify, template e ratifica WIS | `python -m src.cli.campaign` | `python run_campaign.py` |
| Check del preprocessing, pipeline/train esplorativi, eval interna, predict custom debug | `python -m src.cli.pipeline` | `python -m Modelli.pipeline`, `python -m scripts.orchestrator` |
| Trainer/inferenza di una rete e parser specifici | `python -m src.cli.train` | `python -m Modelli.main` |
| Launcher interattivo | `python -m src.cli.interactive` | `python main_interattivo.py` |
| Baseline Ridge fit-only e report | `python -m src.cli.run_ridge` | `python -m scripts.run_ridge` |
| Evaluation avanzata interna | `python -m src.cli.run_advanced_evaluation` | `python -m scripts.run_advanced_evaluation` |
| M5 opzionale | `python -m src.cli.run_m5` | `python -m scripts.run_m5` |
| Freeze, calibrazione, V ufficiale, Hidden | `python -m src.cli.final_protocol` | `python -m scripts.final_protocol` |
| Verifica offline V | `python -m src.cli.verify_official_evaluation` | `python -m scripts.verify_official_evaluation` |
| Recovery tecnico | `python -m src.cli.recover_session` | `python -m scripts.recover_session` |
| Manifest da metadati | `python -m src.cli.build_experiment_manifest` | `python -m scripts.build_experiment_manifest` |

Sono stati migrati 52 ingressi/moduli: gli import storici risolvono agli oggetti canonici (verifica 52/52 in R.4); gli ingressi eseguibili delegano al parser e al `main` di competenza. Non si promette la compatibilità di qualunque vecchio checkpoint o di tutte le CLI storiche con sessioni di epoche diverse. In particolare `Modelli.pipeline` è stato corretto in R.4 per invocare realmente il `main` e riprodurre il dry-run canonico.

Tre insiemi del registry non vanno confusi:

- `AVAILABLE_MODELS`: CNN-GRU-D, TFT, GRU Compact, TSMixer, TCN-Delay.
- `HISTORICAL_MODELS`: CNN-GRU-D e TFT, espansione di `all` nell'ingresso P.5.2.
- `CAMPAIGN_REFERENCES`: C/T/G/M, i quattro riferimenti del piano corrente; TCN-Delay resta esplorativa.

Il launcher distingue esperimento libero e protocollo completo. Nel primo il riepilogo mantiene run e ricette distinti, inclusi ID di fit/selection, scaler e checkpoint; non media indiscriminatamente per nome di modello. Nel secondo coordina le CLI di campagna e Final Protocol, fermandosi ai gate. Il launcher non sostituisce le approvazioni del gruppo.

## 3. Artefatti, identità e protezioni

- I checkpoint sono di inferenza (state dict, ricetta, scaler, ordine feature/target/quantili, provenance e identità del codice); non sono resume dell'optimizer o dell'epoca. I tentativi falliti si conservano; recovery/retry segue il [protocollo](experiments.md).
- `code_identity()` comprende i sorgenti Python sotto `src/`, `Modelli/`, `scripts/`, i due launcher root e configurazioni scientifiche. Il protocollo aggiunge l'hash di `requirements.txt`; la campagna registra inoltre versioni, interprete e piattaforma. Non è una certificazione universale del runtime o dei dati.
- L'adapter [official.py](../src/evaluation/official.py) carica l'oracolo originale [metrics.py](../src/evaluation/metrics.py), che conserva i byte originali (impronta SHA-256 verificata). Non usare il wrapper al posto dello script fisico quando si verifica l'oracolo.
- `greenearthnet.metrics.e32.v1` identifica MASE docente, RelMAE, CRPS trapezoidale e WIS distinti. `greenearthnet.window_counts.v1` distingue popolazione, finestre valutate e target validi; i campi legacy mantengono le proprie semantiche. I report storici non sono convertiti in artefatti nuovi per autorizzare il freeze.
- Il codice operativo R.4 ha SHA-256 `2beb68e66c4423efae026babf8db4720e8ef5ee2d279ac5856ecada14fd80a73`; il piano ha SHA-256 `f0accc2f843bd05d0ec08672ce72072907f8e9af3529b15874fdd2cd0c451395`. La fase R.5 modifica solo documentazione. Worktree scientifico pulito e attestazione reale restano passaggi distinti.

Le protezioni implementate sono controlli di processo e provenienza, non una sandbox. Gli hash degli ID e del manifest non dimostrano l'integrità numerica degli NPZ. L'inferenza custom/Hidden non legge le etichette; gli split ufficiali supervisionati sono riservati al Final Protocol.

## 4. Validazione e manutenzione

La suite in [tests/](../tests/) usa pytest, anche per i casi unittest. R.4 ha attestato 222 test, 65 sottotest, rendering e output sintetici, ripetizioni CPU/MPS delle cinque reti. Per i limiti e le prove storiche consultare [esperimenti](experiments.md). Una modifica documentale non giustifica il riaddestramento dei modelli; una modifica funzionale richiede regressioni adeguate e una nuova identità operativa.

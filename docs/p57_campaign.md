# P.5.7 — Campagna riproducibile e chiusura del consolidamento

Data: 1 dicembre 2026. Si implementa il piano A.5.2.8 senza modificare manifest, budget, modelli o criteri di selezione. Accettazione del codice e risultati scientifici sono distinti. La validazione reale della campagna completa avverrà in M, dopo revisione del gruppo; prima non si accede alle etichette di calibration né agli split ufficiali.

## 1. Contratti e decisioni

`Modelli/campaign_design.py` costruisce ricette e decisioni; `scripts/run_campaign.py` esegue un solo stage e riverifica i precedenti. Il piano JSON è verificato byte per byte. Scaler, manifest, versione del codice, commit, ambiente, batch e backend sono comuni. Il pilot usa `limit=2048` (512 per selection), subset seed 2026 e non produce ranking. M1/M2: 8 epoche fisse, AdamW, lr .001, wd .0001, dropout .1, nessuna augmentation. M3/M4: fino a 20 epoche con scheduler plateau factor .5 patience 2, early stopping patience 5. Grad clip 1 e loss pinball normalizzata nel trainer comune. Checkpoint scelto con media equa delle pinball normalizzate; confronto intermodello con media equa del WIS raw delle due selection. Per tutti il fit completo ha 81.476 finestre; selection 3.361/9.551; calibration 848/2.953 riservate. M1 include anche la Ridge full-fit e OOF; B0/B1 sono esportate dalle sei ricette M3 e verificate identiche, non ricontate come training neurali.

- M1: C, T, G. M2: A1 sul C, A2 sul T; A3/A4 sulla famiglia migliore di M1. Promuovere ablation solo con miglioramento WIS medio >=1% e degrado di nessuno split >2%. In caso di più ablation accettate della stessa famiglia, solo la migliore, senza combinazione. Ordinare le famiglie e promuoverne due distinte.
- M3: per famiglia, ricetta promossa con lr .001, stessa con .0005, capacità ridotta con .001. Conservare tutte le prove, selezionare la minima WIS media. M4: stesse configurazioni con seed 43 e 44. La raccomandazione usa la media dei tre seed, non il migliore. Entro 1% dal miglior medio e senza degrado per split >2%, tie-break meno parametri allenabili, poi tempo medio train sul medesimo backend, poi ID lessicografico. Le metriche del checkpoint seed42 sono tenute distinte dalla statistica sui tre seed. Nessuna approvazione automatica; eventuale Ridge superiore è esplicitamente ammessa come endpoint probabilistico dopo revisione.

Budget: 17 run scientifici, <=256 epoche complessive e <=81.664 aggiornamenti batch256 (<=163.072 batch128). Cap sui run accettati; retry tecnici restano registrati e possono aumentare il costo computazionale. M0 e Ridge esclusi dal cap neurale. Tempi di training/validation, optimizer step e parametri verificati; throughput M0 misurato come finestre/tempo train, non durata end-to-end. Peak memory non rilevata in modo portabile, `null`/N/A: annotare separatamente eventuali OOM e il comportamento del dispositivo, senza inventare misure.

## 2. Validazione locale P.5.7 (non scientifica)

```bash
python -m unittest discover -s tests -v
CAM57="runs/p57_$(date +%Y%m%d_%H%M%S)_smoke"
python -m scripts.run_campaign plan
python -m scripts.run_campaign init --run-dir "$CAM57" \
  --scaler-path runs/a51_scaler/scaler.json --device mps --batch 8 --smoke
python -m scripts.run_campaign run --run-dir "$CAM57" --stage M0
python -m scripts.run_campaign verify --run-dir "$CAM57"
python -m scripts.run_campaign status --run-dir "$CAM57"
```

Lo smoke usa 128 finestre fit, 32 per selection, una epoca, batch 8, tre modelli e Ridge. Verifica report, checkpoint, scaler, ID, quantili, ricette e budget. Non può proseguire a M1 né produrre il summary autorizzante il freeze. I test sintetici coprono anche l'intera sequenza M0–M4 (child simulati), non equivalgono a un training full-scale.

## 3. Uso dopo approvazione del gruppo: M0–M4

Non eseguire questa sezione per validare P.5.7. Prima occorre committare e verificare il worktree e approvare il protocollo; nessuna modifica al codice dopo l'avvio. Ogni sessione va mantenuta nello stesso percorso e ambiente. Usare le versioni già validate e `GREENEARTHNET_DATA_DIR` corretto.

```bash
CAM="runs/campaign_$(date +%Y%m%d_%H%M%S)"
python -m scripts.run_campaign init --run-dir "$CAM" \
  --scaler-path runs/a51_scaler/scaler.json --device mps --batch 256
python -m scripts.run_campaign run --run-dir "$CAM" --stage M0
python -m scripts.run_campaign verify --run-dir "$CAM"
```

M0 serve per funzionalità e costo: se la memoria non basta, inizializzare una nuova campagna batch128 e ripetere M0. Se MPS non è disponibile o non supporta tutte le operazioni, usare una nuova campagna con backend comune esplicito, non cambiare device fra modelli. Nessun fallback MPS implicito. Non cambiare batch/backend a metà campagna; se necessario, conservare i tentativi e ripartire con una nuova identità prima di M1. Non stimare il costo full-scale dal micro-smoke di 128 finestre.

Dopo aver esaminato lo stage precedente, eseguire **uno alla volta**:

```bash
python -m scripts.run_campaign run --run-dir "$CAM" --stage M1 --execute-scientific
python -m scripts.run_campaign run --run-dir "$CAM" --stage M2 --execute-scientific
python -m scripts.run_campaign run --run-dir "$CAM" --stage M3 --execute-scientific
python -m scripts.run_campaign run --run-dir "$CAM" --stage M4 --execute-scientific
python -m scripts.run_campaign verify --run-dir "$CAM"
```

Ogni tentativo è in `M*/<id>/attempt_NNN/run`, con `attempt.json` e `execution.log`. `status` indica registri presenti, non l'integrità; `verify` rilegge gli artefatti. Se un child fallisce per guasto tecnico, mantenere il log e usare `--retry-reason 'motivo reale'` sullo stesso stage. Nessun overwrite dei run e nessun resume a metà epoca: un nuovo tentativo ripete il training con la stessa ricetta. Se rimane `.campaign.lock` dopo una terminazione anomala, prima verificare che nessun processo sia attivo e ispezionare i registri: un tentativo `running` richiede revisione manuale; non promuoverlo a verificato. Il lock impedisce esecuzione concorrente, non è una sandbox di sicurezza.

Verifica completa: ricostruzione delle popolazioni e delle ricette canoniche, controllo di checkpoint, modello/caricabilità, history/LR/best epoch, provenienza scaler e partizioni, artefatti NPZ/metriche e baselines. Le predizioni sono validate attraverso ID, target, mask, quantili e score ricalcolati, non ri-generate a ogni replay. Gli hash rilevano modifiche degli artefatti; non certificano la verità dei dati a fronte di un avversario che riscriva il codice o tutti i registri. La metadata scan delle reservation può leggere metadati e istanziare il dataset train-family, non usa le loro etichette nelle metriche/ottimizzazione.

### Artefatti finali M0–M4

`campaign_summary.json` è prodotto solo a completamento non-debug; include run accettati, recipe, due famiglie/tre seed, raccomandazione interna e hash. `run_scores.csv` contiene tutte le ricette scientifiche; `finalist_seeds.csv` riassume media/std/range dei seed; `selection_metrics.csv`, `selection_area_stats.csv`, `selection_paired_bootstrap.csv` e `selection_comparison.csv` conservano diagnostiche per split, area, lead, indice, step e clima. Bootstrap appaiato sulle finaliste seed42 e baseline, non un test confermativo. Nessuna graduatoria automatica degli split ufficiali.

## 4. M5 opzionale

Dopo M4 e prima del freeze, soltanto se CNN-GRU-D è fra le finaliste e il gruppo decide di fare l'analisi climatica. `scripts/run_m5.py` controlla supporto fit Csa/Dfb (>=500 finestre, >=100 gruppi CSV, >=3 aree, presenza di entrambe le selection). Usa il checkpoint non calibrato del seed corrispondente; tre epoche, lr/wd .0001, encoder non congelato, budget uguale per fine_tuned/general_matched/from_scratch. Confronta seed42 nella classe con general e matched; avanza agli altri due seed solo se supera entrambi con miglioramento >=1% e nessun split peggiora >2%. Riporta anche scratch e popolazione other. Max 18 training aggiuntivi, max 4.482 step batch256 (8.937 batch128). L'output è separato dalla campagna M0–M4, non è un nuovo branch Git.

```bash
python -m scripts.run_m5 --campaign "$CAM" \
  --run-dir "${CAM}_m5" --execute-m5
```

Il runner rifiuta la non ammissibilità, non cambia la reservation e non promuove specialisti a endpoint ufficiali. Il fine-tuning riutilizza il modulo validato in A.5.1b. P.5.7 verifica sinteticamente supporto e design; l'intero M5 su dati reali resta da svolgere soltanto se approvato. Le selection sono già state usate per selezionare il parent; nessuna affermazione di valutazione indipendente.

## 5. Interfaccia P.5.6 e fase V

Solo dopo M4 verificato:

```bash
python -m scripts.run_campaign approval-template --run-dir "$CAM" \
  --out "${CAM}_approval.json"
```

Il file è `pending_group_review`, NON un'approvazione. Chiarire con i docenti MASE/CRPS, conteggi snapshot e formato hidden. I tre componenti del gruppo devono approvare realmente: registrare nominativi, data, motivazione, convenzioni confermate e endpoint designato (una finalista calibrata oppure Ridge history calibrata) prima di valorizzare `decision=approve_selection_freeze`. Non falsificare approvazioni o modificare la decisione dopo il test. La funzione `verify_completed_campaign` riproduce decisioni e tabelle; P.5.6 la invoca al freeze, rifiutando summary incompleti o debug. I comandi `freeze`, `calibrate`, `evaluate`, `predict-hidden` sono descritti in [P.5.6](p56_freeze.md). Valutazione ufficiale solo dopo doppio freeze e consenso esplicito; gli split ID/OOD non devono essere aperti per validare il runner. Hidden reale ancora da verificare.

## 6. Documentazione e limiti di questa release

[EDA](eda.md) raccoglie le 44 evidenze, script e riferimenti originali minimi in `scripts/eda/`. Conservare gli ZIP di riferimento fuori da Git. Nessun dato grezzo, output pesante o checkpoint incluso. Nessuna nuova dipendenza. Il candidato P.5.7 viene verificato con test sintetici CPU (compresa la campagna M0–M4 simulata), poi suite cumulativa e smoke MPS nel worktree reale. La campagna full-scale, i tempi, la calibrazione scientifica e l'evaluation reale rimangono da eseguire. Il piano conserva lo stato proposta in attesa di revisione del gruppo; approvare esplicitamente prima di M1. L'implementazione non sostituisce il giudizio scientifico, non produce di per sé risultati finali.

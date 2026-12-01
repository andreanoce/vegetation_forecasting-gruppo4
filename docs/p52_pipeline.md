# P.5.2 - Pipeline integrata per la revisione del gruppo

Candidata: nessun addestramento scientifico; verificare sul worktree effettivo.

## Flusso

`orchestrator.py` conserva `get_device`, `set_seed`, `verify_batch` per compatibilita' con Foundation e trainer. Delega a `Modelli/pipeline.py` (import lazy per evitare un ciclo). `pipeline`/`train` lanciano `Modelli.main` con il medesimo interprete, root, manifest, seed, scaler, batch, epochs e subset per i due modelli. Nessuna shell e MPS fallback disabilitato. Lo scaler e' riutilizzato o stimato una sola volta sul fit. Le due selection sono le uniche valutate; le reservation sono controllate in base ai metadati/provenienza, non consumate per calibrazione.

- `check`: verifica snapshot, scaler, partizioni e primo batch di fit/selection. `--split all` ora significa solo le popolazioni interne autorizzate. Non e' la verifica esaustiva storica della Foundation.
- `pipeline`/`train`: uno o entrambi i modelli, baseline di persistenza, checkpoint, predizioni e metriche. Default debug 128 finestre e una epoca; `--limit 0` richiede esplicito `--epochs` (non eseguire prima dell'accordo del gruppo). Ogni modello usa i suoi iperparametri architetturali predefiniti e LR/wd/dropout comuni 0.001/0.0001/0.1. Il trainer A.5.1 gestisce scheduler ed early stopping, non ancora la configurazione completa M0-M5.
- `eval`: solo selection_s/t ricostruite dal checkpoint, nessun fit o ricalcolo scaler. `predict`: solo custom esterno debug, senza metriche; restano i gate del runner P.5.1. Non e' ancora il percorso finale Hidden Test.
- `--dry-run`: comandi e percorsi attesi, nessun dato letto e nessun output scritto.

## Artefatti

```
runs/<sessione>/
  session.json
  scaler.json
  comparison.csv
  comparison_macro.csv
  cnn_grud/  # best.pt, history.json, scaler, manifest, reservation, 6 report NPZ/JSON/CSV
  tft/       # idem
```

Ogni run include `persistence_prob.json`, confronti individuali e grafici opzionali. L'orchestrator verifica gli hash, la history, gli ID ordinati, la provenienza dei report, i quantili e alcune metriche pooled (MAE, RMSE, WIS/CRPS approx., PICP, MPIW) ricalcolate da NPZ. Le baseline devono coincidere tra run prima di deduplicarle; non si uniscono i report se i target differiscono. `comparison_macro.csv` e' macro per indice, NON macro per area. Nessuna graduatoria automatica o interpretazione scientifica del pilot.

Un run fallito resta documentato, non viene sovrascritto e non produce una nuova tabella comune di successo. Una interruzione forzata del processo (SIGKILL, crash macchina) puo' lasciare lo stato running: non equivale a completato. Non c'e resume di optimizer/scheduler: usare una nuova sessione. I checkpoint P.5.1 hanno hash del codice diverso dopo la patch e non sono i checkpoint con cui testare il nuovo reload.

## Limiti e gate prima del merge

La suite sintetica e i test di applicazione non sostituiscono la prova con dati veri e CPU/MPS. Occorre controllare entrambi i modelli, gli output, il reload, README da clone/worktree pulito e le differenze dai branch originali. I dati e i checkpoint non vanno versionati. La calibrazione definitiva e gli split ufficiali sono bloccati; P.5.3-P.5.6 restano da realizzare per la campagna sperimentale, con accordo del gruppo. MASE = alias RelMAE, CRPS approx. = WIS con 3 quantili, convenzioni da confermare coi docenti. Nessuna promessa di equivalenza numerica fra backend diversi.

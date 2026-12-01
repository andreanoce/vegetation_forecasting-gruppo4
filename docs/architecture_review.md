# A.5.2.7 - Revisione critica delle architetture

**Data:** 1 dicembre 2026  
**Stato:** audit scientifico, proposte da congelare in A.5.2.8. Nessuna modifica al repository.

## Perimetro e fonti

- Foundation: `a6bb67b8a74b757e3d70bc18b24f5b5768e0434b`.
- Architetture originali: [modeling dbc403f6](https://github.com/andreanoce/vegetation_forecasting-gruppo4/tree/dbc403f663db2fedeb1c7a2fd973e4fad99339a1/Modelli).
- Nuovo contributo di Gabriele: [2ae36cb3, calibrazione per la coverage](https://github.com/andreanoce/vegetation_forecasting-gruppo4/commit/2ae36cb3e983a603193f5e44a09c63820df715df). Esaminato il diff, il main e il TFT. Nessuna esecuzione del nuovo branch.
- Pacchetti A5.1a e A5.1b: checksum SHA256 dei file interni verificati; esaminati applicatori, adapter, trainer, evaluator, advanced_protocol, calibration e finetune. Il worktree locale non e' stato ispezionato direttamente; le verifiche di integrazione precedenti sono documentate dai log del Mac.
- Evidenze A5.2.1--6: risultati gia' presentati e repliche Mac; per questa revisione riutilizzati in particolare `area_counts.csv`, `windows.csv.gz` di A5.2.1 e `metrics_overall.csv` di A5.2.6. Nessuna nuova valutazione ID/OOD/hidden, nessun addestramento neurale.

## Riconciliazione del nuovo commit modeling

Il nuovo commit risolve l'import mancante `Modelli.evaluation` trasferendo le funzioni in `src/Eval/evaluator.py`. `evaluate_with_loss` usa pinball normalizzata; la calibrazione usa un moltiplicatore per indice in scala raw, comune ai tre step, centrato sulla mediana. `np.quantile(score,.8)` con floor 1e-9 sulle semilarghezze, invece della statistica d'ordine ceil(.8*n) e dei controlli di degenerazione A5.1b. Entrambi sono calibratori empirici, non garanzie conformali. La modalita' originale `auto` usa la validation spaziale se presente, altrimenti quella temporale; nel secondo caso riutilizza il set di early stopping. Non e' corretto affermare che tutte le configurazioni originali riutilizzino il set di selection.

Preservare A5.1b (checkpoint derivato, provenienza, separazione esplicita, mediana identica, rifiuto di input invalidi). Riconoscere nel Decision Log la convergenza con il contributo di Gabriele. Non sostituire il trainer e il preprocessing comuni; non cherry-pick automatico del nuovo commit.

## Registro delle evidenze e conseguenze progettuali

| Evidenze | Risultato | Decisione proposta |
|---|---|---|
| EDA-01,02 | Finestre dipendenti, proxy geografici condivisi | Conservare split; metriche per area e bootstrap appaiato. Non deduplicare il benchmark; il proxy non certifica footprint identici. |
| EDA-03,08,13 | Dispersione dei target diversa e shift fra partizioni | Scaler fit-only per indice; riportare errori per indice, rapporti rispetto alla persistence e risultati per split. |
| EDA-04 | Covariate future perturbate con valori fisicamente anomali | Conservare input raw ammessi come riferimento; clipping/flag anomalie soltanto in ablation secondaria. Mai future_noise. |
| EDA-05,06,12,24,25 | Tre acquisizioni sincronizzate; gap e lead variabili | Conservare vista daily, delta e posizioni; testare GRU compact. Analisi per lead effettivo. |
| EDA-07,31,32,33,34,35,36,37 | Clima confuso con area; specialisti non robusti in aggregato | Modello generale obbligatorio; fine-tuning Csa/Dfb come ipotesi, con supporto effettivo e fallback unknown. |
| EDA-09 | Maschere coerenti | Preservare Data Contract e test. |
| EDA-10,11,15,16,17,22,39 | Persistenza forte, variazioni meno prevedibili, target correlati, trend lineare debole | Conservare residual forecasting, rappresentazione condivisa e output distinti per indice/quantile. Non dedurre superiorita' multi-task. |
| EDA-14,19 | Stagionalita' dipendente dalla composizione geografica e instabile nel probe temporale | Ablation blocco calendario intero; una sola armonica come eventuale controllo. |
| EDA-18,21,23,41 | Utilita' meteo eterogenea; nubi dipendenti dal protocollo | Ablation meteo futuro e nubi separata; mantenere VSN come candidato, non leggere pesi come causalita'. |
| EDA-20,38,43 | Pooled e macro-area possono divergere; sottocopertura geografica | Export con area/lead e statistiche appaiate. |
| EDA-26,27,28,29,30 | Missingness meteo a blocchi; gap/maschere non migliorano i probe lineari | Test meteo mask, sensor dropout e GRU-D no-decay. Non rimuovere a priori il decadimento. |
| EDA-40 | Ridge history competitiva puntualmente e probabilisticamente | Baseline statistica obbligatoria sul protocollo definitivo. |
| EDA-42,44 | Sottocopertura ai lead lunghi; quantili condizionati promettenti | Riportare PICP/MPIW/WIS per lead; estensione del calibratore opzionale, non obbligatoria. |

## Architetture

### CNN-GRU-D

`Modelli/cnn_grud.py`: MeteoCNN (due Conv1d causali k=5, RF=9 giorni, pesi condivisi history/future ma esecuzioni separate), GRUDEncoder, GRU decoder, gather sui tre target, tre teste per step con 9 output ciascuna. Circa 182898 parametri nel default, sulla base delle definizioni dei layer. A5.1a applica l'adapter e un riferimento residuale comune `last_clear_target_norm` e inizializza `gamma_x_w` a .01.

Preservare causalita', quantili ordinati e maschere VI. Prima ablation: gamma_x=gamma_h=1, stessa cella e input `[x_hat,mask,log1p(delta),embedding]`, in modo da isolare il decadimento. Il peso di decay non e' vincolato a rimanere positivo; registrare curve e range effettivi. I tre delta sono uguali nel fit, data la sincronizzazione delle acquisizioni, ma il contratto custom deve restare robusto. La CNN usa 18 covariate (anche nubi e calendario), non solo meteo. Confronto conv temporale vs proiezione pointwise utile dopo la prima fase; separare effetto receptive field da differenza di capacita'. Convoluzione con contesto condiviso attraverso il confine history/future: eventuale ablation, non correzione di leakage.

### TFT

`Modelli/tft.py`: TFT semplificato senza covariate statiche; embedding per variabile, VSN, LSTM packed encoder/decoder, attention causale, gating, teste per step. Circa 366996 parametri nel default. **Rettifica A5.2.4:** `TFT.forward` costruisce `vi_in` con VI, maschera osservata e `log1p(days_since_observed(m))`; anche TFT riceve esplicitamente le maschere VI. Non usa i decadimenti GRU-D. Entrambi i modelli ricevono meteo imputato, non le otto maschere meteorologiche esplicite, a causa di `adapt_daily_batch`. Le variabili selezionate sono 21 history e 18 future. `interp` conserva solo ultimo batch: per interpretazione aggregare per giorno valido, lead, area e seed; non interpretare attention/VSN come effetti causali. Prima ablation: rimuovere attention preservando LSTM, VSN e teste; VSN vs proiezione ordinaria solo se budget disponibile.

### Nuovo candidato: GRU compact

Proposta (non implementata): utilizzare `hist_clear_steps` (B,3,30) e `future_step_features` (B,3,35), GRU encoder/decoder hidden=64 e le stesse teste residuali monotone. Parametri teorici: encoder 18432 + decoder 19392 + teste 1836 = 39660, senza altri layer. Input future_step_features riassume meteo del relativo intervallo, condizioni al target, frazioni missing e gap; non introduce future VI o future_noise. Confronto daily/compact misura rappresentazione e capacita' insieme, non un effetto isolato di sampling. Nessuna quarta architettura complessa inizialmente. Testare causalita', padding/contratto, forward/backward CPU/MPS, checkpoint e predict.

## Modifiche necessarie prima della campagna

| Priorita' | Intervento | File/criterio di accettazione |
|---|---|---|
| P0 | Manifest fisso selection/calibration, indipendente dal seed del modello | `advanced_protocol.py`, `main.py`, `training.py`, `finetune.py`: hash identici su ogni seed; ricostruzione rigorosa; solo metadati per reservation. |
| P0 | Protocollo comune train/eval/predict e freeze dei run | P.5 orchestrator, configurazioni, versioni e hash; mai test ufficiali durante tuning; report e checkpoint univoci. Baseline caricabili in evaluation finale, non ricalibrate sul test. |
| P0 | Convenzioni metriche e formato hidden | Confermare con i docenti MASE/CRPS; conservare alias espliciti. WIS a un intervallo centrale = 2 mean pinball sui 3 quantili, non CRPS integrale. Hidden reale non disponibile. |
| P1 | Baseline Ridge history residuale (eventualmente anche meteo future) | `src/Eval` e CLI comune: stima coefficienti/trasformazioni sul fit, banca quantili su calibration disgiunta. Conservare persistence deterministica e probabilistica fit-only come riferimenti. |
| P1 | Metriche area/lead | `contracts.py`/evaluator: associare metadati agli ID, mai input identificativi al forward. Lead in giorni dall'ultima acquisizione; metriche per area, clima, step, indice; macro-area e cluster bootstrap appaiato. N/A per gruppi assenti. |
| P1 | Configurazioni di ablation tracciate nei checkpoint | Stessi dati, scaler, target, split e popolazione; flag feature e architettura; test senza future VI, causalita' e reload. Zeroing dopo normalizzazione per blocchi disabilitati oppure adapter esplicito, non rimuovere colonne silenziosamente. |
| P1 | Fine-tuning supporto e routing | `eligible_climates`, `finetune.py`: soglie dichiarate su fit e diversita' geografica; disponibilita' selection per classe; general fallback unknown/unsupported. Confronto a optimizer steps uguali; nessun confronto indipendente dal solo selection. |
| P2 | Calibrazione per lead o tail-specific | Conservare per-index scaling come riferimento; test successivo su gruppi sufficienti, fallback predefinito. Il residual quantile bank Ridge puo' cambiare la mediana: distinto da A5.1b. |
| P2 | Sensor dropout e maschere meteo | Training-only, configurazione tracciata; test cache, seed, eval senza augmentation. Separare effetto mask e augmentation. |

### Reservation: verifica aggiuntiva sui metadati A5.2.1

Il codice attuale usa `args.seed` sia per sampling/initialization sia per `reserve_calibration`. Cambiare seed del training cambia le aree di selection/calibration. Un confronto multi-seed non e' quindi omogeneo se non si fissa il manifest.

Con fraction=.25 e seed=42, applicando la stessa scelta `np.random.default_rng(42).choice(sorted(areas),ceil(.25*n),replace=False)` all'inventario completo A5.2.1:

| Partizione | Aree selection/calibration | Finestre selection/calibration |
|---|---:|---:|
| val_s | 6 / 2 | 3190 / 1019 |
| val_t | 47 / 16 | 10511 / 1993 |

Aree calibration spaziale: `29TPH` (Csb,342) e `34TDQ` (Dfb,677). Aree calibration temporale: `29TPE,29TQF,30TXS,31TGN,32TQP,32UNC,33TWE,33TXJ,33UXP,33UXQ,33VUE,33VXH,34SFF,34TCQ,34TET,34TFT`.

Csa: selection_s=727, selection_t=5241; calibration_s=0, calibration_t=911. Dfb: selection_s=0, selection_t=1790; calibration_s=677, calibration_t=193. Il fine-tuning integrato esige presenza della classe in entrambe le selection e rifiuterebbe Dfb con questa reservation. La validation spaziale comprende una sola area per ognuna delle otto classi presenti, quindi non e' possibile rappresentarle tutte in entrambe le porzioni. In A5.2.8 definire un criterio di reservation basato solo su metadati che mantenga supporto per gli esperimenti prioritari, o dichiarare esplicitamente l'assenza di una valutazione spaziale per Dfb. Non provare seed in base alle loss; congelare liste e impronte prima del training. Le validation interne sono gia' state descritte in A5.2.1; non chiamarle test completamente vergini. Nessun risultato numerico ID/OOD usato per la scelta.

## Ordine sperimentale proposto (da congelare in A5.2.8)

1. Baseline deterministic/empirical persistence, Ridge history (raw) e Ridge history quantile bank; Ridge meteo come confronto diagnostico economico. Riadattare allo split definitivo: non confrontare direttamente i valori EDA con le reti.
2. Screening delle tre architetture generali CNN-GRU-D, TFT semplificato, GRU compact. Budget massimo di epoche/aggiornamenti, seed e selection condivisi; registrare tempi, parametri, best epoch e risultati separati per split. Default originali come configurazioni di riferimento, non ottimali.
3. Ablation prioritarie: CNN-GRU-D no-decay; TFT no-attention; calendario e meteo futuro sul modello generale piu' promettente (selezionato su selection), con controllo nubi separato. Meteo masks, CNN pointwise, VSN e multi-task separati solo se budget/risultati giustificano. Nessuna esplosione del prodotto cartesiano degli iperparametri.
4. Repliche multi-seed e tuning contenuto dei candidati selezionati internamente. Proposta: early stopping pinball normalizzata con peso equo dei due split (evita dominio val_t); stabilire prima la metrica primaria di ranking e il criterio di tie-break. Riportare WIS raw, MAE, RMSE, WMAPE, RelMAE, PICP, MPIW e macro-area. Non selezionare solo sulla coverage.
5. Fine-tuning Csa/Dfb, se supportato, sul checkpoint generale non calibrato CNN-GRU-D, con le quattro varianti A5.1b e budget appaiato; valutare class/other e fallback general. Se congelamento, scratch non ha lo stesso numero di parametri allenabili: non confondere con un effetto puro del pretraining. Non utilizzare i fattori di calibration del genitore per un modello modificato.
6. Congelare architettura, configurazione, seed/checkpoint e schema di calibrazione prima di aprire gli split ufficiali. Calibration per modello congelato su aree riservate, non per selezionare hyperparameters. Confronto raw/calibrated predefinito; diagnosi selection non indipendente. P.5 e M devono produrre manifest, comandi e artefatti riproducibili; V e' la sola fase di evaluation ufficiale. Hidden reale e convenzioni dei docenti ancora da confermare.

## Chiusura

L'EDA supporta persistence/residual, informazione temporale, shared representation e benchmark statistico forte. Non prova che GRU-D, CNN, VSN, attention, climate specialization o mask input siano superiori. Le priorita' sopra sono proposte da trasformare in un piano a budget finito in A5.2.8. Nessun merge, push o modifica ai sorgenti.

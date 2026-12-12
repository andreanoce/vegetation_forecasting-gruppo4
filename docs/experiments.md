# Esperimenti e valutazione

**Forecasting Vegetation Health from Satellite Time Series · Gruppo 4**
Stato al 12 dicembre 2026: campagna e valutazione ufficiale completate; endpoint congelato `ensemble_calibrated`. Questa pagina documenta gli esperimenti, non autorizza una nuova campagna.

## 1. Regole comuni e piano

Si confrontano baseline statistiche e cinque architetture neurali (C/T/G/M/D). Le versioni storiche del piano e gli amendment A.1/A.2 sono nel [Decision Log](../decision_log.md). Il piano effettivamente congelato include l'ensemble equiponderato. Il [dataset](data.md) definisce le popolazioni: 40.408 fit, 5.491 selection, 5.520 calibration. Il filtro crop60 riguarda soltanto TRAIN. Scaler, regressioni e pesi neurali sono stimati sul fit; selection determina il ranking interno, calibration stima gli intervalli dopo il freeze. Gli ID sono appaiati per confronto; le finestre non sono indipendenti.

Configurazione comune: AdamW, lr iniziale 0.001 salvo variante 0.0005, weight decay 0.0001, dropout 0.1, clipping del gradiente a 1, float32, nessuna augmentation. Batch 256, validation batch 128, `num_workers=0`; seed di riferimento 42, repliche 43/44, subset diagnostici seed 2026. La campagna è stata eseguita su CUDA (Tesla T4), non sul backend MPS preferito nel piano originario.

Il checkpoint di ogni run è scelto tramite pinball loss normalizzata sulla selection; il confronto fra run usa WIS raw pooled sulla selection prima della calibrazione. Un'ablation è promuovibile per guadagno relativo almeno 1% con guardrail di peggioramento per split non superiore al 2% (ridondante nel caso della sola selection). Il tuning confronta riferimento, lr dimezzato e capacità ridotta. Per robustezza sono previste repliche e una fascia di equivalenza operativa dell'1% sullo score medio con guardrail del 2%, privilegiando parametri, tempo di training comparabile e infine ID lessicografico. Tali soglie non sono test statistici. Il seed di consegna 42 è fissato dal piano, non scelto a posteriori.

## 2. Campagna effettivamente eseguita

| Stage | Scopo | Run neurali | Epoche aggregate | Aggiornamenti |
|---|---|---:|---:|---:|
| M0 | Pilot, 2.048 fit / 512 selection | 5 | 5 | 40 |
| M1 | Confronto delle famiglie | 5 | 40 | 6.320 |
| M2 | Quattro rimozioni e InfoNCE | 5 | 40 | 6.320 |
| M3 | Tuning di C e G | 6 | 119 | 18.802 |
| M4 | Repliche delle finaliste | 4 | 80 | 12.640 |
| **M1–M4** | **Budget scientifico** | **20** | **279** | **44.082** |
| M5 | Fine-tuning climatico facoltativo | 0 | 0 | 0 |

Il pilot non determina il ranking; il pacchetto di analisi interna registra 26 tentativi verificati (25 run neurali incluso M0 e un run Ridge), senza retry. M1/M2 usano otto epoche fisse, M3/M4 massimo 20 con ReduceLROnPlateau (factor 0.5, patience 2), early stopping patience 5; G_H3 termina alla 19ª epoca. Non risultano training M5. Il budget programmato era 280 epoche/44.240 aggiornamenti escluso M0.

### M1: riferimenti

| ID | Modello | Parametri | MAE selection | WIS selection |
|---|---|---:|---:|---:|
| C | `cnn_grud` | 182,898 | 0.036859 | 0.024596 |
| G | `gru_compact` | 39,660 | 0.038657 | 0.025729 |
| M | `tsmixer` | 75,492 | 0.038795 | 0.026104 |
| T | `tft` | 366,996 | 0.040267 | 0.027104 |
| D | `tcn_delay` | 59,202 | 0.042647 | 0.028772 |

Persistence probabilistica WIS 0.035802; Ridge History OOF 0.032541. Tutte le cinque reti migliorano entrambe sulla selection. Le baseline puntuali non ricevono WIS. Il confronto daily/compact coinvolge rappresentazione, feature, capacità e architettura, non identifica l'effetto isolato del tipo di rete.

### M2: ablation e variante contrastiva

| Ricetta | Parent M1 | Intervento | WIS | Guadagno WIS relativo |
|---|---|---|---:|---:|
| A1 | C | `no_decay` | 0.024796 | −0,81% |
| A2 | T | `no_attention` | 0.026247 | +3,16% |
| A3 | C | `no_calendar` | 0.024042 | +2,25% |
| A4 | C | `no_future_weather` | 0.026127 | −6,23% |
| A5 | D | `contrastive_aux` | 0.027781 | +3,44% |

A3 e A4 sono appaiate al migliore riferimento M1 (CNN-GRU-D). Rimuovere il meteo futuro peggiora lo score ai tre step (3,75%, 5,51%, 8,43%) e in 25/28 aree della selection. A3 è promossa per C; G rimane senza ablation. A2 e A5 migliorano le rispettive famiglie, che non entrano in finale. Non sono disponibili test ufficiali di TCN-Delay/InfoNCE né un confronto scientifico `fixed_delays`: impossibile isolare il contributo dei ritardi apprendibili. Le ablation sono a seed singolo; nessuna prova causale o generalizzazione universale. Vedere [modelli](models.md#3-ablation-study).

### M3: tuning e configurazioni definitive

| Ricetta | Hidden | LR | Parametri | Epoche | WIS selection |
|---|---:|---:|---:|---:|---:|
| C_H1 | 128 | 0.001 | 182,898 | 20 | 0.023496 |
| C_H2 | 128 | 0.0005 | 182,898 | 20 | 0.023841 |
| C_H3 | 96 | 0.001 | 105,714 | 20 | 0.023386 |
| G_H1 | 64 | 0.001 | 39,660 | 20 | 0.024881 |
| G_H2 | 64 | 0.0005 | 39,660 | 20 | 0.025696 |
| G_H3 | 32 | 0.001 | 13,740 | 19 | 0.025772 |

Finaliste: C_H3 (`no_calendar`, hidden 96, channels 48, kernel 5, 105.714 parametri) e G_H1 (`none`, hidden 64, 39.660 parametri). C_H3 riduce i parametri del 42,20% rispetto a C_H1 e migliora la WIS dello 0,47%, ma il tempo di training passa da 1.115,55 a 1.120,47 s a pari epoche e aggiornamenti. Non è dimostrato un risparmio di tempo o latenza di inferenza.

### M4: robustezza a seed fissati

| Famiglia/configurazione | Seed 42 | Seed 43 | Seed 44 | Media WIS | SD campionaria |
|---|---:|---:|---:|---:|---:|
| C_H3 | 0.023386 | 0.023567 | 0.023388 | 0.023447 | 0.000104 |
| G_H1 | 0.024881 | 0.025009 | 0.025160 | 0.025017 | 0.000140 |

C mantiene il miglior ranking individuale nei tre seed (vantaggio medio 6,28% rispetto a G). Tre seed sulla stessa selection quantificano soltanto una variabilità limitata; non sono tre split indipendenti. I checkpoint congelati sono quelli seed 42, non una media multi-seed.

### Ensemble e freeze

L'ensemble usa i due finalisti seed 42 e media equiponderata dei quantili nella scala originale. Non richiede nuovi training e ha 145.374 parametri complessivi, con due forward. Sulla selection l'ensemble raw ottiene MAE 0.034650 e WIS 0.023033 (−1,51% rispetto a C_H3). Il vantaggio incrementale è contenuto; la preview deriva dalle predizioni M3, non dalla calibration o dai test. Il freeze designa `ensemble_calibrated` prima dell'evaluation ufficiale. Il record WIS riporta `approved_by: ["automatica"]`; i nominativi nell'approval del freeze documentano quanto registrato, non sono una verifica indipendente del consenso.

## 3. Calibrazione e metriche

I fattori empirici sono stimati sulle 5.520 finestre calibration dopo il freeze, per indice, su predizioni raw. Per ogni target dichiarato valido e finito, si calcola il minimo fattore non negativo che includerebbe il target nell'intervallo riscalato simmetricamente rispetto alle due semilarghezze originali. Se queste sono positive, la statistica d'ordine `ceil(0.8*n)` determina il fattore dell'indice; si moltiplicano le semilarghezze, senza cambiare la mediana o i pesi neurali. Per Ridge la banca dei residui riservata per step/VI sostituisce la banca OOF nell'endpoint calibrato: anche q50 può cambiare. Il supporto del calibratore non usa il filtro aggiuntivo `abs(target)<=1` delle metriche (R1-025); Ridge richiede anche anchor finita. La calibration empirica non offre garanzia conformale dimostrata con queste finestre dipendenti.

| Indice | Fattore ensemble | Target calibration |
|---|---:|---:|
| NDVI | 1.0579568148 | 16.560 |
| GNDVI | 1.0367516279 | 16.560 |
| EVI | 1.0789551735 | 16.560 |

Il coverage pooled raw è 78,01% sulla selection e 78,08% sulla calibration; dopo calibrazione circa 80% sulla calibration. Fuori campione resta sotto il nominale. L'ensemble si combina **prima** di applicare i fattori propri dell'ensemble. Non mediare le versioni calibrate individualmente.

### Convenzioni ufficiali e diagnostiche interne

Le metriche in scala VI originale escludono target mascherati, non finiti o con valore assoluto maggiore di 1 (estremi inclusi). Le predizioni non sono clippate. L'unità è un elemento (finestra, acquisizione, indice); ogni finestra contribuisce fino a nove elementi validi. Lo [script dei docenti](../src/evaluation/metrics.py) valuta per VI e split, con `target` NaN dove mascherato, anchor ultimo VI storico valido, quantili ordinati e q50 come previsione puntuale.

| Metrica | Definizione |
|---|---|
| MSE, RMSE, MAE | Errore quadratico medio, sua radice ed errore assoluto medio della mediana |
| WMAPE | Somma errori assoluti / somma valori assoluti dei target |
| MASE docente | MAE modello su tutti i target validi / MAE persistenza con anchor finita |
| Pinball | Media delle loss sui tre quantili e sugli elementi validi |
| CRPS docente | Due volte l'integrale trapezoidale della pinball fra 0.1 e 0.9, senza extrapolazione alle code |
| Coverage | Quota di target inclusi in q10–q90, estremi inclusi |
| Interval width | Media di q90 − q10 |
| Crossing rate | Quota di elementi con almeno una violazione dell'ordine quantilico |
| WIS (interna) | Due volte la media pinball sui tre quantili; ranking raw sulla selection |
| RelMAE (interna) | Rapporto MAE modello / persistenza sullo stesso supporto con anchor finita |
| Bias (interno) | Media di y − q50, positiva per sottostima |

Le metriche con supporto assente o denominatore nullo sono N/A. `*_std` nello script docente descrive la deviazione standard degli elementi, non l'incertezza della media; RMSE/WMAPE/MASE usano le trasformazioni previste dallo script. Le baseline point-only non ricevono metriche probabilistiche nel confronto scientifico. Pooled e macro (media aritmetica per VI/area) non sono intercambiabili. `greenearthnet.metrics.e32.v1` identifica le convenzioni; `greenearthnet.window_counts.v1` distingue popolazione, finestre valutate e target validi. I campi storici mantengono le proprie semantiche.

Le diagnostiche per lead usano `target_date - history_end = future_target_positions + 1` giorni, non necessariamente il tempo dall'ultima clear-sky; fasce 1–5, 6–10, 11–15, 16–20, 21–25, 26–30 e 31+ giorni. Il bootstrap appaiato usa 2.000 repliche di aree, seed 2026, stessi campioni per i due modelli, ricostruendo score pooled dalle somme e dai conteggi. Gli intervalli percentile 95% sono condizionati a predizioni e popolazione osservata; non misurano variabilità del training né garantiscono generalizzazione.

## 4. Valutazione ufficiale completata

Dopo il secondo freeze la sessione `official_attempt_001` valuta 12 endpoint sui tre split (36 combinazioni): Persistence puntuale/probabilistica (2), Ridge History puntuale/OOF/calibrata e Ridge Weather Future puntuale (4), due finaliste raw/calibrate (4), ensemble raw/calibrato (2). Nessun fine-tuning, ricalibrazione o nuova selezione sui test. Il test nascosto dei docenti è distinto e non disponibile.

| Metrica pooled, ensemble calibrato | ID | OOD-S | OOD-T |
|---|---:|---:|---:|
| Finestre | 3.336 | 25.576 | 6.511 |
| Target validi | 30.024 | 230.184 | 58.599 |
| MAE | 0.052943 | 0.068556 | 0.057351 |
| RMSE | 0.087021 | 0.113269 | 0.094777 |
| WIS | 0.035407 | 0.046064 | 0.038996 |
| CRPS docente | 0.031833 | 0.041349 | 0.034868 |
| Coverage raw → calibrated | 73,77 → 75,96% | 71,78 → 74,05% | 71,07 → 73,24% |
| Interval width calibrato | 0.149662 | 0.185033 | 0.150001 |
| MAE vs Persistence | −23,57% | −25,47% | −21,35% |
| MAE vs migliore baseline statistica per split | −16,00% | −16,44% | −13,01% |
| WIS vs Ridge History OOF | −19,99% | −22,96% | −16,71% |

La migliore baseline per MAE è Ridge History OOF in ID e OOD-T, Ridge Weather Future puntuale in OOD-S; confronto descrittivo, non scelta di endpoint dai test. La calibrazione neurale non cambia MAE/RMSE. Ridge calibrata peggiora MAE, WIS, CRPS e coverage fuori campione rispetto alla Ridge OOF: la calibrazione non è automaticamente utile.

### Risultati per indice richiesti dai docenti

Di seguito i valori dell'endpoint designato, tratti da `greenearth_analysis/teacher_per_index.csv` (WMAPE e coverage come frazioni; arrotondamento a cinque decimali). Per tutte le metriche e deviazioni standard, altri endpoint e supporti, conservare il CSV integrale nell'archivio analitico.

| Split | VI | n_items | MSE | RMSE | MAE | WMAPE | MASE | Pinball | CRPS | Coverage | Width | Crossing |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ID | NDVI | 10008 | 0.00850 | 0.09218 | 0.05838 | 0.12312 | 0.78654 | 0.01945 | 0.03501 | 0.76089 | 0.16532 | 0.00000 |
| ID | GNDVI | 10008 | 0.00624 | 0.07901 | 0.04591 | 0.09068 | 0.74958 | 0.01553 | 0.02782 | 0.74211 | 0.12406 | 0.00000 |
| ID | EVI | 10008 | 0.00798 | 0.08932 | 0.05454 | 0.15111 | 0.75383 | 0.01813 | 0.03267 | 0.77588 | 0.15960 | 0.00000 |
| OOD-S | NDVI | 76728 | 0.01333 | 0.11547 | 0.07317 | 0.14913 | 0.76755 | 0.02431 | 0.04380 | 0.74695 | 0.20230 | 0.00000 |
| OOD-S | GNDVI | 76728 | 0.01028 | 0.10137 | 0.05886 | 0.11586 | 0.72922 | 0.02001 | 0.03578 | 0.72403 | 0.14971 | 0.00000 |
| OOD-S | EVI | 76728 | 0.01488 | 0.12198 | 0.07364 | 0.18983 | 0.73697 | 0.02478 | 0.04446 | 0.75048 | 0.20309 | 0.00000 |
| OOD-T | NDVI | 19533 | 0.00973 | 0.09866 | 0.06240 | 0.13355 | 0.80900 | 0.02107 | 0.03776 | 0.72959 | 0.16420 | 0.00000 |
| OOD-T | GNDVI | 19533 | 0.00763 | 0.08734 | 0.05023 | 0.10012 | 0.77224 | 0.01734 | 0.03085 | 0.71924 | 0.12428 | 0.00000 |
| OOD-T | EVI | 19533 | 0.00959 | 0.09791 | 0.05942 | 0.16317 | 0.77594 | 0.02009 | 0.03599 | 0.74822 | 0.16153 | 0.00000 |

### Generalizzazione e limiti

- L'ensemble calibrato migliora WIS rispetto alla Ridge OOF in 79/80 aree ID, 50/50 OOD-S e 77/80 OOD-T e il vantaggio si conserva nella media macro-area; il bootstrap per area sul vantaggio WIS relativo rispetto a Ridge OOF restituisce intervalli 17,94–22,18%, 21,88–24,00%, 14,30–18,99%. Il vantaggio rispetto alla CNN calibrata è più piccolo (0,96%, 4,19%, 2,13%); in ID il relativo intervallo comprende zero. GRU Compact calibrata ha WIS leggermente migliore della CNN calibrata in OOD-S.
- L'ensemble calibrato migliora MAE e WIS rispetto a entrambi i finalisti calibrati in tutte le 27 combinazioni VI/acquisizione/split analizzate; ciò non implica superiorità in ogni singola area o finestra. GNDVI ha MAE minore ma coverage più basso: accuratezza puntuale e calibrazione sono distinte.
- La standardizzazione descrittiva della composizione per lead riduce il degrado MAE OOD-S rispetto a ID dal 29,49% al 23,67%, WIS dal 30,10% al 24,50%. Il degrado non scompare; non è una stima causale dell'effetto spaziale.
- Persistono dipendenza fra finestre e fra selection/calibration, single-seed ablation, differenze di rappresentazione daily/compact, impossibilità di isolare i ritardi apprendibili, vantaggio incrementale limitato sulla selection e undercoverage. OOD-S non ha etichette climatiche informative; mancano misure comparabili di latenza e memoria. La qualità e la comparabilità dei dataset ufficiali richiedono cautela: i conteggi divergono parzialmente dalla traccia e alcune chiavi temporali coincidono; gli audit non dimostrano corruzione. Vedere [dati](data.md).

## 5. Esecuzione e artefatti

### Riproduzione storica del training (non eseguire per la consegna)

La procedura seguente documenta la CLI del codice della campagna e non costituisce un ordine di riesecuzione. Per una riproduzione separata e autorizzata usare il commit del training, ambiente registrato, dati fidati, worktree pulito, nuove directory e autorizzazione esplicita. Non scrivere nei percorsi congelati. I template di approvazione devono rappresentare decisioni effettive; il codice della campagna registra automaticamente il gate WIS in assenza del record. L'eventuale verifica dell'inventario mediante `build_experiment_manifest --data ... --verify configs/split_manifest.json` non certifica i valori numerici degli NPZ.

```bash
# Dalla root, ambiente attivo; DATA autorizzato.
export GREENEARTHNET_DATA_DIR=/percorso/DATA
CAM="runs/campaign_$(date +%Y%m%d_%H%M%S)"
python -m src.scripts.campaign plan
python -m src.scripts.pipeline --mode check \
    --save-scaler runs/scaler_fit_only.json --batch-size 8
python -m src.scripts.campaign init --run-dir "$CAM" \
    --scaler-path runs/scaler_fit_only.json --device cuda --batch 256
python -m src.scripts.campaign run --run-dir "$CAM" --stage M0
python -m src.scripts.campaign verify --run-dir "$CAM"
# In una nuova campagna autorizzata, verificare ogni stage prima del successivo.
python -m src.scripts.campaign run --run-dir "$CAM" --stage M1 --execute-scientific
python -m src.scripts.campaign run --run-dir "$CAM" --stage M2 --execute-scientific
python -m src.scripts.campaign run --run-dir "$CAM" --stage M3 --execute-scientific
python -m src.scripts.campaign run --run-dir "$CAM" --stage M4 --execute-scientific
python -m src.scripts.campaign verify --run-dir "$CAM"
python -m src.scripts.campaign approval-template --run-dir "$CAM" \
    --out "${CAM}_approval.json"
```

Il runner accetta anche `wis-template` e `register-wis` con i record previsti; non sovrascrivere quello della campagna conclusa. L'approval del freeze include decisione, motivazione, convenzioni, nominativi e endpoint. Solo dopo un'approvazione effettiva di una nuova campagna si procede con `freeze` e `calibrate`, sostituendo le variabili SHA con i digest emessi dal runner:

```bash
python -m src.scripts.final_protocol freeze --approval "${CAM}_approval.json" \
    --run-dir "${CAM}_selection_freeze"
SELECTION="${CAM}_selection_freeze/selection.json"
SELECTION_SHA="DIGEST_SHA256_SELECTION"
python -m src.scripts.final_protocol check-selection --manifest "$SELECTION" --sha256 "$SELECTION_SHA"
python -m src.scripts.final_protocol calibrate --manifest "$SELECTION" --sha256 "$SELECTION_SHA" \
    --run-dir "${CAM}_final_freeze"
FINAL="${CAM}_final_freeze/final.json"
FINAL_SHA="DIGEST_SHA256_FINAL"
python -m src.scripts.final_protocol check-final --manifest "$FINAL" --sha256 "$FINAL_SHA"
# Solo nuova sessione esplicitamente autorizzata, dopo doppio freeze:
python -m src.scripts.final_protocol evaluate --manifest "$FINAL" \
    --sha256 "$FINAL_SHA" --execute-official
```

I tentativi sono conservati in `M*/<id>/attempt_NNN/run` con `attempt.json` ed `execution.log`. `status` non equivale a `verify`; recovery/retry è solo per guasti tecnici documentati, non per loss sfavorevole. Non rimuovere lock senza verificare processi e stato. Le istruzioni storiche estese, incluse recovery, smoke e M5, sono nella [revisione precedente](https://github.com/andreanoce/vegetation_forecasting-gruppo4/blob/0501026d600f526aa4d7ff213cd434d728a8c16d/docs/experiments.md). Non eseguire M5 ora: è fuori dalla campagna congelata.

### Valutazione di consegna senza training

Usare [README](../README.md#evaluation-del-modello-finale) e [architettura](architecture.md#3-evaluation-di-consegna): `python run_evaluation.py --checkpoint-dir ... --data-dir ... --model ensemble_calibrated --device auto --out ...` su dataset esterno etichettato e autorizzato, con i checkpoint seed 42 e JSON congelato. L'ingresso autonomo non ricostruisce le tabelle complete di V né può essere usato per ripeterla. Il Final Protocol offre anche `predict-hidden --manifest ... --sha256 ... --data-dir ... --run-dir ... --execute-hidden` (sola inferenza; `--trusted-npz` solo per dati object fidati). Il test annunciato dai docenti è invece etichettato. Non cambiare l'endpoint per adattarlo al runner.

### Provenienza e organizzazione degli artefatti

I seguenti nomi si riferiscono agli archivi locali già prodotti, non a file attualmente pubblicati su GitHub.

| Artefatto | Contenuto |
|---|---|
| `protocollo_20261212_092111/` | Campagna M0–M4, summary, configurazioni, log, scaler, freeze, checkpoint e calibrazione |
| `official_attempt_001/` | Sessione V completata; predizioni NPZ, report per VI/split e aggregati, diagnostiche e bootstrap |
| `GreenEarthNet_Analisi_Sperimentale_Definitiva` | Dossier HTML, CSV e script di audit già eseguiti, grafici, consolidamento finale |

Proposta subordinata all'autorizzazione: conservare gli archivi originali immutati fuori dal repository, o sotto `risultati_addestramento/` e `outputs/` localmente ignorati. Per la consegna usare la sola directory già esistente `checkpoints_finali/` (due membri raw, JSON, opzionali checkpoint calibrati); eventuali tabelle e grafici richiesti vanno selezionati dal pacchetto analitico, senza duplicare interi run e senza dati grezzi. Non modificare i manifest per renderli portabili. Usare output esterni al dataset e alla repository. La regola `.gitignore` fa eccezione per i `.pt` in `checkpoints_finali/`; il JSON e i CSV non sono generalmente ignorati. Controllare i file esplicitamente, non usare `git add .`.

## 6. Riproducibilità e consegna

| Identità congelata | Valore |
|---|---|
| Commit training | `bd3f20db9220f4e8934e0d1601a63f20e9876c6c` |
| SHA-256 codice | `ef16b9ae5ecbff572f654f507a0c902b4bf938ff276da331a23869bf99cc563b` |
| SHA-256 piano | `641fdcf870dd6aa7185c08c1eb7d36915320c55a30562097427270126819fd27` |
| SHA-256 split manifest | `078058e83e98764621dd46de8d934e45454dbd5f476d762b673354c07de25a65` |
| SHA-256 selection.json | `33d5b9674d8a0d708743f343ff6b84805f3b745dcae2c382d87ff08a294cbebf` |
| SHA-256 final.json | `8e9ff415468326d588cbe153872c50b3edbe9cfc0c67f39982f6ac01ba85299e` |
| SHA-256 session.json (V) | `62534182def8fc66d67b8452c6e7837726e605deb925c3912082861f6039d898` |

Il piano JSON mantiene il campo storico `status` di proposta: il completamento si attesta dai manifest e dagli output, non riscrivendo il piano. I digest sono quelli dei file congelati, non delle revisioni documentali successive. Runtime registrato: Colab/Linux x86_64, Python 3.13.18, PyTorch 2.14.1+cu130, NumPy 2.4.6, CUDA 13.0, cuDNN 92900, Tesla T4. Le versioni non coincidono integralmente con i pin del repository (es. torch 2.15.0 e numpy 2.5.5). Non si garantiscono equivalenza bitwise tra backend o nuova installazione su tutte le piattaforme. R.4 (7 dicembre) attestava 222 test e 65 sottotest sintetici CPU, e forward/backward e ripetizioni sintetiche CPU/MPS; non era la campagna reale e non è un nuovo test del main.

Il verificatore offline `python -m src.scripts.verify_official_evaluation --manifest "$FINAL" --sha256 "$FINAL_SHA" --run-dir "$OFFICIAL_ATTEMPT" --session-sha256 "$OFFICIAL_SESSION_SHA"` ricostruisce report dagli artefatti senza training. La verifica del protocollo può dipendere da identità, configurazione e percorsi originari: non assumere che gli archivi trasferiti o il codice rifattorizzato siano compatibili. Il pacchetto analitico ha già riconciliato predizioni, metriche, manifest e supporti; nessun nuovo run è necessario per questa revisione. Lo script docente è preservato in [metrics.py](../src/evaluation/metrics.py).

Restano da verificare dopo il refactoring: installazione/CLI nel commit di consegna, caricamento dei file congelati e applicazione dei fattori senza doppia calibrazione, output per VI/split su fixture sintetica etichettata, procedura e formato di consegna indicati dai docenti. Il test nascosto non è disponibile; non sono attestati risultati su di esso né rispetto al modello di riferimento dei docenti. La pubblicazione è sospesa; non introdurre nuove decisioni di selezione.

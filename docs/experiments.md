# Esperimenti e valutazione

**Forecasting Vegetation Health from Satellite Time Series · Gruppo 4**

Il piano corrente confronta baseline statistiche e cinque architetture neurali (C/T/G/M/D) sugli stessi dati, con un budget predefinito. TCN-Delay (D) è stata aggiunta al piano con l'amendment A.1 (8 dicembre 2026), prima di qualsiasi training scientifico. L'ammissione definitiva delle famiglie e l'eventuale M5 richiedono una decisione collegiale. Selezione, calibrazione e valutazione ufficiale sono operazioni separate. Il codice e i controlli sono stati validati, ma la campagna scientifica completa non è ancora stata eseguita: nessun modello vincitore o risultato ufficiale è disponibile.

## 1. Regole comuni

Il [dataset e preprocessing](data.md) definisce le popolazioni, dalle 31 aree crop ≥ 60% indicate dai docenti: 40.408 finestre fit, 5.491 di selection e 5.520 di calibration (validation temporale di circa il 20% delle finestre, divisa a metà). Lo scaler è fit-only e comune. Il manifest delle partizioni e il piano sono versionati in [`configs/`](../configs/). Il seed dei sottoinsiemi diagnostici (2026) è indipendente dai seed dei modelli (42, 43, 44). Tutti i confronti sono appaiati per ID, target e maschere.

Configurazione comune: AdamW, learning rate 0.001, weight decay 0.0001, dropout 0.1, gradient clipping 1, float32, nessuna augmentation. Il batch preferito è 256 (128 se il pilot richiede meno memoria), validation batch 128, `num_workers=0`. Il backend è lo stesso per tutte le ricette della campagna; non cambiarlo a metà. Il piano non va adattato dopo aver osservato i risultati ufficiali.

## 2. Campagna di training

Il runner di campagna riconosce M0-M4; M5 ha una procedura dedicata. Queste sigle non sono le milestone di sviluppo.

| Stage | Scopo | Training neurali | Epoche max per training |
|---|---|---:|---:|
| `M0` | Pilot di funzionamento e costo, su 2.048 finestre fit | 5 | 1 |
| `M1` | Confronto delle cinque famiglie di riferimento | 5 | 8 |
| `M2` | Quattro ablation e la variante `contrastive_aux` di TCN-Delay | 5 | 8 |
| `M3` | Tuning di due famiglie, tre ricette per famiglia | 6 | 20 |
| `M4` | Repliche delle due finaliste con seed 43 e 44 | 4 | 20 |
| `M5` | Fine-tuning climatico opzionale e separato | fino a 18 | 3 |

Il pilot usa 512 finestre della sola selection `train_val`, non produce un ranking. I cinque riferimenti sono C=CNN-GRU-D, T=TFT, G=GRU Compact, M=TSMixer, D=TCN-Delay. Il runner M0-M4 non esegue M5; M5 ha un ingresso dedicato. M1 comprende anche Ridge full-fit e OOF; le baseline di persistenza vengono esportate nelle ricette M3. M1 e M2 usano otto epoche fisse, senza scheduler né early stopping, pur conservando il checkpoint con migliore loss interna. M3 e M4 usano al massimo 20 epoche, ReduceLROnPlateau (factor 0.5, patience 2) ed early stopping (patience 5). Budget massimo M1–M4: 20 training, 280 epoche aggregate e 44.240 aggiornamenti con batch 256 (88.480 con batch 128), pari a 280 x ceil(40.408 / batch). Pilot, baseline e retry tecnici non rientrano nel cap neurale.

### Criterio di scelta

Per selezionare il checkpoint all'interno di un training si usa la pinball loss normalizzata sulla selection. Oggi `INTERNAL=(train_val,)`: i riferimenti storici alle due validation spaziale e temporale non si applicano; riduzione equa e pooled fra split coincidono con una sola selection. Per confrontare modelli si usa la WIS in scala originale sulla selection, prima della calibrazione:

$$S=\mathrm{WIS}_{selection}.$$

Il minor valore è preferibile. La distinzione fra loss di checkpoint e score di confronto è intenzionale.

- **Ablation:** confrontare le cinque ricette con i rispettivi riferimenti; calendario e meteo futuro sono rimossi sullo stesso migliore riferimento M1. La ricetta A5 (`contrastive_aux`) aggiunge invece un termine alla loss di TCN-Delay e si confronta con il riferimento D di M1 (vedi [Modelli](models.md#3-ablation-study)); se è promossa, nel report la versione con λ=0 diventa l'ablation del modello finale. Promuovere un'ablation soltanto se migliora S almeno dell'1% e rispetta il guardrail del 2% sullo score per split. Nel protocollo corrente la sola selection rende quel guardrail ridondante rispetto al guadagno richiesto. Una sola ricetta per famiglia; scegliere le due famiglie migliori, senza combinare ablation.
- **Tuning:** per ogni famiglia promossa, confrontare la configurazione selezionata con lr 0.001, la stessa con lr 0.0005 e la versione a capacità ridotta con lr 0.001 (CNN hidden 96, channels 48; TFT hidden 48; GRU Compact hidden 32; TSMixer hidden 32, 3 blocchi, ff_dim 64; TCN-Delay hidden 32, ff_dim 64). Conservare l'ablation promossa. Scegliere la configurazione con minore S, seed 42.
- **Robustezza:** ripetere le due configurazioni con seed 43 e 44. Confrontare media, deviazione standard, range e score per split dei tre seed. Entro l'1% dal miglior medio e senza peggioramento per split superiore al 2%, preferire meno parametri addestrabili, poi minor tempo medio di training sullo stesso backend e infine ID lessicografico. Le soglie sono regole operative, non test statistici.

Le statistiche multi-seed non sono il risultato del checkpoint finale: il seed 42 è fissato come riferimento. Se Ridge risulta superiore, va riportato esplicitamente; il gruppo può designarla come endpoint probabilistico di consegna. L'interpretazione considera anche errori per indice, area e orizzonte. Non è prevista una selezione automatica dai risultati del test.

### Fine-tuning climatico opzionale

Dopo M4 e prima del freeze, soltanto se CNN-GRU-D è fra le finaliste e il gruppo decide di approfondire Csa e Dfb. Ciascuna classe deve avere almeno 500 finestre, 100 gruppi CSV e tre aree fit, oltre a presenza nella selection. Lo stesso checkpoint generale non calibrato, scaler e seed sono utilizzati per i confronti: general, fine-tuned, general matched su un subset di pari numerosità del fit (classe inclusa), from scratch sulla classe. I tre aggiornamenti usano tre epoche, lr e wd 0.0001, senza congelare encoder o CNN e con lo stesso numero di step. Il budget cumulativo di pretraining non è uguale allo scratch.

Riportare class e complemento; passare da seed 42 a 43/44 solo se il fine-tuning migliora sia general sia matched almeno dell'1%. Massimo 18 training aggiuntivi, 54 epoche e 2.133 step batch 256 (4.239 batch 128). Nessun routing specialistico automatico, né riutilizzo dei fattori di calibrazione del parent. La selection è già stata usata per il modello generale: l'analisi non è indipendente.

## 3. Metriche

Tutte le metriche di valutazione utilizzano target validi e predizioni in scala originale. L'unità è un elemento (finestra, acquisizione, indice); ogni finestra contiene fino a nove elementi validi. La loss pinball misura la qualità delle previsioni quantiliche.

| Metrica | Definizione e interpretazione |
|---|---|
| MAE, RMSE | Errore assoluto medio e radice dell'errore quadratico medio sulla mediana q50 |
| WMAPE | Somma degli errori assoluti divisa per somma dei valori assoluti dei target |
| RelMAE | Rapporto tra MAE del modello e MAE della persistenza sugli stessi elementi con riferimento storico finito |
| Pinball | Media delle loss sui quantili 0.1, 0.5, 0.9 |
| WIS | Due volte la pinball media dei tre quantili 0.1, 0.5 e 0.9; criterio interno di ranking. Supporto raw candidato, soggetto a ratifica collegiale. |
| MASE (docenti) | MAE del modello sul supporto valido divisa per MAE della persistenza sul supporto finito disponibile. |
| CRPS (docenti) | Due volte l'integrale trapezoidale della pinball loss sui quantili disponibili, senza extrapolazione alle code. |
| PICP | Frazione dei target compresi fra q10 e q90, estremi inclusi |
| MPIW | Ampiezza media dell'intervallo q90 − q10 |
| Lower/upper miss | Frequenza dei target sotto q10 o sopra q90 |
| Quantile coverage | Frequenza empirica di y ≤ q per ciascun quantile |
| Bias | Media di y − q50, positiva in caso di sottostima |
| Crossing rate | Quota di elementi con almeno una violazione dell'ordine dei quantili |

Le metriche con denominatore nullo o supporto assente sono N/A.
Le convenzioni correnti sono implementate nello schema
`greenearthnet.metrics.e32.v1`, sulla base dello script
`metrics.py` dei docenti e dell'intervento E.3.

La valutazione avviene in unità VI raw per coppia
finestra-step, per VI e split. Il supporto esclude target
mascherati, non finiti o con valore assoluto superiore a 1.
Gli estremi -1 e +1 sono inclusi; le predizioni non vengono
clippate. I controlli strutturali del Data Contract restano
obbligatori, inclusa la finitezza dei target dichiarati validi.

- `mase`: definizione dello script docente. Il numeratore
  usa tutti i target validi; il denominatore usa gli errori
  della persistenza per cui l'anchor è disponibile.
- `relmae_persistence`: errore relativo rispetto alla
  persistenza calcolato sul supporto comune, distinto da MASE.
- `crps`: approssimazione trapezoidale del CRPS secondo
  lo script docente, distinta dalla WIS.
- `wis`: metrica interna di ranking a tre quantili.
  L'applicazione della soglia raw anche alla WIS è candidata
  e richiede ratifica collegiale prima della campagna.
- `coverage` e `interval_width`: convenzioni dei docenti;
  `picp`, `mpiw` e le altre diagnostiche interne mantengono
  le rispettive definizioni implementate.
- `n_items` e `n_valid`: conteggi dei target effettivamente valutati; `n_mase_valid`: supporto della persistenza.
- `greenearthnet.window_counts.v1`: `n_windows_population` conta le finestre della popolazione/slice; `n_windows_evaluated` conta quelle con almeno un target ammesso dal supporto. Per macro e aggregati le finestre sono contate come unione, non sommando più indici. `n_windows` mantiene il significato storico (popolazione nel report denso, finestre valutate nelle tabelle avanzate). Le proiezioni congelate del protocollo mantengono il proprio schema.

Le aggregazioni macro e i breakdown sono diagnostiche interne
e non sostituiscono le metriche pooled per VI e split.
I modelli point-only sono valutati internamente con Q=1,
senza attribuire loro WIS, CRPS, coverage, interval width
o crossing probabilistici.

Gli artefatti legacy conservano le precedenti convenzioni:
in particolare, i vecchi campi `mase`, `crps` e
`crps_quantile_approx` non hanno necessariamente la stessa
semantica dei campi correnti. Rimangono verificabili
esclusivamente in lettura e non possono alimentare una
nuova campagna incompatibile o autorizzare un nuovo freeze.

Le voci `MASE definition` e `CRPS definition` in
`configs/experiment_plan.json` appartengono alle
`open_questions` del piano storico. Il JSON è preservato
byte per byte, incluso il suo hash vincolante.
La risposta tecnica a tali questioni è documentata qui
e nel Decision Log; non si modifica il piano scientifico,
né si anticipa l'approvazione collegiale.

### Aggregazione e generalizzazione

Le metriche pooled pesano ogni elemento valido allo stesso modo. Macro-index e macro-area sono medie aritmetiche delle metriche definite dei singoli indici e delle singole aree, rispettivamente (anche RMSE è mediata per gruppo, non ricalcolata da un MSE macro). Si esportano supporti e numero di gruppi definiti. Sono disponibili breakdown per indice, step, clima, area e lead effettivo in giorni. Il lead usato nelle tabelle avanzate e nelle feature Ridge è `target_date - history_end = future_target_positions + 1` giorni; fasce inclusive 1–5, 6–10, 11–15, 16–20, 21–25, 26–30 e 31+ giorni. Non coincide necessariamente con il tempo dall'ultima acquisizione clear-sky: quest'ultimo aggiunge i giorni trascorsi tra l'acquisizione e la fine della history (vedere [Data Contract](data.md)). Il lead del report non viene ridefinito in R.5.

Il bootstrap appaiato campiona con rimpiazzo le aree osservate nello stesso split, 2.000 repliche, seed 2026. Si ricalcolano gli score pooled dalle somme e dai conteggi delle aree campionate, usando la stessa estrazione per entrambi i modelli. Il miglioramento è score del riferimento meno score del modello (relativo in percentuale sul riferimento). Gli intervalli percentile 2.5/97.5% descrivono l'incertezza condizionata alle predizioni e alla popolazione osservata; non misurano la variabilità del training. Con una sola area non si produce un intervallo, sotto dieci aree si segnala fragilità. Non sono test di significatività o garanzie di generalizzazione.

## 4. Calibrazione e valutazione finale

Dopo la campagna interna verificata e l'approvazione del gruppo, un **freeze della selezione** fissa due finaliste neurali (checkpoint seed 42), baseline, scaler, configurazioni, hash delle evidenze e modello designato per la consegna. Nessuna scelta di modello usa la calibration o gli split ufficiali.

La **calibrazione** userà soltanto le 5.520 finestre riservate dal manifest E.1, dopo il freeze della selezione. Per le reti, in scala originale, si stima un fattore empirico per indice con la statistica d'ordine `ceil(0.8*n)`, correggendo entrambe le semilarghezze rispetto alla mediana. Mediana e pesi neurali rimangono invariati. Per Ridge History si costruisce una nuova banca dei quantili residuali per step/indice sulle reservation, senza ristimare i coefficienti; la mediana può cambiare. La banca OOF originale resta conservata. Nessuna garanzia conformale sulle aree nuove.

**Supporti distinti (R1-025).** In E.3 si è scelto di preservare il fit dei calibratori: `target_valid` e target raw finito (per Ridge anche anchor finita); per le reti le semilarghezze devono essere strettamente positive sui target usati. La soglia `abs(target_raw) <= 1` NON filtra la stima dei fattori o della banca residuale riservata. Le metriche correnti, invece, usano il supporto raw E.3.2 con la soglia inclusiva; WIS usa questa popolazione candidata in attesa di ratifica. Un target dichiarato valido ma fuori intervallo può quindi contribuire al calibratore ma non alle metriche. Questa differenza intenzionale non viene sanata modificando i dati o il metodo. Il nominale 80% è un obiettivo empirico sulla reservation, non una garanzia sulla popolazione valutata, né una prova di indipendenza selection/calibration. La decisione di cambiare il supporto, se necessaria, richiede approvazione scientifica versionata.

Sorgenti: [calibratore neurale](../src/modeling/calibration.py), [banca residuale e gate](../src/protocol/final_protocol.py), [workflow](../src/protocol/final_workflow.py), [schema metriche](../src/evaluation/report_schema.py).

Il **freeze finale** registra checkpoint derivati, fattori, banche residuali, artefatti, schema e hash. Soltanto dopo il secondo freeze è consentita la valutazione sui tre split ufficiali. Gli endpoint sono fissati prima della calibrazione:

| Endpoint | Numero |
|---|---:|
| Persistence puntuale e probabilistica fit-only | 2 |
| Ridge History puntuale, OOF e calibrata | 3 |
| Ridge Weather Future puntuale | 1 |
| Due finaliste neurali, raw e calibrate | 4 |
| **Totale** | **10** |

Sono 30 combinazioni endpoint/split. Nessun tuning o cambio di endpoint dopo aver letto ID/OOD. L'eventuale inferenza Hidden usa solo l'endpoint designato; esporta `sample_ids` e `y_pred` raw `(B,3,3,3)` senza metriche. Il formato di consegna effettivo e i conteggi dello snapshot restano da confermare con i docenti. MASE e CRPS seguono le convenzioni implementate in E.3 sulla base dello script docente. La popolazione WIS candidata richiede ratifica collegiale prima di M1. Rimangono obbligatorie le approvazioni esplicite del doppio freeze. Eventuali modifiche al protocollo richiedono un aggiornamento versionato prima dell'accesso ai test.

Le verifiche di integrità e le approvazioni nominali sono controlli di processo, non firme crittografiche né una sandbox. Gli hash rilevano modifiche accidentali, non impediscono la riscrittura deliberata di file, codice e digest.

## 5. Esecuzione

L'esperimento libero e l'orchestratore producono risultati esplorativi su fit e selection. I checkpoint scientifici provengono dalle ricette registrate nella campagna. Il diagnostico degli split ufficiali censisce i file e legge i JSON. L'accesso supervisionato agli split ufficiali passa dal Final Protocol dopo il doppio freeze.

I comandi seguenti sono istruzioni per fasi future, non autorizzazioni ad avviarle ora. Seguire l'installazione e il quick start sintetico del [README](../README.md). La campagna non-debug e il freeze richiedono un worktree committato e pulito; conservare ambiente, identità e scaler. Non usare il candidato dirty R.4/R.5 per una campagna non-debug. Gli output devono essere in directory nuove, fuori dal dataset. `--smoke` usa dati reali su 128 finestre fit, 32 selection, una sola epoca e batch 8; non è la suite sintetica, né il pilot scientifico, e non può autorizzare il freeze.

### Check autorizzato dei dati e smoke diagnostico

Prima del training reale occorrono lo snapshot autorizzato e la verifica numerica prevista (inventario dei file e digest da fonte fidata, supporto fit atteso). Anche tale verifica richiede autorizzazione alla lettura numerica. Il manifest si può verificare dai soli metadati del train autorizzato. Non sovrascrivere quello vincolante:

```bash
python -m src.scripts.build_experiment_manifest --data "$GREENEARTHNET_DATA_DIR" \
    --verify configs/split_manifest.json
```

Solo dopo autorizzazione alla lettura numerica, preparare lo scaler fit-only e controllare il primo batch di fit e selection, senza forward neurale né metriche sulla calibration:

```bash
python -m src.scripts.pipeline --mode check \
    --save-scaler runs/scaler_fit_only.json --batch-size 8
```

Se lo scaler esiste già usare `--scaler-path` al posto di `--save-scaler`. L'eventuale smoke reale (cinque reti + Ridge) è separato:

```bash
SMOKE="runs/smoke_$(date +%Y%m%d_%H%M%S)"
python -m src.scripts.campaign init --run-dir "$SMOKE" \
    --scaler-path runs/scaler_fit_only.json --device mps --batch 8 --smoke
python -m src.scripts.campaign run --run-dir "$SMOKE" --stage M0
python -m src.scripts.campaign verify --run-dir "$SMOKE"
```

Non utilizzare questi risultati per una scelta scientifica o il freeze. `--device mps` richiede MPS disponibile; CPU è un'alternativa per il collaudo, CUDA non ancora attestata. Il dataset reale non fa parte delle prove sintetiche di R.4.

### Campagna completa

Solo dopo accordo del gruppo sul piano, autorizzazione all'accesso numerico e rilascio del candidato scientifico pulito, da root con l'ambiente attivo. L'esempio usa MPS; scegliere CPU o CUDA se necessario, mantenendo lo stesso backend per tutte le ricette.

```bash
CAM="runs/campaign_$(date +%Y%m%d_%H%M%S)"
python -m src.scripts.campaign plan
python -m src.scripts.campaign init --run-dir "$CAM" \
    --scaler-path runs/scaler_fit_only.json --device mps --batch 256
python -m src.scripts.campaign run --run-dir "$CAM" --stage M0
python -m src.scripts.campaign verify --run-dir "$CAM"
```

Il pilot misura throughput e stabilità, non accuratezza conclusiva. In caso di memoria insufficiente, inizializzare una nuova campagna con batch 128 e ripetere il pilot prima di M1; conservare i log. Non stimare il costo full-scale dai micro-smoke. Il picco di memoria non è rilevato in modo portabile (N/A).

Prima di M1 serve la ratifica collegiale del supporto WIS. La bozza è legata all'identità della campagna e contiene le convenzioni da esaminare.

```bash
WIS="${CAM}_wis.json"
python -m src.scripts.campaign wis-template --run-dir "$CAM" --out "$WIS"
```

Dopo la decisione collegiale, registrare i tre nominativi, la data e la motivazione in `approved_by`, `approved_on` e `wis_reason`. Impostare `decision` a `ratify_wis_support` e `wis_support_ratified` a `true` solo se il gruppo ha ratificato le convenzioni indicate. Se decide di modificare il supporto, serve un aggiornamento versionato del protocollo prima della campagna.

```bash
python -m src.scripts.campaign register-wis --run-dir "$CAM" --ratification "$WIS"
```

Eseguire gli stage seguenti uno alla volta dopo aver esaminato il risultato del precedente.

```bash
python -m src.scripts.campaign run --run-dir "$CAM" --stage M1 --execute-scientific
python -m src.scripts.campaign run --run-dir "$CAM" --stage M2 --execute-scientific
python -m src.scripts.campaign run --run-dir "$CAM" --stage M3 --execute-scientific
python -m src.scripts.campaign run --run-dir "$CAM" --stage M4 --execute-scientific
python -m src.scripts.campaign verify --run-dir "$CAM"
```

Se il gruppo approva la specializzazione opzionale, eseguirla dopo M4 e prima di avviare il freeze. Il freeze verifica l'evidenza del completamento di M5 quando M5 è stato registrato per la campagna.

```bash
python -m src.scripts.run_m5 --campaign "$CAM" \
    --run-dir "${CAM}_m5" --execute-m5
```

Ogni tentativo è conservato in `M*/<id>/attempt_NNN/run`, con `attempt.json` ed `execution.log`. `status` indica soltanto quali registri esistono; `verify` ne verifica l'integrità e riproduce le decisioni. In caso di guasto tecnico documentato, usare `--retry-reason 'motivo reale'` sullo stesso stage; niente retry motivati dalla loss, overwrite o resume a metà epoca. Un lock persistente dopo una terminazione anomala richiede il controllo di processi e registri, senza promuovere tentativi incompleti. Conservare percorsi, ambiente e codice della sessione: la migrazione della campagna fra macchine non è implementata.

### Freeze, calibrazione ed evaluation

Solo dopo M4 verificato (e M5, se approvato):

```bash
python -m src.scripts.campaign approval-template --run-dir "$CAM" \
    --out "${CAM}_approval.json"
```

Il template è `pending_group_review`, non costituisce un'approvazione. I tre componenti devono registrare realmente nominativi, data, motivazione, convenzioni confermate e endpoint designato (una finalista calibrata o Ridge History calibrata), prima di valorizzare `decision=approve_selection_freeze`. Il codice verifica il summary completo, le ricette e gli artefatti.

```bash
python -m src.scripts.final_protocol freeze --approval "${CAM}_approval.json" \
    --run-dir "${CAM}_selection_freeze"
```

Conservare il digest SHA256 emesso dal comando di freeze e sostituire i segnaposto nelle variabili sottostanti con i digest effettivi. La calibrazione crea nuovi artefatti senza modificare i parent.

```bash
SELECTION="${CAM}_selection_freeze/selection.json"
SELECTION_SHA="DIGEST_SHA256_SELECTION"
python -m src.scripts.final_protocol check-selection --manifest "$SELECTION" --sha256 "$SELECTION_SHA"
python -m src.scripts.final_protocol calibrate --manifest "$SELECTION" --sha256 "$SELECTION_SHA" \
    --run-dir "${CAM}_final_freeze"
FINAL="${CAM}_final_freeze/final.json"
FINAL_SHA="DIGEST_SHA256_FINAL"
python -m src.scripts.final_protocol check-final --manifest "$FINAL" --sha256 "$FINAL_SHA"
```

Soltanto dopo accordo esplicito per aprire i test ufficiali:

```bash
python -m src.scripts.final_protocol evaluate --manifest "$FINAL" \
    --sha256 "$FINAL_SHA" --execute-official
```

Quando disponibile l'Hidden Test, dopo verifica del formato con i docenti:

```bash
python -m src.scripts.final_protocol predict-hidden --manifest "$FINAL" \
    --sha256 "$FINAL_SHA" --data-dir /percorso/hidden_test \
    --run-dir "${CAM}_hidden" --execute-hidden
```

Gli ingressi legacy di calibrazione diretta/evaluation non aggirano il Final Protocol; l'ingresso del Final Protocol è `python -m src.scripts.final_protocol`. Il nuovo runner impedisce freeze di checkpoint debug e accessi ufficiali prima dei controlli. Un fallimento della calibrazione o della valutazione richiede revisione tecnica documentata; nessun retry dopo una campagna ufficiale completata.

### Verifica degli output e recovery tecnico

Dopo un'evaluation autorizzata, il verificatore ricostruisce le tabelle e gli intervalli dai file esportati nella sessione ufficiale. Usa le due copie congelate e gli artefatti della sessione. L'opzione `--session-sha256` consente di confrontare la sessione con un'impronta registrata indipendentemente.

```bash
python -m src.scripts.verify_official_evaluation --manifest "$FINAL" \
    --sha256 "$FINAL_SHA" --run-dir "$OFFICIAL_ATTEMPT" \
    --session-sha256 "$OFFICIAL_SESSION_SHA"
```

Per una sessione interna già autorizzata, `python -m src.scripts.campaign verify --run-dir "$CAM" --replay-neural` confronta il forward dei checkpoint ricaricati con le predizioni di selection esportate. Usa il backend registrato, senza ottimizzazione.

Per ispezionare copie legacy, usare `check-selection --legacy-readonly` o `check-final --legacy-readonly`. Il secondo accetta `--legacy-selection` se la selezione è stata spostata. Le verifiche storiche usano gli hash delle copie e i legami tra gli artefatti congelati v1.

Per inferenza custom e Hidden, gli NPZ numerici usano pickle disabilitato. `--trusted-npz` va usato soltanto quando la provenienza dell'archivio a dtype object è stata verificata. L'inferenza legge solo i membri necessari alla previsione.

Se un processo viene interrotto, verificare sullo stesso host che siano terminati sia il proprietario del lock sia i processi figli. Su POSIX il recovery archivia il lock e registra lo SHA-256 dello stato interrotto. Il tentativo successivo richiede `--retry-reason` e riceve una nuova directory. Per una sessione V usare `--lock .official.lock` e il suo `session.json`. Calibrazioni interrotte e lock storici privi dell'identità del proprietario richiedono revisione tecnica.

```bash
python -m src.scripts.recover_session --root "$CAM" --lock .campaign.lock \
    --reason "$RETRY_REASON" --workers-stopped --interrupted "$ATTEMPT/attempt.json"
```

### Artefatti prodotti

| File | Contenuto |
|---|---|
| `best.pt`, `history.json` (run neurale) | Checkpoint e storia del training |
| `ridge.json`, `persistence_prob.json` | Parametri delle baseline e provenienza fit |
| Report JSON/CSV e NPZ delle predizioni | Metriche, ID, valori, maschere e quantili |
| `run_scores.csv`, `finalist_seeds.csv` | Confronti delle ricette e statistiche multi-seed |
| `selection_metrics.csv`, `selection_area_stats.csv`, `selection_paired_bootstrap.csv`, `selection_comparison.csv` | Diagnostiche e confronti interni |
| `campaign_summary.json` | Summary non-debug completo, prodotto dopo M4 verificato |
| `selection.json`, `final.json` | Manifest dei due freeze |

I tempi, il learning rate, gli optimizer step, i parametri e la provenienza sono registrati e verificati. Il replay del verificatore ricostruisce ricette, popolazioni e score dagli artefatti, non riaddestra i modelli. Per output e sintassi aggiuntiva consultare `python -m src.scripts.campaign --help` e `python -m src.scripts.final_protocol --help`.

## 6. Validazione e riproducibilità

**Stato corrente al 7 dicembre 2026: R.4 ratificata.** La suite sintetica CPU finale ha superato 222 test e 65 sottotest (22,38 s), con `pip check` e raccolta pytest verificati. 52/52 ingressi compatibili per import; piano e dry-run storico/canonico verificati (dry-run corretto con regressione dedicata). L'oracolo docente, le configurazioni e i documenti personali sono rimasti integri.

Nell'ambiente macOS arm64, Python 3.13.7, PyTorch 2.15.0, NumPy 2.5.5, tutte le cinque reti hanno superato forward, backward, AdamW e ripetizione a seed 42 su CPU e MPS senza fallback. Ripetizioni CPU esatte; MPS verificate con `rtol=1e-5`, `atol=1e-6`. Scarti massimi assoluti CPU/MPS in inferenza sintetica: C 5,96e-8, T 5,96e-7, G 1,19e-7, M 3,58e-7, TCN 3,58e-7. Il determinismo globale PyTorch era disabilitato. Non si garantiscono ripetibilità full-scale, equivalenza fra backend o CUDA.

R.4 ha verificato sei grafici diagnostici e un comparativo mediante lettura delle immagini, non mediante audit estetico manuale; export JSON/CSV/NPZ e segnalazione RuntimeWarning per errori di rendering climatico e reliability. Le prove backend sono quelle del candidato precedente alle sole correzioni di wrapper e grafici; il codice dei modelli e del runtime è identico. Nessun training scientifico o accesso a dati reali in R.4.

### Evidenze storiche, non attestazioni del candidato corrente

Le verifiche precedenti al consolidamento, registrate al 1 dicembre 2026, riguardano il codice e le popolazioni allora in uso. Non sostituiscono le evidenze R.4 o una nuova verifica del dataset crop60.

| Controllo effettivamente eseguito | Esito |
|---|---|
| Preprocessing originario su Linux CPU e macOS | 133.612 finestre assegnate, 1.046 batch; round-trip target errore massimo assoluto 2.384e-7 |
| Pipeline su macOS MPS | CNN-GRU-D e TFT, fit/selection comuni e reload esatto |
| Ridge su dati reali | Tre fold OOF disgiunti, sei report, reload esatto e popolazioni appaiate |
| Evaluation avanzata | 14 report, 22 confronti bootstrap; ripetizione byte per byte delle tabelle |
| Modelli e ablation su MPS | Sette training diagnostici, 128 fit/32 per selection, 16 step per ricetta; reload esatto |
| Protezione della valutazione | Rifiuto di checkpoint debug e ingressi legacy; doppio freeze e 30 combinazioni ufficiali verificati su fixture sintetiche |
| Runner | Smoke su MPS (tre architetture e Ridge); campagna M0–M4 simulata nei test |
| Rilascio da copia Git pulita (`bbf8d3d`) | Python 3.13.7, PyTorch 2.15.0, 121 dipendenze compatibili, 123/123 test superati; piano e primo batch delle tre popolazioni interne verificati |

La verifica storica da copia Git pulita usava dataset e scaler esterni; non certificava un rilascio interamente autonomo senza dati. Le verifiche storiche non attestano una campagna completa su Linux/Windows. Gli audit esplorativi sono documentati in [EDA](eda.md). La precedente verifica esaustiva del preprocessing ha incluso gli split ufficiali come controllo strutturale, non come valutazione dei modelli. Nessun risultato ufficiale ha guidato la progettazione.

### Questioni scientifiche e verifiche ancora pendenti

- Ratifica collegiale del supporto WIS (non implicita nella validazione tecnica).
- Dipendenza selection/calibration e coincidenze TRAIN/ID: evidenze strutturali, non attestazione numerica di leakage; vedere [dati](data.md).
- Attestazione numerica dello snapshot reale, supporto effettivo dei target fit e verifica dei conteggi del benchmark con i docenti.
- Scelta definitiva delle architetture ammesse e decisione su M5; nessuna promozione da smoke o EDA.
- Pilot non-smoke, training scientifico, calibrazione operativa, valutazione ufficiale, formato Hidden, attestazione CUDA e budget full-scale.

Il piano `configs/experiment_plan.json`, dopo gli amendment A.1 (aggiunta di TCN-Delay come famiglia D) e A.2 (ricetta A5 `contrastive_aux` in M2), ha SHA-256 `f92d990b077e47b69a3f0c896f256cf2ecb4527cb0549180834775f382d9116a`; il suo campo `status` conserva lo stato di proposta. Non sostituire le questioni aperte nel JSON con approvazioni documentali. Il fine-tuning opzionale è verificato nelle regole di ammissibilità, non nell'intera campagna reale. Le decisioni storiche e i riferimenti ai commit sono conservati nel [Decision Log](../decision_log.md).

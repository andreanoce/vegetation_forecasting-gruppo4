# Esperimenti e valutazione

**Forecasting Vegetation Health from Satellite Time Series · Gruppo 4**

Il protocollo confronta baseline statistiche e tre architetture neurali sugli stessi dati, con un budget predefinito. Selezione, calibrazione e valutazione ufficiale sono operazioni separate. Il codice e i controlli sono stati validati, ma la campagna scientifica completa non è ancora stata eseguita: nessun modello vincitore o risultato ufficiale è disponibile.

## 1. Regole comuni

Il [dataset e preprocessing](data.md) definisce le popolazioni: 81.476 finestre fit, 3.361 di selection spaziale, 9.551 di selection temporale, 848 e 2.953 di calibration. Lo scaler è fit-only e comune. Il manifest delle partizioni e il piano sono versionati in [`configs/`](../configs/). Il seed dei sottoinsiemi diagnostici (2026) è indipendente dai seed dei modelli (42, 43, 44). Tutti i confronti sono appaiati per ID, target e maschere.

Configurazione comune: AdamW, learning rate 0.001, weight decay 0.0001, dropout 0.1, gradient clipping 1, float32, nessuna augmentation. Il batch preferito è 256 (128 se il pilot richiede meno memoria), validation batch 128, `num_workers=0`. Il backend è lo stesso per tutte le ricette della campagna; non cambiarlo a metà. Il piano non va adattato dopo aver osservato i risultati ufficiali.

## 2. Campagna di training

I nomi M0–M5 corrispondono agli stage effettivamente riconosciuti dal runner, non alle milestone di sviluppo.

| Stage | Scopo | Training neurali | Epoche max per training |
|---|---|---:|---:|
| `M0` | Pilot di funzionamento e costo, su 2.048 finestre fit | 3 | 1 |
| `M1` | Confronto delle tre famiglie di riferimento | 3 | 8 |
| `M2` | Quattro ablation | 4 | 8 |
| `M3` | Tuning di due famiglie, tre ricette per famiglia | 6 | 20 |
| `M4` | Repliche delle due finaliste con seed 43 e 44 | 4 | 20 |
| `M5` | Fine-tuning climatico opzionale e separato | fino a 18 | 3 |

Il pilot usa 512 finestre per ciascuna selection, non produce un ranking. M1 comprende anche Ridge full-fit e OOF; le baseline di persistenza vengono esportate nelle ricette M3. M1 e M2 usano otto epoche fisse, senza scheduler né early stopping, pur conservando il checkpoint con migliore loss interna. M3 e M4 usano al massimo 20 epoche, ReduceLROnPlateau (factor 0.5, patience 2) ed early stopping (patience 5). Budget massimo M1–M4: 17 training, 256 epoche aggregate e 81.664 aggiornamenti con batch 256 (163.072 con batch 128). Pilot, baseline e retry tecnici non rientrano nel cap neurale.

### Criterio di scelta

Per selezionare il checkpoint all'interno di un training si usa la media equa delle pinball loss normalizzate delle due selection. Per confrontare modelli si usa la WIS in scala originale, prima della calibrazione:

$$S=\frac{\mathrm{WIS}_{spaziale}+\mathrm{WIS}_{temporale}}{2}.$$

Le due popolazioni hanno uguale peso, nonostante la diversa numerosità. Il minor valore è preferibile. La distinzione fra loss di checkpoint e score di confronto è intenzionale.

- **Ablation:** confrontare le quattro ricette con i rispettivi riferimenti; calendario e meteo futuro sono rimossi sullo stesso migliore riferimento M1. Promuovere un'ablation soltanto se migliora S almeno dell'1% e non peggiora nessuno split oltre il 2%. Una sola ricetta per famiglia; scegliere le due famiglie migliori, senza combinare ablation.
- **Tuning:** per ogni famiglia promossa, confrontare la configurazione selezionata con lr 0.001, la stessa con lr 0.0005 e la versione a capacità ridotta con lr 0.001 (CNN hidden 96, channels 48; TFT hidden 48; GRU Compact hidden 32). Conservare l'ablation promossa. Scegliere la configurazione con minore S, seed 42.
- **Robustezza:** ripetere le due configurazioni con seed 43 e 44. Confrontare media, deviazione standard, range e score per split dei tre seed. Entro l'1% dal miglior medio e senza peggioramento per split superiore al 2%, preferire meno parametri addestrabili, poi minor tempo medio di training sullo stesso backend e infine ID lessicografico. Le soglie sono regole operative, non test statistici.

Le statistiche multi-seed non sono il risultato del checkpoint finale: il seed 42 è fissato come riferimento. Se Ridge risulta superiore, va riportato esplicitamente; il gruppo può designarla come endpoint probabilistico di consegna. L'interpretazione considera anche errori per indice, area e orizzonte. Non è prevista una selezione automatica dai risultati del test.

### Fine-tuning climatico opzionale

Dopo M4 e prima del freeze, soltanto se CNN-GRU-D è fra le finaliste e il gruppo decide di approfondire Csa e Dfb. Ciascuna classe deve avere almeno 500 finestre, 100 gruppi CSV e tre aree fit, oltre a presenza in entrambe le selection. Lo stesso checkpoint generale non calibrato, scaler e seed sono utilizzati per i confronti: general, fine-tuned, general matched su un subset di pari numerosità del fit (classe inclusa), from scratch sulla classe. I tre aggiornamenti usano tre epoche, lr e wd 0.0001, senza congelare encoder o CNN e con lo stesso numero di step. Il budget cumulativo di pretraining non è uguale allo scratch.

Riportare class e complemento; passare da seed 42 a 43/44 solo se il fine-tuning migliora sia general sia matched almeno dell'1%, senza peggiorare nessuno split oltre il 2%. Massimo 18 training aggiuntivi, 54 epoche e 4.482 step batch 256 (8.937 batch 128). Nessun routing specialistico automatico, né riutilizzo dei fattori di calibrazione del parent. La selection è già stata usata per il modello generale: l'analisi non è indipendente.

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
- `n_items` e `n_valid`: conteggi del supporto effettivamente
  valutato; `n_mase_valid`: supporto della persistenza.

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

Le metriche pooled pesano ogni elemento valido allo stesso modo. Macro-index e macro-area sono medie aritmetiche delle metriche definite dei singoli indici e delle singole aree, rispettivamente (anche RMSE è mediata per gruppo, non ricalcolata da un MSE macro). Si esportano supporti e numero di gruppi definiti. Sono disponibili breakdown per indice, step, clima, area e lead effettivo in giorni. Il lead è la differenza tra la data target e l'ultimo giorno della history; fasce inclusive 1–5, 6–10, 11–15, 16–20, 21–25, 26–30 e 31+ giorni.

Il bootstrap appaiato campiona con rimpiazzo le aree osservate nello stesso split, 2.000 repliche, seed 2026. Si ricalcolano gli score pooled dalle somme e dai conteggi delle aree campionate, usando la stessa estrazione per entrambi i modelli. Il miglioramento è score del riferimento meno score del modello (relativo in percentuale sul riferimento). Gli intervalli percentile 2.5/97.5% descrivono l'incertezza condizionata alle predizioni e alla popolazione osservata; non misurano la variabilità del training. Con una sola area non si produce un intervallo, sotto dieci aree si segnala fragilità. La selection spaziale completa contiene soltanto sei aree. Non sono test di significatività o garanzie di generalizzazione.

## 4. Calibrazione e valutazione finale

Dopo la campagna interna verificata e l'approvazione del gruppo, un **freeze della selezione** fissa due finaliste neurali (checkpoint seed 42), baseline, scaler, configurazioni, hash delle evidenze e modello designato per la consegna. Nessuna scelta di modello usa la calibration o gli split ufficiali.

La **calibrazione** usa soltanto le 3.801 finestre riservate. Per le reti, in scala originale, si stima un fattore empirico per indice con la statistica d'ordine `ceil(0.8*n)`, correggendo entrambe le semilarghezze rispetto alla mediana. Mediana e pesi neurali rimangono invariati. Per Ridge History si costruisce una nuova banca dei quantili residuali per step/indice sulle reservation, senza ristimare i coefficienti; la mediana può cambiare. La banca OOF originale resta conservata. Nessuna garanzia conformale sulle aree nuove.

Il **freeze finale** registra checkpoint derivati, fattori, banche residuali, artefatti, schema e hash. Soltanto dopo il secondo freeze è consentita la valutazione sui tre split ufficiali. Gli endpoint sono fissati prima della calibrazione:

| Endpoint | Numero |
|---|---:|
| Persistence puntuale e probabilistica fit-only | 2 |
| Ridge History puntuale, OOF e calibrata | 3 |
| Ridge Weather Future puntuale | 1 |
| Due finaliste neurali, raw e calibrate | 4 |
| **Totale** | **10** |

Sono 30 combinazioni endpoint/split. Nessun tuning o cambio di endpoint dopo aver letto ID/OOD. L'eventuale inferenza Hidden usa solo l'endpoint designato; esporta `sample_ids` e `y_pred` raw `(B,3,3,3)` senza metriche. Il formato di consegna effettivo e i conteggi dello snapshot restano da confermare con i docenti. MASE e CRPS seguono le convenzioni implementate in E.3 sulla base dello script docente. La popolazione WIS candidata richiede ratifica collegiale prima della campagna; rimangono obbligatorie le approvazioni esplicite del doppio freeze. Eventuali modifiche al protocollo richiedono un aggiornamento versionato prima dell'accesso ai test.

Le verifiche di integrità e le approvazioni nominali sono controlli di processo, non firme crittografiche né una sandbox. Gli hash rilevano modifiche accidentali, non impediscono la riscrittura deliberata di file, codice e digest.

## 5. Esecuzione

Seguire l'installazione e il test diagnostico del [README](../README.md). Utilizzare il dataset corretto, lo scaler fit-only e un worktree pulito. Gli output devono essere in directory nuove, fuori dal dataset. Il test `--smoke` usa 128 finestre fit, 32 per selection, una sola epoca e batch 8; non è il pilot scientifico e non può autorizzare il freeze.

### Campagna completa

Solo dopo accordo del gruppo sul piano, da root con l'ambiente attivo. L'esempio usa MPS; scegliere CPU o CUDA se necessario, mantenendo lo stesso backend per tutte le ricette.

```bash
CAM="runs/campaign_$(date +%Y%m%d_%H%M%S)"
python run_campaign.py plan
python run_campaign.py init --run-dir "$CAM" \
    --scaler-path runs/scaler_fit_only.json --device mps --batch 256
python run_campaign.py run --run-dir "$CAM" --stage M0
python run_campaign.py verify --run-dir "$CAM"
```

Il pilot misura throughput e stabilità, non accuratezza conclusiva. In caso di memoria insufficiente, inizializzare una nuova campagna con batch 128 e ripetere il pilot prima di M1; conservare i log. Non stimare il costo full-scale dai micro-smoke. Il picco di memoria non è rilevato in modo portabile (N/A).

Eseguire gli stage seguenti **uno alla volta**, esaminando il risultato del precedente prima di procedere:

```bash
python run_campaign.py run --run-dir "$CAM" --stage M1 --execute-scientific
python run_campaign.py run --run-dir "$CAM" --stage M2 --execute-scientific
python run_campaign.py run --run-dir "$CAM" --stage M3 --execute-scientific
python run_campaign.py run --run-dir "$CAM" --stage M4 --execute-scientific
python run_campaign.py verify --run-dir "$CAM"
```

Per la specializzazione opzionale ammissibile:

```bash
python -m scripts.run_m5 --campaign "$CAM" \
    --run-dir "${CAM}_m5" --execute-m5
```

Ogni tentativo è conservato in `M*/<id>/attempt_NNN/run`, con `attempt.json` ed `execution.log`. `status` indica soltanto quali registri esistono; `verify` ne verifica l'integrità e riproduce le decisioni. In caso di guasto tecnico documentato, usare `--retry-reason 'motivo reale'` sullo stesso stage; niente retry motivati dalla loss, overwrite o resume a metà epoca. Un lock persistente dopo una terminazione anomala richiede il controllo di processi e registri, senza promuovere tentativi incompleti. Conservare percorsi, ambiente e codice della sessione: la migrazione della campagna fra macchine non è implementata.

### Freeze, calibrazione ed evaluation

Solo dopo M4 verificato (e M5, se approvato):

```bash
python run_campaign.py approval-template --run-dir "$CAM" \
    --out "${CAM}_approval.json"
```

Il template è `pending_group_review`, non costituisce un'approvazione. I tre componenti devono registrare realmente nominativi, data, motivazione, convenzioni confermate e endpoint designato (una finalista calibrata o Ridge History calibrata), prima di valorizzare `decision=approve_selection_freeze`. Il codice verifica il summary completo, le ricette e gli artefatti.

```bash
python -m scripts.final_protocol freeze --approval "${CAM}_approval.json" \
    --run-dir "${CAM}_selection_freeze"
```

Conservare il digest SHA256 emesso dal comando di freeze e sostituire i segnaposto nelle variabili sottostanti con i digest effettivi. La calibrazione crea nuovi artefatti senza modificare i parent.

```bash
SELECTION="${CAM}_selection_freeze/selection.json"
SELECTION_SHA="DIGEST_SHA256_SELECTION"
python -m scripts.final_protocol check-selection --manifest "$SELECTION" --sha256 "$SELECTION_SHA"
python -m scripts.final_protocol calibrate --manifest "$SELECTION" --sha256 "$SELECTION_SHA" \
    --run-dir "${CAM}_final_freeze"
FINAL="${CAM}_final_freeze/final.json"
FINAL_SHA="DIGEST_SHA256_FINAL"
python -m scripts.final_protocol check-final --manifest "$FINAL" --sha256 "$FINAL_SHA"
```

Soltanto dopo accordo esplicito per aprire i test ufficiali:

```bash
python -m scripts.final_protocol evaluate --manifest "$FINAL" \
    --sha256 "$FINAL_SHA" --execute-official
```

Quando disponibile l'Hidden Test, dopo verifica del formato con i docenti:

```bash
python -m scripts.final_protocol predict-hidden --manifest "$FINAL" \
    --sha256 "$FINAL_SHA" --data-dir /percorso/hidden_test \
    --run-dir "${CAM}_hidden" --execute-hidden
```

I vecchi ingressi di calibrazione/evaluation non sono autorizzati per il protocollo definitivo. Il nuovo runner impedisce freeze di checkpoint debug e accessi ufficiali prima dei controlli. Un fallimento della calibrazione o della valutazione richiede revisione tecnica documentata; nessun retry dopo una campagna ufficiale completata.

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

I tempi, il learning rate, gli optimizer step, i parametri e la provenienza sono registrati e verificati. Il replay del verificatore ricostruisce ricette, popolazioni e score dagli artefatti, non riaddestra i modelli. Per output e sintassi aggiuntiva consultare `python run_campaign.py --help` e `python -m scripts.final_protocol --help`.

## 6. Validazione e riproducibilità

**Stato al 1 dicembre 2026.** Le verifiche sono tecniche e non dimostrano superiorità scientifica. La suite contiene fixture sintetiche e test di integrazione; i test su dati reali sono riportati separatamente.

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

La verifica finale usa dataset e scaler esterni, non certifica un rilascio interamente autonomo senza dati. Il consolidamento completo è verificato su macOS; non è stata ripetuta l'intera campagna su Linux/Windows. Gli audit esplorativi sono documentati in [EDA](eda.md). La precedente verifica esaustiva del preprocessing ha incluso gli split ufficiali come controllo strutturale, non come valutazione dei modelli. Nessun risultato ufficiale ha guidato la progettazione.

Per ripetere i controlli correnti (test senza dati reali; check con dataset e scaler):

```bash
python -m pip check
python -m unittest discover -s tests -v
python run_campaign.py plan
python -m scripts.orchestrator --mode check --scaler-path runs/scaler_fit_only.json --batch-size 8
```

Rimangono da eseguire il pilot non-smoke, la campagna scientifica, la calibrazione definitiva e la valutazione ufficiale. Le prove sintetiche non sostituiscono il training full-scale. Il fine-tuning opzionale è verificato nelle regole di ammissibilità, non nell'intera campagna reale. Le decisioni storiche e i riferimenti ai commit sono conservati nel [Decision Log](../decision_log.md).

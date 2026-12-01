# GreenEarthNet — Exploratory Data Analysis

**Gruppo 4 · Forecasting Vegetation Health from Satellite Time Series**
Consolidamento delle evidenze A.5.2.1–A.5.2.8, 1 dicembre 2026. Relazione tecnica per il repository. Le analisi sono esplorative: non sono la valutazione finale delle reti neurali.

## Sintesi esecutiva

Il dataset richiede di prevedere NDVI, GNDVI ed EVI per tre acquisizioni clear-sky future, con quantili 0.1, 0.5 e 0.9. La storia vegetativa è informativa, ma la persistenza è un riferimento forte: una Ridge sui residui rispetto all'ultima acquisizione migliora il MAE nei fold spaziali e temporali diagnostici. Il meteo futuro perturbato migliora alcuni risultati, soprattutto spaziali e a lead lungo per NDVI, senza vantaggio temporale uniforme. Le feature calendariali non sono necessariamente trasferibili tra periodi: la composizione geografica e le dinamiche cambiano. Queste evidenze motivano Ridge, GRU Compact e ablation controllate, non una scelta anticipata del vincitore.

La dipendenza fra finestre è sostanziale (98,78% delle finestre fit con sovrapposizioni intra-CSV); clima, area e periodo non sono separabili causalmente. Le metriche pooled possono mascherare errori e sottocopertura geografica. È quindi necessario conservare split per area/tempo, lead fisico e confronti appaiati. I risultati di specializzazione climatica non giustificano un routing generalizzato; Csa/Dfb restano ipotesi per fine-tuning opzionale.

Il protocollo definitivo congela fit, selection e calibration prima del training. Le sei analisi originali sono raccolte qui con le 44 evidenze, gli script riproducibili e le principali decisioni. Gli esperimenti M0–M5 e la valutazione ufficiale V sono attività distinte: nessuno score EDA rappresenta il risultato finale del progetto.

## 1. Perimetro, unità e protezione degli split

Le sorgenti sono il dataset ufficiale del corso (archivio fidato `PROJECT.zip` o directory `DATA`), la Foundation, i pacchetti A.5.2.1–6 e la revisione A.5.2.7–8. Il dataset numerico del train viene letto da NPZ; gli object array richiedono pickle, quindi non utilizzare archivi non fidati. Non si carica `future_noise`, non si ricostruiscono le covariate meteorologiche vere, non si usano VI futuri come regressori. La data target è disponibile per definizione del benchmark; per una previsione a quel target si usano solo covariate fino alla sua data inclusa.

L'unità è una finestra di un CSV in un'area. Tre step futuri per tre indici producono nove target per finestra. Per le statistiche daily i giorni ripetuti in più finestre sono esposizioni distinte; per l'analisi longitudinale si ricostruiscono acquisizioni uniche per chiave `(area, source_csv, date)`. Una chiave non equivale necessariamente a un footprint fisico unico. I probe sono svolti nel solo fit Foundation. A.5.2.1 descrive anche le validation originarie, precedenti alla reservation definitiva: le loro etichette non sono vergini. Nessuna valutazione ID/OOD/hidden ha guidato la progettazione.

### 1.1 Popolazioni Foundation [1]

| Partizione originaria | Finestre | Aree | Gruppi area/CSV |
|---|---:|---:|---:|
| fit | 81.476 | 76 | 19.043 |
| val_s | 4.209 | 8 | 876 |
| val_t | 12.504 | 63 | 4.026 |
| excluded | 6.510 | 67 | 4.461 |
| Totale train ufficiale | 104.699 | — | — |

Periodo del fit: 2017-05-14–2019-06-30. Cutoff temporale Foundation e disgiunzione spaziale verificati. Le aree non vanno sommate fra split. Fingerprint delle assegnazioni:

- `19a4e374a7e433666b29fa06ef5647e3cf6fb94e63d06588c26bf9f157ecfd2d`
- Fit ID: `a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320`

Questi hash attestano assegnazioni e ID, non l'identità byte per byte di tutti i valori NPZ. Le 6.510 finestre escluse sono considerate solo per l'audit dei metadati. I conteggi ufficiali rilevati durante P.4 sono ID 3.336, OOD-S 25.576 e OOD-T 6.511; eventuali discordanze con slide del corso vanno chiarite con i docenti, non risolte alterando il dataset.

## 2. A.5.2.1 — Audit strutturale e distribuzioni (EDA-01–09) [1]

### Dipendenza e granularità

80.483 finestre fit (98,78%) hanno almeno una sovrapposizione giornaliera intra-CSV; 62.433 coppie sovrapposte. Le 244.428 date target distinte per area/CSV/data non si ripetono tra target del fit, ma 124.866 ricompaiono come history di un'altra finestra. Fra fit e val_t sono condivisi 1.751 CSV, senza sovrapposizioni di giorni. Il cutoff funziona, ma non rende indipendenti le osservazioni. Le cinque aree maggiori hanno 30.420 finestre, il 37,34% del fit.

Il proxy del blocco (area e suffisso numerico nel nome CSV) identifica 16.381 gruppi fit, 2.411 con più CSV; 2.306 gruppi sono condivisi fra fit e val_t e nessuno fra fit e val_s. In val_s si trovano 88 occorrenze target ripetute oltre la prima per proxy/data. Il proxy non è un identificatore geografico certificato. Non deduplicare il benchmark in base a questa evidenza.

### Target, maschere e lead

Tutti i 733.284 target fit sono validi; nessun mismatch tra maschere e finitezza nelle tre partizioni analizzate. Il 78,6352% dei giorni history è privo di ciascun VI: sparsità strutturale delle acquisizioni, distinta dall'assenza di sensori meteo. Le medie cambiano nelle validation, ma differenze climatiche e stagionali si sovrappongono.

| Target raw | Media fit | Deviazione standard fit |
|---|---:|---:|
| NDVI | 0,454026 | 0,177044 |
| GNDVI | 0,500217 | 0,120313 |
| EVI | 0,328356 | 0,157070 |

Non si osservano violazioni di [-1,1] nei target validi analizzati. Non interpretare automaticamente i valori negativi come errori. La history dura 11 giorni in mediana (massimo 61). I lead non sono tre giorni consecutivi:

| Orizzonte | Mediana giorni | Media giorni | Massimo giorni |
|---|---:|---:|---:|
| H1 | 5 | 6,574 | 40 |
| H2 | 10 | 13,204 | 60 |
| H3 | 20 | 19,924 | 70 |

### Meteo perturbato e clima

| Covariata futura | Percentuale negativa sui valori validi |
|---|---:|
| Wind | 24,572% |
| Rainfall | 39,897% |
| Thick clouds | 46,407% |
| Thin clouds | 49,022% |
| Cloud shadows | 47,811% |

Temperature non ordinate: 543/1.101.192 righe storiche, 6.399/1.562.825 future nei controlli fit. Le anomalie sono coerenti con la presenza di perturbazioni nel benchmark; non si attribuiscono a una causa fisica specifica. Conservare il meteo fornito senza clipping indiscriminato. Non usare il rumore per ricostruire segnali originali.

La val_s originaria ha otto aree (le cinque maggiori: 87,93% delle finestre), non include Dfa; val_t non contiene Dfc/unknown e ha appena 17 finestre Csb. Questo motiva la separazione dei risultati per area/clima e una reservation esplicita, non un tuning per ogni classe.

## 3. A.5.2.2 — Dinamiche temporali e stagionalità (EDA-10–16) [2]

Ricostruzione retrospettiva nel fit: 488.856 righe history+target, 363.990 acquisizioni per chiave univoca, 124.866 occorrenze ripetute, tutte esattamente coincidenti. Zero conflitti. Nessuna fusione tra CSV diversi e nessuna imputazione nella ricostruzione. Le acquisizioni future ricostruite servono solo all'EDA, non al forward.

### Dipendenza temporale

Pearson per lag esatti, senza riempire giorni mancanti. La correlazione within-CSV centra separatamente le due variabili nei gruppi CSV/lag con supporto sufficiente; non è una ACF regolare di una serie stazionaria.

| Lag (giorni) | NDVI pooled | GNDVI pooled | EVI pooled | NDVI within | GNDVI within | EVI within |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | .8801 | .7481 | .8629 | .6790 | .4402 | .6608 |
| 10 | .8547 | .7216 | .8371 | .6056 | .3704 | .5976 |
| 20 | .7934 | .6795 | .7651 | .4567 | .2848 | .4409 |
| 30 | .7146 | .6220 | .6778 | .2966 | .1927 | .2697 |
| 60 | .4626 | .4049 | .4102 | -.0834 | -.0585 | -.1089 |

La componente di livello fra CSV gonfia le correlazioni pooled. Il decadimento entro CSV giustifica lo studio del tempo trascorso, ma i coefficienti negativi a lag lunghi non dimostrano mean reversion. Le coppie non sono indipendenti e la composizione varia con il lag.

### Persistenza e target multipli

| Step | MAE NDVI | MAE GNDVI | MAE EVI |
|---|---:|---:|---:|
| H1 | .05002 | .04471 | .04657 |
| H2 | .06318 | .05107 | .05722 |
| H3 | .07685 | .05893 | .06941 |

A H3, MAE/std del target: NDVI .4341, GNDVI .4898, EVI .4419. Il GNDVI ha errore raw minore ma errore relativamente maggiore rispetto alla sua dispersione. Non sono valori MASE. Correlazioni di livello (NDVI-GNDVI, NDVI-EVI, GNDVI-EVI): .9500, .8812, .7913; variazioni a cinque giorni: .9374, .5864, .4297 (263.534 coppie complete). Motivazione per una rappresentazione condivisa e output distinti, non prova del vantaggio del multi-task learning.

### Stagionalità

Il 2018 è l'unico anno civile completo nel fit: 215.589 acquisizioni uniche, 74 aree. Solo sette aree hanno almeno dieci acquisizioni valide in tutti i mesi. Per NDVI, massimo pooled a maggio (.59188) e minimo a ottobre (.36625); nella media bilanciata di queste sette aree massimo ad aprile (.55064) e minimo a luglio (.33747). Cambiando composizione geografica cambia il profilo. La soglia è esplorativa, non un campione rappresentativo di ogni terreno.

## 4. A.5.2.3 — Potere informativo delle covariate (EDA-17–23) [3]

### Protocollo dei probe

Tre fold spatial OOF interni al fit: assegnazione deterministica delle aree in ordine decrescente di finestre al fold con carico minore. Ogni finestra appare una volta in test, le aree test sono disgiunte. Un holdout temporale interno al fit usa finestre con fine precedente al 2019-01-01 per il train e history dal 2019-01-08 per il test; ultima data train 2018-12-31, prima history test 2019-01-09; 63 aree condivise. Non confondere questi fold diagnostici con le selection definitive.

| Fold | Train | Test |
|---|---:|---:|
| Spatial 1 | 54.316 | 27.160 |
| Spatial 2 | 54.319 | 27.157 |
| Spatial 3 | 54.317 | 27.159 |
| Temporal | 55.906 | 20.961 |

4.609 finestre escluse dal holdout temporale diagnostico. Tre Ridge, una per step, stimano il residuo raw `y-last`; tre colonne output indipendenti. Intercetta non penalizzata, obiettivo MSE + 0.001 × norma quadratica dei coefficienti (equivalente a penalità 0.001 × N nella somma quadratica). Imputazione media e standardizzazione stimate solo sul train del fold; nessuna ricerca di alpha.

History = 9 valori VI, due gap storici e lead effettivo. Calendar = sin/cos k=1,2,3 alle date origine e target con durata effettiva dell'anno. Meteo/nubi = medie dei valori osservati e frazioni mancanti in quattro segmenti (history remota, ultimi 5 giorni history, prefisso future fino al target, ultimi 5 giorni del prefisso). Nessun identificativo di area/clima. Le correlazioni aggiustate usano proiezioni lineari addestrate nel fold; non sono effetti causali.

### Risultati MAE raw, pooled

| Variante | Spatial CV | Temporal |
|---|---:|---:|
| Persistence | .057550 | .054857 |
| History (H) | .053419 | .053030 |
| H + calendar | .053068 | .062416 |
| H + calendar + weather masks (HCM) | .053166 | .062594 |
| HCM + meteo history | .053263 | .063099 |
| HCM + meteo future | .052427 | .061401 |
| HCM + history e future | .052409 | .061653 |
| HCM + history/future + nubi e maschere | .051642 | .061678 |

Il calendario migliora marginalmente lo spatial CV, peggiora il MAE temporale del 17,70% rispetto a H. Il vantaggio del meteo futuro su HCM non equivale a un vantaggio rispetto alla storia semplice.

Sensibilità aggiunta dopo la prima analisi, stessi fold e alpha:

| Variante senza calendario | Spatial | Temporal |
|---|---:|---:|
| H + meteo masks (HM) | .053508 | .053090 |
| HM + history meteo | .053441 | .054903 |
| HM + future meteo | .052576 | .053309 |
| HM + history e future | .052550 | .054126 |
| HM + history/future + nubi e maschere | .051753 | .054233 |

Il meteo futuro riduce MAE spatial di 1,74% e aumenta MAE temporal di 0,41% rispetto a HM; RMSE temporal -0,25%. Macro-area temporal migliora dello 0,81% (35/65 aree). Per NDVI H3 il vantaggio MAE è 4,25% spatial e 3,58% temporal, mentre EVI H3 temporal peggiora di 4,55%. Una sola armonica riduce il deterioramento temporale del calendario (+6,91% contro H), ma non lo elimina. Il residuo medio H3 NDVI di maggio 2018 è +.0400 (2.787 finestre, 61 aree), quello di maggio 2019 -.0492 (4.562, 51 aree); non sono necessariamente gli stessi terreni.

| Covariata future prefix, correlazione aggiustata H3 NDVI | Spatial | Temporal |
|---|---:|---:|
| Humidity | .215 | .352 |
| Rainfall | .190 | .246 |
| Solar irradiance | -.143 | -.235 |
| Avg temperature | -.074 | -.128 |
| Pressure | -.030 | .372 |
| Wind | .003 | .046 |

Rimuovere le medie di pressione dal probe con tutto il meteo migliora il MAE temporale del 1,70% nonostante l'associazione positiva nel holdout. Collinearità, composizione e shift temporale rendono insufficienti singole correlazioni per selezionare regressori. Le nubi migliorano il probe spaziale ma non quello temporale rispetto al riferimento senza calendario e meteo. Conservare le covariate, testare A3 (no-calendar) e A4 (no-future-weather). La sensibilità post hoc rimane esplorativa, non un risultato indipendente.

## 5. A.5.2.4 — Missingness e tempi irregolari (EDA-24–30) [4]

Tutte le finestre fit hanno tre acquisizioni storiche congiunte dei VI ai bordi e all'interno della history. Il gap è calcolato sulle date vere, non sull'indice della sequenza.

| Gap giorni | Numero di gap |
|---:|---:|
| 5 | 125.613 |
| 10 | 28.577 |
| 15 | 6.187 |
| 20 | 1.859 |
| 25 | 567 |
| 30 | 126 |
| 35 | 20 |
| 40 | 3 |

162.952 gap totali; entrambi pari a 5 in 49.208 finestre (60,396%). 23.807 hanno massimo 10, 5.930 massimo 15, 2.531 massimo oltre 15. Per NDVI H3 a lead 20 giorni, MAE persistence circa .07451/.08086/.09051/.07938 rispettivamente. Il confronto non è un effetto causale del gap.

| Missingness meteorologica | Finestre |
|---|---:|
| History incompleta | 6.021 (7,390%) |
| Future incompleto | 6.038 (7,411%) |
| Entrambi | 6.008 |
| Almeno uno | 6.051 |
| History incompleta con streak >=5 giorni | 6.007/6.021 |

31 aree su 76 con history incompleta. Le cinque aree più rappresentate raccolgono 55,72% di tali finestre. Csa 4.426/27.695; Dfa 33/35 (supporto minimo). Assenza totale della variabile in history fra le finestre dove manca almeno una volta: humidity 4.359/4.530, pressure 5.313/5.321, irradiance 3.160/3.163, pioggia e min/max temperatura 3.069/3.069, avg temperature 1.241/1.241. Wind completo. Maschere pioggia/min/max coincidono. Non è possibile identificare il meccanismo MAR/MNAR.

Su 326.575 celle meteo history mancanti, 325.267 non hanno precedenti osservati nella finestra. Su 462.133 celle future mancanti, 456.860 non hanno precedenti osservati né in history né nel prefisso. Il forward fill non ricostruisce un sensore mai osservato (la Foundation non applica forward fill alla pioggia). Le celle sono esposizioni finestra-giorno, non giorni indipendenti.

Probe Ridge sugli stessi fold, senza calendario/nubi/ID:

| Variante | MAE spatial | MAE temporal |
|---|---:|---:|
| Storia + lead | .053414 | .053023 |
| + gap history | .053419 | .053030 |
| + mask history/future | .053508 | .053090 |
| + run missingness | .053544 | .053108 |
| Storia + gap + meteo, senza mask esplicite | .052443 | .054072 |
| + mask | .052550 | .054126 |
| + run | .052557 | .054147 |

Non emerge miglioramento pooled con gap storici, maschere o run nei probe lineari; non è una prova contro GRU-D o contro le maschere in generale. Tutti i modelli vedono lead, e l'imputazione può codificare missingness implicitamente. A1 isola il decay dei VI mantenendo celle/maschere/delta-time; GRU Compact confronta rappresentazione compatta e capacità insieme. Stress test sensori e ablation esplicita delle mask meteo sono estensioni, non parte del budget principale.

## 6. A.5.2.5 — Eterogeneità climatica e geografica (EDA-31–38) [5]

| Clima | Finestre fit | Aree |
|---|---:|---:|
| BSk | 18.709 | 6 |
| Cfa | 623 | 3 |
| Cfb | 14.280 | 18 |
| Csa | 27.695 | 18 |
| Csb | 3.232 | 1 |
| Dfa | 35 | 1 |
| Dfb | 14.585 | 24 |
| Dfc | 1.863 | 2 |
| unknown | 454 | 3 |

Ogni area fit ha una classe; clima e area sono confusi. Soglia diagnostica fissata prima dei probe: classe nota, almeno 500 finestre, 100 gruppi area/CSV e 3 aree nel train del fold. BSk/Cfb/Csa/Dfb eleggibili in tutti i fold spatial; Cfa solo nel temporale. Popolazione eleggibile 75.269/81.476 e 19.765/20.961. Non corrisponde al numero effettivo di osservazioni indipendenti.

General = Ridge globale; Conditioned = dummy climatiche per intercetta con coefficienti numerici condivisi; Specialist = Ridge per classe eleggibile, preprocessing globale del train fold, stessa penalità per osservazione. Fallback esatto a General per classi sconosciute/non eleggibili, verificato sulle predizioni. Nessun confronto a parità di numero complessivo di parametri; non è fine-tuning neurale.

| Feature | Modello | MAE spatial | MAE temporal |
|---|---|---:|---:|
| History | General | .053419 | .053030 |
| History | Conditioned | .053752 | .054129 |
| History | Specialist | .053353 | .054030 |
| Weather future | General | .052576 | .053309 |
| Weather future | Conditioned | .052758 | .053910 |
| Weather future | Specialist | .052097 | .053771 |

Specialist meteo vs General: +0,91% miglioramento spatial, -0,87% temporal. Macro-area General vs Specialist: .059513 vs .059565 spatial, .069616 vs .072350 temporal. Benefici relativi per classe (positivo = riduzione MAE):

| Classe | Spatial | Temporal |
|---|---:|---:|
| BSk | +1,535% | -3,466% |
| Cfb | -2,200% | -11,018% |
| Csa | +1,144% | +3,577% |
| Dfb | +3,366% | +4,660% |

H3, frazione di varianza tra gruppi (NDVI/GNDVI/EVI): tra classi nei livelli .136/.094/.133, residui .013/.007/.016; tra aree nei livelli .253/.195/.221, residui .030/.016/.031. Le quote non sono additive né causali. Il clima è più associato ai livelli che alla variazione futura. Csa e Dfb sono ipotesi, non vincitori. Il modello generale resta obbligatorio per ogni area, incluso unknown/OOD-S. M5 opzionale controlla fine-tuning, general matched e scratch a budget appaiato; nessun routing ufficiale automatico.

## 7. A.5.2.6 — Predictability e baseline (EDA-39–44) [6]

I medesimi fold diagnostici sono suddivisi ulteriormente: nel train di ciascun fold si riserva circa il 20% delle aree tramite ordinamento hash deterministico (seed 42). Subfit e calibration per area disgiunta. Nel temporale tutte le finestre subfit/cal precedono il test. Le quote di finestre differiscono perché la reservation è per area. È un protocollo diverso da A.5.2.3 a train fold intero e dal manifest definitivo.

| Fold | Subfit | Calibration diagnostica | Test diagnostico |
|---|---:|---:|---:|
| Spatial 1 | 38.148 | 16.168 | 27.160 |
| Spatial 2 | 50.565 | 3.754 | 27.157 |
| Spatial 3 | 35.775 | 18.542 | 27.159 |
| Temporal | 43.477 | 12.429 | 20.961 |

### Baseline puntuali

| Baseline | MAE spatial | MAE temporal | RMSE spatial | RMSE temporal |
|---|---:|---:|---:|---:|
| Persistence | .057550 | .054857 | .097035 | .091081 |
| History mean | .062604 | .060438 | .096147 | .090494 |
| Linear trend | .088812 | .080873 | .169146 | .151726 |
| Damped trend | .057550 | .054857 | .097035 | .091081 |
| Ridge history | .053517 | .053273 | .084306 | .081074 |
| Ridge weather future | .052694 | .055077 | .083226 | .082466 |

History mean = media delle tre acquisizioni. Linear trend = pendenza OLS sulle date proiettata dall'ultima acquisizione; damped trend = fattore LS per step/indice vincolato in [0,1] sul subfit. Tutti e 36 i fattori sono zero, quindi il damped trend coincide con persistence. Il vincolo non consente l'inversione del trend: non esclude un'utilità in regressioni libere. Ridge history è più robusta rispetto alla persistenza, mentre il meteo futuro non migliora uniformemente il MAE temporale. Questi risultati motivano B0–B4 del piano, ma le baseline definitive devono essere ristimate sul fit finale.

### Intervalli predittivi

Per previsione puntuale p, si stimano quantili empirici di `e=y-p` per step/indice. L'intervallo usa p + quantile(e,[.1,.5,.9]); può spostare la mediana. `fit` indica quantili stimati sul subfit (persistence); `cal` indica residual bank da aree riservate. Variante `lead_cal`: bin 1–5, 6–10, 11–15, 16–20, 21–25, 26–30, 31+ giorni; almeno 200 residui per gruppo, altrimenti fallback al quantile globale step/indice. Nessuna scelta di iperparametri sul test diagnostico.

| Baseline probabilistica | WIS spatial | WIS temporal | PICP spatial | PICP temporal |
|---|---:|---:|---:|---:|
| Persistence fit | .041820 | .039473 | .802986 | .830781 |
| Persistence cal | .042317 | .039689 | .795922 | .805496 |
| Persistence lead cal | .041966 | .039527 | .789551 | .796166 |
| Ridge history cal | .037853 | .036577 | .800755 | .791693 |
| Ridge history lead cal | .037742 | .036518 | .791654 | .776755 |
| Ridge weather future cal | .037496 | .036864 | .800972 | .787759 |
| Ridge weather future lead cal | .037352 | .036751 | .792850 | .776840 |

Ridge history cal riduce WIS vs persistence cal del 10,55% spatial e 7,84% temporal. NDVI a lead 31+: PICP persistence cal 60,38%/66,36% contro 76,82%/80,74% con quantili per lead; ampiezza media .2386/.2304 → .3310/.3511. Supporto 4.142/431. La stratificazione può correggere sottocopertura lunga, senza garantire migliore coverage complessiva: la calibration condizionata al lead non è la default finale. Nessun crossing.

| Variante | PICP pooled spatial | Macro-area spatial | PICP pooled temporal | Macro-area temporal |
|---|---:|---:|---:|---:|
| Persistence fit | 80,30% | 76,57% | 83,08% | 71,54% |
| Ridge history cal | 80,08% | 76,30% | 79,17% | 67,84% |

### Bootstrap appaiato per area

2.000 repliche, seed 42 nell'EDA, ricampionamento di aree mantenendo appaiati i target e gli errori dei modelli. Percentili 2,5/97,5%; intervalli descrittivi condizionati ai fold e alle predizioni già ottenute, non includono l'incertezza da riaddestramento e non garantiscono indipendenza delle aree.

| Riduzione relativa | Spatial (IC descrittivo) | Temporal (IC descrittivo) |
|---|---|---|
| MAE Ridge history vs persistence | 7,01% [5,12%; 8,72%] | 2,89% [0,27%; 6,05%] |
| MAE Ridge weather vs persistence | 8,44% [5,83%; 10,67%] | -0,40% [-5,32%; 4,78%] |
| WIS Ridge history cal vs persistence cal | 10,55% [9,15%; 11,93%] | 7,84% [5,98%; 10,01%] |

History migliora MAE in 66/76 aree spatial, 49/65 temporal; weather in 65/76 e 44/65. Conclusione: la baseline statistica è necessaria; non si può dedurre che una rete neurale la superi. P.5.4 adopera bootstrap appaiato e seed indipendente 2026.

## 8. Registro EDA-01–44 e conseguenze per le architetture [7]

Raggruppamento del registro originale A.5.2.7, conservando tutti gli identificativi. Le decisioni P.5 implementate sono distinte dalle proposte secondarie.

| Evidenze | Risultato | Conseguenza |
|---|---|---|
| EDA-01,02 | Dipendenza intra-CSV e proxy geografici condivisi | Split Foundation; bootstrap area, no deduplicazione automatica |
| EDA-03,08,13 | Dispersioni per indice, shift | Scaler fit-only, errori per indice/split |
| EDA-04 | Future perturbato, anomalie di dominio | Nessun clipping di default, niente future_noise |
| EDA-05,06,12,24,25 | Acquisizioni sincrone, gap/lead variabili | Daily e compact, posizioni target, lead fisico |
| EDA-07,31,32,33,34,35,36,37 | Clima confuso con area; specialisti non robusti | Modello generale obbligatorio; M5 Csa/Dfb opzionale |
| EDA-09 | Maschere coerenti | Data Contract e test invariati |
| EDA-10,11,15,16,17,22,39 | Persistenza forte, trend debole, target correlati | Residual forecasting, output distinti, benchmark |
| EDA-14,19 | Stagionalità dipendente dalla composizione/periodo | A3 no-calendar |
| EDA-18,21,23,41 | Utilità eterogenea delle covariate | A4 no-future-weather; nubi separatamente solo se budget futuro |
| EDA-20,38,43 | Divergenza pooled/macro-area | P.5.4 area/lead, macro e bootstrap |
| EDA-26,27,28,29,30 | Lacune meteo a blocchi; probe gap/mask non migliorano | A1 no-decay; mask e sensor dropout come estensioni |
| EDA-40 | Ridge history competitiva | P.5.3 baseline puntuale e OOF probabilistica |
| EDA-42,44 | Sottocopertura ai lead lunghi | P.5.4 lead; calibration condizionata da studiare, non default |

### Lettura del codice e candidati

- CNN-GRU-D: due convoluzioni causali k=5, campo ricettivo 9 giorni, pesi condivisi history/future elaborati separatamente, encoder GRU-D sui VI, decoder GRU, teste residuali monotone. A1 neutralizza entrambi i decay, mantiene input e cella. In A.5.1 è stato inizializzato il peso del decay VI a .01; il tasso non è vincolato a rimanere positivo. Il meteo CNN contiene anche nubi e calendario.
- TFT semplificato: embedding per variabile, variable selection, encoder/decoder LSTM, attenzione causale e gating. Rettifica dell'audit iniziale: TFT riceve esplicitamente mask VI e log1p age, ma non decay GRU-D; entrambe le architetture daily non ricevono esplicitamente gli otto flag meteo nell'adapter. Attention/VSN non identificano effetti causali. A2 rimuove attention e gate relativo preservando il resto.
- GRU Compact implementata in P.5.5: history 3×30 e future 3×35, hidden 64, output residuale 3×3×3. Il confronto con daily include capacità e rappresentazione, non isola l'effetto del campionamento temporale.
- A3 annulla il blocco calendario intero; A4 annulla meteo futuro, relative maschere e aggregati nelle rappresentazioni utilizzabili, conservando posizioni, calendario e nubi. Non rimuove meteo storico. L'EDA suggeriva ulteriori prove (VSN, sensor dropout, receptive field, multi-task, conditional calibration), deliberatamente escluse dalla campagna obbligatoria.

Conteggi parametri verificati in P.5.5 (ricette base): CNN-GRU-D 182.898, TFT 366.996, GRU Compact 39.660. Smoke test di 128 finestre fit e 32 per selection servono a verificare shape, reload e comparabilità, non a scegliere la rete.

## 9. Dall'EDA al manifest e alla campagna [8]

A.5.2.7 ha mostrato che la vecchia reservation dipendente dal seed del modello cambiava le popolazioni, compromettendo il confronto multi-seed. Inoltre poteva rimuovere Dfb dalla selection spaziale. A.5.2.8 definisce una reservation metadata-only prima del training, minimizzando scostamenti rispetto alla quota desiderata e preservando supporto Csa/Dfb nelle selection; tie-break deterministico. P.5.1 la implementa e verifica.

| Ruolo definitivo | Finestre | Aree |
|---|---:|---:|
| fit | 81.476 | 76 |
| selection_s | 3.361 | 6 |
| selection_t | 9.551 | 47 |
| calibration_s | 848 | 2 |
| calibration_t | 2.953 | 16 |
| excluded | 6.510 | 67 |

Calibration_s: 29TPH e 32TNR (Csb/Cfa). Non è possibile mantenere tutte le classi nelle due porzioni spaziali quando ciascuna occupa una sola area. Calibration contiene 3.801 finestre, pari a 11.403 osservazioni per indice se tutte valide. Le selection sono 12.912 finestre; la separazione è per area entro ciascuno split, mentre la parte temporale può condividere aree col fit storico. Nessun target calibration/test per scelta modelli o baseline fit/OOF. Manifest `configs/split_manifest.json` SHA256 `335468d026872812d60d5e30150b0d6f5215d0f892afb30cbc9630bca1fc66f5`. Piano `configs/experiment_plan.json`. Seed subset debug 2026 distinto da seed della rete 42/43/44.

B0 persistence, B1 quantili empirici fit-only, B2 Ridge history puntuale, B3 Ridge history probabilistica con residual bank OOF nel fit, B4 Ridge weather diagnostica. Dopo il freeze delle scelte, la Ridge history usa anche una nuova residual bank delle calibration; la rete usa fattori per indice in raw con mediana immutata. Queste procedure non sono la stessa calibrazione e non sono una garanzia conformale.

M0 pilot; M1 confronto C/T/G (8 epoche fisse ciascuno); M2 quattro ablation (8 epoche ciascuna); M3 tuning limitato delle due famiglie promosse (3 ricette/famiglia, fino a 20 epoche); M4 due seed addizionali per famiglia vincitrice (fino a 20 epoche); M5 fine-tuning opzionale se supportato. Totale M1–M4 17 run, massimo 256 epoche, 81.664 optimizer step con batch256 oppure 163.072 con batch128, esclusi pilot, Ridge e retry tecnici. Il gruppo deve approvare budget e convenzioni; tempi reali ancora da misurare. Nessuna classifica da debug. Ranking intermodello: WIS raw con ugual peso dei due split; checkpoint selection: pinball normalizzata con peso equo. Il checkpoint scientifico predefinito è seed 42, non il seed migliore visto a posteriori.

### Convenzioni metriche e limiti

- MAE/RMSE/WMAPE su q50 raw, valid mask; WMAPE = somma errori assoluti / somma valori target assoluti. RelMAE = MAE rispetto alla persistence sulle stesse osservazioni, alias legacy `mase`, non MASE classico con denominatore in-sample.
- WIS = 2 × pinball media dei tre quantili 0.1/0.5/0.9 = WIS con unico intervallo centrale 80%; non CRPS integrale. L'alias legacy `crps` è un'approssimazione discreta; chiarire convenzioni con i docenti. Per point-only le metriche probabilistiche sono N/A, non intervalli degeneri competitivi.
- PICP inclusivo, MPIW, lower/upper miss, coverage per quantile, crossing. Macro-index e macro-area diversi dal pooled; denominatori/sostegno espliciti, N/A dove non definito. Bootstrapping per area non sostituisce repliche seed o valutazione indipendente.
- Una sola divisione temporale diagnostica, forte dipendenza intra-CSV, confondenti geografici/climatici, probe lineari su aggregati. Le analisi non provano causalità, indipendenza, superiorità neurale o generalizzazione esterna. Il forecast usa covariate future perturbate consentite dal benchmark, non un servizio operativo meteorologico verificato. Hidden format, conteggi dataset vs slide e definizioni MASE/CRPS da confermare.

## 10. Provenienza e riproduzione

Tutti i dati tabulati sono ripresi dai risultati A.5.2.1–6 e dalla revisione A.5.2.7; non sono ricalcolati da nuovi esperimenti P.5.7. Le repliche Mac degli audit sono state registrate nei log di lavoro successivi alle esecuzioni Linux. Nei pacchetti alcuni README originali riportano ancora «replica Mac da effettuare»: descrivono lo stato al momento della loro creazione. Gli script originali sono ora conservati in [`scripts/eda/`](../scripts/eda/) senza modifiche, con i riferimenti aggregati minimi richiesti dai verificatori. Non si versionano dati grezzi, inventari finestra, predizioni, checkpoint o gli ZIP completi.

| Fonte | Archivio originale / sorgente | Evidenze e output principali |
|---|---|---|
| [1] A.5.2.1 | `A5.2.1_eda_evidenze.zip`, `eda_a521.py` | summary, distribution, mask/domain checks, block_proxy, climate/area/year/month counts, windows |
| [2] A.5.2.2 | `A5.2.2_eda_evidenze.zip`, `eda_a522.py` | exact_lags, forecast_by_step/elapsed, seasonality_2018, cross_index |
| [3] A.5.2.3 | `A5.2.3_eda_evidenze.zip`, `eda_a523.py` | metrics_overall e per fold/step/lead/area, weather_correlations, temporal_month |
| [4] A.5.2.4 | `A5.2.4_eda_evidenze.zip`, `eda_a524.py` | gap, missingness, probe e riferimenti A.5.2.1/3 |
| [5] A.5.2.5 | `A5.2.5_eda_evidenze.zip`, `eda_a525.py` | climate support, quote varianza, probe_strata e aggregazioni |
| [6] A.5.2.6 | `A5.2.6_eda_evidenze.zip`, `eda_a526.py` | metrics, quantile_bank, trend_coefficients, strata, paired_area_bootstrap |
| [7] A.5.2.7 | `A5.2.7_revisione_architetturale.md` | registro 44 evidenze, audit architetture, confronto modeling 2ae36cb3 |
| [8] A.5.2.8 | `A5.2.8_protocollo_sperimentale.zip` | manifest, piano, budget e criteri predefiniti |

SHA256 dei sei pacchetti originali (in ordine):

```text
57e944fca323660fb3dd4e69f0918e423de917d14f489a3a033385151ca19cfa
b9bea8bea61d89d8d3e77d647ddbbc551e3a2ab44278e7f0b3f5e16a1c049399
cb86909884e01862292dd6c271aac1a1b411764137cbd0d1adc9dc351802c15d
d2e8371d0e5e24f44999d467375f60fa5f8cbce509b6f9fe1873b349d69247de
28c3b3b0f69ea222df36061b532604300e139ff817186dc1d44c591d0bd260e5
1e662262bda91feadba3398e0b038313ff7070b87fc6eb99404a199ddfc0583c
```

Da root, con l'ambiente del progetto attivo e `GREENEARTHNET_DATA_DIR` impostata sul dataset fidato. Eseguire solo le analisi desiderate, non è necessario ripeterle prima della campagna:

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
EDA_OUT="runs/eda_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EDA_OUT"
for n in 1 2 3 4 5 6; do
  python "scripts/eda/eda_a52${n}.py" --data "$GREENEARTHNET_DATA_DIR" --out "$EDA_OUT/a52${n}" || break
  if [ "$n" != 1 ]; then
    python "scripts/eda/verify_a52${n}.py" --results "$EDA_OUT/a52${n}" || break
  fi
done
```

Gli script accettano anche il percorso `PROJECT.zip` come `--data`. Per un confronto numerico completo con gli export originari, i verificatori A.5.2.3–6 accettano `--reference /percorso/a52_N/results` dai pacchetti originali; i riferimenti piccoli versionati nel repository permettono i confronti incrociati di base. A.5.2.1 ha controlli e hash nello script, non un verificatore separato. Non modificare gli output precedenti e non usare questa riproduzione per selezionare parametri sul test ufficiale.

Riferimenti di codice: Foundation `a6bb67b8a74b757e3d70bc18b24f5b5768e0434b`; contributo modeling originale `dbc403f663db2fedeb1c7a2fd973e4fad99339a1` e calibrazione `2ae36cb3e983a603193f5e44a09c63820df715df`; A.5.1 integrazione comune. La revisione architetturale riconosce i contributi di Andrea e Gabriele. Il documento EDA non sostituisce `decision_log.md`, `docs/validation.md` e i manifest di esecuzione.

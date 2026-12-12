# GreenEarthNet — Exploratory Data Analysis

**Gruppo 4 · Forecasting Vegetation Health from Satellite Time Series**
Analisi esplorativa del dataset · evidenze raccolte fino al 1 dicembre 2026. Le analisi sono esplorative: non sono la valutazione finale delle reti neurali.

> **Perimetro storico.** Tutte le tabelle e le 44 evidenze seguenti riguardano il TRAIN originario e le popolazioni diagnostiche precedenti a crop60, salvo indicazioni esplicite. Non descrivono automaticamente le popolazioni della campagna conclusa. Per conteggi e audit aggiornati vedere [dati](data.md); per risultati effettivi [esperimenti](experiments.md). Nessuna nuova EDA è stata eseguita in questa revisione.

## Sintesi esecutiva

Il dataset richiede di prevedere NDVI, GNDVI ed EVI per tre acquisizioni clear-sky future, con quantili 0.1, 0.5 e 0.9. La storia vegetativa è informativa, ma la persistenza è un riferimento forte: una Ridge sui residui rispetto all'ultima acquisizione migliora il MAE nei fold spaziali e temporali diagnostici. Il meteo futuro perturbato migliora alcuni risultati, soprattutto spaziali e a lead lungo per NDVI, senza vantaggio temporale uniforme. Le feature calendariali non sono necessariamente trasferibili tra periodi: la composizione geografica e le dinamiche cambiano. Queste evidenze motivano Ridge, GRU Compact e ablation controllate, non una scelta anticipata del vincitore.

La dipendenza fra finestre è sostanziale (98,78% delle finestre fit con sovrapposizioni intra-CSV); clima, area e periodo non sono separabili causalmente. Le metriche pooled possono mascherare errori e sottocopertura geografica. È quindi necessario conservare split per area/tempo, lead fisico e confronti appaiati. I risultati di specializzazione climatica non giustificano un routing generalizzato; Csa/Dfb restano ipotesi per fine-tuning opzionale.

Il protocollo definitivo ha congelato fit, selection e calibration prima del training, dopo l’adozione del filtro crop60. Le sei analisi raccolgono le 44 evidenze originali, qui organizzate per argomento, con script riproducibili e principali decisioni. La campagna dei modelli e la valutazione ufficiale sono attività distinte: nessuno score EDA rappresenta il risultato finale del progetto.

## 1. Perimetro, unità e protezione degli split

Le sorgenti sono il dataset ufficiale del corso (archivio fidato `PROJECT.zip` o directory `DATA`), la pipeline di preprocessing e i risultati delle sei analisi riproducibili riportate di seguito. Il dataset numerico del train viene letto da NPZ; gli object array richiedono pickle, quindi non utilizzare archivi non fidati. Non si carica `future_noise`, non si ricostruiscono le covariate meteorologiche vere, non si usano VI futuri come regressori. La data target è disponibile per definizione del benchmark; per una previsione a quel target si usano solo covariate fino alla sua data inclusa.

L'unità è una finestra di un CSV in un'area. Tre step futuri per tre indici producono nove target per finestra. Per le statistiche daily i giorni ripetuti in più finestre sono esposizioni distinte; per l'analisi longitudinale si ricostruiscono acquisizioni uniche per chiave `(area, source_csv, date)`. Una chiave non equivale necessariamente a un footprint fisico unico. I probe sono svolti nel solo fit. L’audit strutturale descrive anche le validation originarie, precedenti alla reservation definitiva: le loro etichette non sono vergini. Nessuna valutazione ID/OOD/hidden ha guidato la progettazione.

### 1.1 Popolazioni prima della separazione selection/calibration [1]

| Partizione originaria | Finestre | Aree | Gruppi area/CSV |
|---|---:|---:|---:|
| fit | 81.476 | 76 | 19.043 |
| val_s | 4.209 | 8 | 876 |
| val_t | 12.504 | 63 | 4.026 |
| excluded | 6.510 | 67 | 4.461 |
| Totale train ufficiale | 104.699 | — | — |

Periodo del fit: 2017-05-14–2019-06-30. Cutoff temporale e disgiunzione spaziale verificati. Le aree non vanno sommate fra split. Fingerprint delle assegnazioni:

- `19a4e374a7e433666b29fa06ef5647e3cf6fb94e63d06588c26bf9f157ecfd2d`
- Fit ID: `a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320`

Questi hash attestano assegnazioni e ID, non l'identità byte per byte di tutti i valori NPZ. Le 6.510 finestre escluse sono considerate solo per l'audit dei metadati. I conteggi ufficiali rilevati nella verifica strutturale iniziale sono ID 3.336, OOD-S 25.576 e OOD-T 6.511; eventuali discordanze con slide del corso vanno chiarite con i docenti, non risolte alterando il dataset.

## 2. Audit strutturale e distribuzioni [1]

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

## 3. Dinamiche temporali e stagionalità [2]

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

## 4. Potere informativo delle covariate [3]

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

Rimuovere le medie di pressione dal probe con tutto il meteo migliora il MAE temporale del 1,70% nonostante l'associazione positiva nel holdout. Collinearità, composizione e shift temporale rendono insufficienti singole correlazioni per selezionare regressori. Le nubi migliorano il probe spaziale ma non quello temporale rispetto al riferimento senza calendario e meteo. Conservare le covariate, testare le ablation del calendario e del meteo futuro. La sensibilità post hoc rimane esplorativa, non un risultato indipendente.

## 5. Missingness e tempi irregolari [4]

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

Su 326.575 celle meteo history mancanti, 325.267 non hanno precedenti osservati nella finestra. Su 462.133 celle future mancanti, 456.860 non hanno precedenti osservati né in history né nel prefisso. Il forward fill non ricostruisce un sensore mai osservato (il preprocessing non applica forward fill alla pioggia). Le celle sono esposizioni finestra-giorno, non giorni indipendenti.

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

Non emerge miglioramento pooled con gap storici, maschere o run nei probe lineari; non è una prova contro GRU-D o contro le maschere in generale. Tutti i modelli vedono lead, e l'imputazione può codificare missingness implicitamente. L’ablation del decadimento isola il decay dei VI mantenendo celle/maschere/delta-time; GRU Compact confronta rappresentazione compatta e capacità insieme. Stress test sensori e ablation esplicita delle mask meteo sono estensioni, non parte del budget principale.

## 6. Eterogeneità climatica e geografica [5]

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

## 7. Predictability e baseline [6]

I medesimi fold diagnostici sono suddivisi ulteriormente: nel train di ciascun fold si riserva circa il 20% delle aree tramite ordinamento hash deterministico (seed 42). Subfit e calibration per area disgiunta. Nel temporale tutte le finestre subfit/cal precedono il test. Le quote di finestre differiscono perché la reservation è per area. È un protocollo diverso dai probe con training sul fold intero e dal manifest definitivo.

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

History migliora MAE in 66/76 aree spatial, 49/65 temporal; weather in 65/76 e 44/65. Conclusione: la baseline statistica è necessaria; non si può dedurre che una rete neurale la superi. La valutazione finale adotta bootstrap appaiato e seed indipendente 2026.

## 8. Implicazioni per la progettazione dei modelli

Le evidenze supportano le seguenti scelte, senza dimostrare la superiorità di un modello:

| Risultato osservato | Conseguenza per il progetto |
|---|---|
| Finestre sovrapposte, aree e periodi sbilanciati | Split per area e tempo, confronti appaiati, macro-area e bootstrap per area; nessuna deduplicazione automatica del benchmark |
| Acquisizioni irregolari, lead variabili e VI mancanti | Rappresentazioni giornaliera e compatta; conservazione dei gap, delle maschere e del lead fisico |
| Meteo perturbato e lacune spesso a blocchi | Imputazione causale e maschere; nessuna ricostruzione del rumore o clipping indiscriminato |
| Persistenza forte, trend semplice debole, correlazione tra indici | Baseline Persistence/Ridge e teste neurali residuali con output distinti |
| Informazione calendariale e meteorologica non uniformemente trasferibile | Ablation del calendario e del meteo futuro |
| Probe lineari con gap e missingness senza vantaggio sistematico | Ablation del decadimento; nessuna esclusione a priori di CNN-GRU-D |
| Sottocopertura ai lead lunghi e divergenza tra pooled e macro-area | Diagnostiche per lead, area, code e copertura; calibrazione riservata |
| Specializzazione climatica non robusta tra popolazioni | Modelli generali obbligatori; eventuale fine-tuning Csa/Dfb esplorativo |

Le architetture e le baseline effettivamente implementate sono descritte in [Modelli e architetture](models.md). Il [protocollo sperimentale](experiments.md) documenta le quattro ablation di rimozione, l’intervento additivo A5 InfoNCE, i criteri di confronto e il budget effettivo. La reservation originaria era per area; il [manifest definitivo](data.md) dopo crop60 usa un taglio temporale e hashing per finestra per selection/calibration, indipendente dal seed della rete. Le popolazioni restano fisse nel confronto multi-seed, ma le due reservation possono essere temporalmente dipendenti. Le analisi originarie precedono la reservation definitiva: le validation interne sono già state descritte e non sono test completamente vergini.

## 9. Limiti

Le osservazioni sono condizionate al dataset e alla singola divisione temporale diagnostica. Finestre sovrapposte, confondenti geografici e climatici, probe lineari su aggregati e numero limitato di aree impediscono interpretazioni causali o conclusioni definitive sulla generalizzazione. Le covariate future sono quelle perturbate fornite dal benchmark, non previsioni meteorologiche operative indipendentemente validate. Le baseline EDA e quelle della campagna non usano esattamente lo stesso protocollo di training/calibrazione: gli score non vanno confrontati direttamente. I conteggi divergenti del dataset richiedono chiarimento dei docenti. Le convenzioni MASE/CRPS e il formato Hidden etichettato sono stati chiariti; vedere [esperimenti](experiments.md) e [dati](data.md). Nessuna valutazione ufficiale dei modelli è stata utilizzata per scegliere le architetture.

## 10. Provenienza e riproduzione

Le tabelle numeriche qui riportate sono riprese dagli export originali, con repliche degli audit su Mac e Linux registrate nei log di lavoro. Questa revisione editoriale non ricalcola i risultati. Gli script di analisi sono in [`scripts/eda/`](../scripts/eda/); gli export storici completi non risultano tracciati nel main esaminato. Il registro dettagliato delle 44 evidenze e le fonti archivistiche originali restano consultabili nella [versione precedente del documento](https://github.com/andreanoce/vegetation_forecasting-gruppo4/blob/4eee02b5d14167d80380a1e583eb8f7f45923b75/docs/eda.md).

| Fonte | Analisi riproducibile | Output principali |
|---|---|---|
| [1] | [`eda_a521.py`](../scripts/eda/eda_a521.py) — struttura e distribuzioni | summary, distribution, mask/domain checks, block_proxy, climate/area/year/month counts, windows |
| [2] | [`eda_a522.py`](../scripts/eda/eda_a522.py) — dinamiche temporali | exact_lags, forecast_by_step/elapsed, seasonality_2018, cross_index |
| [3] | [`eda_a523.py`](../scripts/eda/eda_a523.py) — covariate | metrics_overall e per fold/step/lead/area, weather_correlations, temporal_month |
| [4] | [`eda_a524.py`](../scripts/eda/eda_a524.py) — irregolarità e missingness | gap, missingness, probe |
| [5] | [`eda_a525.py`](../scripts/eda/eda_a525.py) — eterogeneità geografica/climatica | climate support, quote varianza, probe_strata e aggregazioni |
| [6] | [`eda_a526.py`](../scripts/eda/eda_a526.py) — baseline e prevedibilità | metrics, quantile_bank, trend_coefficients, strata, paired_area_bootstrap |

Da root, con l'ambiente attivo e `GREENEARTHNET_DATA_DIR` impostata sul dataset fidato. I comandi seguenti sono riferimenti storici; non ripetere l’EDA per la consegna:

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
EDA_OUT="runs/eda_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EDA_OUT"
for n in 1 2 3 4 5 6; do
  python "scripts/eda/eda_a52${n}.py" --data "$GREENEARTHNET_DATA_DIR" --out "$EDA_OUT/a52${n}" || break
done
```

Gli script accettano anche `PROJECT.zip` come `--data`. I verificatori separati `verify_a52*.py` citati nelle revisioni storiche non risultano presenti nel main esaminato; non sono quindi inclusi nel comando corrente. Gli export completi originali rimangono nel materiale storico del gruppo. Gli script attuali espongono `--data` e `--out`; la riproduzione esatta delle popolazioni e delle metriche storiche richiede la revisione e lo snapshot originari. Gli script conservano i nomi originali per garantire la riproducibilità. I nuovi output non devono sovrascrivere quelli precedenti. Nessun dato grezzo, inventario finestra o archivio completo è versionato.

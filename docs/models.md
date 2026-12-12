# Modelli e architetture

**Forecasting Vegetation Health from Satellite Time Series · Gruppo 4**

Confrontiamo modelli statistici e reti neurali per prevedere tre indici vegetativi alle successive tre acquisizioni satellitari. La persistenza e l'informazione contenuta nella storia degli indici costituiscono riferimenti competitivi, come emerge dall'[analisi esplorativa](eda.md). L'obiettivo è verificare se una maggiore complessità porti un beneficio misurabile, non assumere a priori la superiorità di una rete.

## 1. Baseline statistiche

| Riferimento | Implementazione | Tipo |
|---|---|---|
| Persistence | `persistence` | Puntuale |
| Persistence empirica | `persistence_prob` | Probabilistico |
| Ridge History | `ridge_history_point` | Puntuale |
| Ridge History OOF | `ridge_history_oof` | Probabilistico |
| Ridge History calibrata | `ridge_history_calibrated` | Probabilistico, banca calibration |
| Ridge Weather Future | `ridge_weather_future_point` | Puntuale, diagnostico |

La persistenza utilizza l'ultima osservazione disponibile per ciascun indice; la variante probabilistica aggiunge i quantili empirici dei residui stimati sulle sole finestre fit, per step e indice. Le baseline non vengono adattate ai test ufficiali. Il [report EDA](eda.md) riguarda il precedente split: le sue stime non sono le banche residuali della campagna corrente.

La Ridge History stima la variazione rispetto all'ultimo valore osservato. Per ciascuna delle nove coppie step/indice utilizza una regressione separata, con 12 feature: i nove valori vegetativi storici, i due gap tra acquisizioni e il lead effettivo. La variante meteo utilizza 60 feature complessive: alle 12 della storia si aggiungono 32 quote di missingness e 16 medie delle variabili meteorologiche future. Le statistiche derivano da quattro segmenti (history prima degli ultimi cinque giorni, ultimi cinque giorni storici, future fino al target, ultimi cinque giorni di quel prefisso); nessuna feature usa VI futuri, calendario, coordinate, clima o nubi.

La regressione lavora in scala originale, standardizza le feature nel solo fit (imputazione media; deviazione standard minima gestita dal codice), usa intercetta non penalizzata e penalità Ridge `0.001 * N_valid` per step/indice. In assenza totale di osservazioni storiche di un indice, ricorre alla media dei target validi del fit. La versione OOF (out-of-fold) stima i residui in tre fold spaziali bilanciati per numerosità delle aree: ogni residuo deriva da un modello allenato sulle altre aree. I quantili empirici 0.1/0.5/0.9 dei residui sono poi aggiunti alla previsione puntuale del modello allenato sul fit completo. La mediana può spostarsi. La banca OOF è distinta dalla successiva banca di calibrazione riservata; non garantisce una copertura prefissata.

### Fallback in assenza dell'anchor (R1-024)

| Endpoint | Anchor presente | Anchor mancante per un VI |
|---|---|---|
| Persistence point | Ultimo valore | Media target del fit fornita dallo scaler nella campagna |
| Persistence probabilistica | Ultimo valore + quantili dei residui fit | Media target dello scaler fit-only + gli stessi offset step/indice |
| Ridge point | Anchor + regressione residuale | Media dei target dichiarati validi del fit, calcolata dalla Ridge |
| Ridge OOF / Ridge calibrata | Punto Ridge + offset della banca appropriata | Fallback puntuale: q10=q50=q90, senza offset |

Le banche Persistence e Ridge sono stimate con anchor finita; la Persistence applica gli offset anche al fallback, mentre Ridge non attribuisce a quei casi una distribuzione stimata condizionatamente all'anchor. La media Ridge usa i target validi del fit, non un valore futuro del campione in inferenza. Il costruttore Persistence consente fallback espliciti e ha default diagnostici; nella campagna sono passate le medie dello scaler fit-only. Le differenze possono influenzare copertura e ampiezza nelle finestre senza anchor. Il limite viene documentato, non eliminato; non si modificano i fallback, non si assume equivalenza probabilistica e non se ne certifica l'incidenza sullo snapshot reale.

Le baseline puntuali ripetono il valore nei tre slot per compatibilità con l'interfaccia. Non sono distribuzioni predittive: nelle tabelle comparative le metriche probabilistiche sono N/A.

Sorgenti: [`src/evaluation/baselines.py`](../src/evaluation/baselines.py), [`src/evaluation/ridge.py`](../src/evaluation/ridge.py).

## 2. Architetture neurali

| Modello | Rappresentazione | Componenti principali | Parametri di riferimento |
|---|---|---|---:|
| CNN-GRU-D | Giornaliera | CNN causali, GRU con decadimento, GRU decoder | 182.898 |
| TFT | Giornaliera | Selezione delle variabili, LSTM, attention causale | 366.996 |
| GRU Compact | Per acquisizione | GRU encoder e decoder | 39.660 |
| TSMixer | Per acquisizione | Mixing temporale causale e mixing delle feature | 75.492 |
| TCN-Delay | Giornaliera | Convoluzioni causali con ritardi apprendibili (DCLS) | 59.202 |

I conteggi di riferimento dipendono dalle configurazioni base; i cinque conteggi sono stati verificati costruendo le reti con uno scaler sintetico nella copia di revisione R.5, senza training. I conteggi effettivi e quelli addestrabili sono registrati dal trainer per ricetta. M1 ha incluso C/T/G/M/D: TCN-Delay è la famiglia D dall'amendment A.1. I conteggi dei run effettivi e delle configurazioni definitive sono in [esperimenti](experiments.md). Tutte le reti restituiscono i quantili delle tre variabili per i tre orizzonti. Le teste predicono un delta rispetto all'anchor nella scala target (zero normalizzato in assenza di un VI), con due semilarghezze ottenute mediante softplus. La funzione comune [`ordered_quantiles`](../src/modeling/quantiles.py) produce `[mediana - softplus(lo), mediana, mediana + softplus(hi)]`; lo schema e l'ordine dei quantili sono comuni. La loss comune è la pinball loss sui target validi e sui tre quantili. L'inversa della normalizzazione è applicata dall'evaluator, non due volte.

### CNN-GRU-D

Due convoluzioni temporali causali con kernel 5 e campo ricettivo di 9 giorni estraggono informazioni dalle 18 covariate (anche nubi e calendario); i pesi sono condivisi fra history e future, elaborati separatamente. L'encoder GRU-D elabora gli indici vegetativi, le maschere osservate e il tempo trascorso dall'ultima osservazione. Il decadimento dell'input e dello stato nascosto consente al modello di adattarsi a osservazioni mancanti e irregolari. Il peso di decadimento dell'input parte da 0.01, ma non è vincolato a rimanere positivo. Il decoder GRU elabora le covariate future e le teste leggono lo stato ai tre giorni target. Configurazione base: hidden 128, 64 canali CNN.

Codice: [`src/modeling/models/cnn_grud.py`](../src/modeling/models/cnn_grud.py).

### Temporal Fusion Transformer (TFT)

Versione semplificata senza covariate statiche, con embedding per variabile, reti di selezione delle variabili, encoder/decoder LSTM, attention causale e blocchi di gating. L'encoder rispetta le lunghezze reali; l'attention consente a ciascun giorno futuro di osservare la history reale e il future fino a quel giorno. Anche il TFT riceve maschere e tempo dall'ultima osservazione per i VI, ma non usa i decadimenti GRU-D. CNN-GRU-D e TFT ricevono covariate meteo imputate, non gli otto flag espliciti di missingness meteo dell'interfaccia daily. Le mappe di attention e i pesi di selezione (salvati per l'ultimo batch) non dimostrano relazioni causali. Configurazione base: hidden 64, una testa di attention.

Codice: [`src/modeling/models/tft.py`](../src/modeling/models/tft.py).

### GRU Compact

L'encoder elabora tre step storici da 30 feature e passa il proprio stato a un decoder di tre step da 35 feature future. I gap tra acquisizioni, le condizioni al giorno target, le medie meteorologiche e le frazioni di missingness sono conservati nelle feature compatte. Entrambe le GRU hanno hidden 64 nella configurazione di riferimento; tre teste lineari distinte per acquisizione producono i quantili residuali ordinati.

Il modello riduce sensibilmente il numero di parametri e la lunghezza delle sequenze. Il confronto con le reti giornaliere coinvolge però contemporaneamente rappresentazione, architettura e capacità: non isola l'effetto di una singola componente.

Codice: [`src/modeling/models/gru_compact.py`](../src/modeling/models/gru_compact.py).

### TSMixer

Usa gli stessi tre step storici da 30 feature e tre step futuri da 35 feature della GRU Compact. Proiezioni distinte, embedding di posizione e blocchi residuali di mixing temporale e delle feature elaborano sei step. Il mixing temporale ha maschere a blocchi: la history può vedere tutta la history, uno step futuro vede la history e gli step futuri fino a se stesso. Il feature mixing opera per step. Tre teste lineari distinte leggono i tre step futuri e l'anchor. Configurazione base M: hidden 64, 4 blocchi, feed-forward 128; capacità ridotta nel piano: hidden 32, 3 blocchi, feed-forward 64.

Codice: [`src/modeling/models/tsmixer.py`](../src/modeling/models/tsmixer.py).

**R1-026.** Il confronto tra CNN-GRU-D/TFT/TCN-Delay (daily) e GRU Compact/TSMixer (compact) confronta congiuntamente architettura, rappresentazione temporale, feature esplicite, aggregazione meteo e numero di parametri. Anche a parità di split, seed e budget non identifica causalmente l'effetto della sola architettura. Non si introducono ulteriori controlli fattoriali in questa fase.

### TCN-Delay (ritardi apprendibili)

La risposta della vegetazione al meteo è ritardata (la pioggia agisce sugli indici dopo giorni o settimane). In una TCN classica le posizioni dei tap sono fisse; qui ogni filtro ha 5 tap con posizione continua e apprendibile in [0, 30] giorni, resa differenziabile da un'interpolazione gaussiana sulla griglia giornaliera (Dilated Convolution with Learnable Spacings, Khalfaoui-Hassani et al., ICLR 2023). Le posizioni sono frazioni clamped in [0,1] moltiplicate per il ritardo massimo; ciascun tap usa una distribuzione gaussiana normalizzata sulla griglia intera, pesata da un coefficiente apprendibile. Non si interpreta un passo AdamW come uno spostamento deterministico in giorni.

History e future sono concatenate in un'unica timeline giornaliera (33 canali: 18 covariate, 8 flag meteo mancante, 3 VI storici, flag di acquisizione, giorni dall'ultima acquisizione, flag target, flag future). Nel future i VI sono zero. La convoluzione è causale: il giorno t vede solo i giorni ≤ t, e il padding del batch finisce in coda. Il primo strato è depthwise (2 filtri per variabile): i suoi ritardi sono leggibili per variabile. Seguono 3 blocchi residuali (LayerNorm, convoluzione a ritardi depthwise, MLP pointwise 64→128→64), con ritardo cumulato massimo di 120 giorni (121 posizioni giornaliere, inclusa quella corrente). Le teste leggono i tre giorni target come negli altri modelli.

`learned_delays()` esporta per ogni variabile il ritardo di picco del kernel e i tap; il main interattivo lo salva in `learned_delays.json`. Il picco è il massimo dell'energia del kernel del primo strato aggregata sui filtri della variabile; i tap sono coppie ritardo/peso ordinate per peso assoluto. Il limite di 30 giorni è per strato, non per l'intera rete, e non è un limite pari alla lunghezza reale della history: ritardi oltre i dati disponibili incontrano il padding sinistro. Il contesto effettivo comprende anche le covariate future già disponibili fino al target. I ritardi non sono stime causali fisiche, né una prova di utilità dei singoli tap.

Codice: [`src/modeling/models/tcn_delay.py`](../src/modeling/models/tcn_delay.py).

## 3. Ablation study

M2 ha confrontato quattro rimozioni singole e un intervento additivo (A5 InfoNCE), mantenendo partizioni, scaler, seed 42 e budget di training comuni; A5 modifica intenzionalmente la loss di training. Le prime due ablation riguardano CNN-GRU-D e TFT; calendario e meteo futuro sono rimossi sul migliore riferimento M1, CNN-GRU-D. `fixed_delays` è implementata ma non eseguita nella campagna. Le ablation sono a seed singolo.

| Intervento (`--ablation`) | Modello | Modifica effettiva |
|---|---|---|
| `no_decay` | CNN-GRU-D | Entrambi i fattori di decadimento sono fissati a 1; cella, maschere e log-gap rimangono. I parametri del decay sono congelati (182.380 addestrabili). |
| `no_attention` | TFT | Rimozione del blocco attention e del gate relativo, con bypass della query LSTM; VSN, LSTM, feed-forward e teste invariati (341.908 parametri). |
| `no_calendar` | Migliore riferimento | Giorno dell'anno e sei armoniche azzerati in tutte le viste, con relative maschere costanti. |
| `no_future_weather` | Stesso riferimento | Otto valori meteo futuri, maschere e aggregati meteo compact azzerati. Il meteo storico rimane. |
| `contrastive_aux` | TCN-Delay | Intervento additivo, non una rimozione: la loss di training diventa pinball + 0,1 · InfoNCE (ricetta A5 di M2, dettagli sotto). Teste di proiezione aggiunte: 67.971 parametri contro 59.202 del riferimento. |
| `fixed_delays` | TCN-Delay | Congela solo le posizioni iniziali dei tap (0, 7.5, 15, 22.5, 30 giorni nella configurazione base); i pesi del kernel e gli altri parametri continuano a essere appresi (57.912 parametri addestrabili nella configurazione base). Rimane l'interpolazione gaussiana: non equivale necessariamente a una TCN convenzionale con tap interi e dilatazione fissa. Non prevista fra le ablation M2 del piano. |

### Variante contrastiva `contrastive_aux` (A5)

Ispirata a CLIP: due rappresentazioni della stessa finestra vengono avvicinate in uno spazio comune, e allontanate da quelle delle altre finestre del batch, con la loss InfoNCE simmetrica sulla matrice di similarità N×N.

- **Lato meteo:** lo stato della TCN ai tre giorni target (dopo l'ultimo LayerNorm, la stessa rappresentazione letta dalle teste), proiettato da un MLP in 32 dimensioni.
- **Lato vegetazione:** la variazione dei tre indici rispetto all'ultimo valore osservato, con i flag di validità, proiettata da un MLP 6→64→32. Si usa la variazione e non il livello per non premiare la scorciatoia "riconosco stagione e luogo".
- **Coppie e negativi:** una coppia per step con almeno un indice valido. Non sono negativi gli altri step della stessa finestra e le finestre della stessa area con periodo sovrapposto (quasi duplicati). Restano negativi la stessa area in periodi diversi e le altre aree: escludere l'intera area spingerebbe a riconoscere l'area. Area e periodo arrivano nel batch come metadati e non entrano mai nel forward.
- **Valori fissati prima della campagna:** λ = 0,1, dimensione 32, temperatura iniziale 0,07 (apprendibile, con limite di scala 100 come in CLIP). Nessuna griglia su λ dentro M2.
- **Leakage:** i target entrano solo nella loss di training. In inferenza le proiezioni non vengono usate: le predizioni dipendono soltanto dalla rete principale e non richiedono target.
- **Confrontabilità:** a parità di seed la rete principale ha la stessa inizializzazione del riferimento (le proiezioni sono create dopo). La loss di validation, l'early stopping e la scelta del checkpoint usano la sola pinball; `history.json` registra a parte `aux_loss` e `aux_weight`.

L'ipotesi è che una rappresentazione del meteo legata alla risposta della vegetazione generalizzi meglio a zone e anni nuovi. A5 migliora la WIS di TCN-Delay sulla selection del 3,44%; TCN-Delay non è finalista, quindi l’effetto di InfoNCE su ID/OOD non è stato valutato. Senza confronto scientifico `fixed_delays` non è possibile isolare il contributo dei ritardi apprendibili. Dal menu interattivo, scegliendo TCN-Delay, si può addestrare la variante insieme al riferimento con la stessa ricetta e ottenere il confronto in `confronto_tcn_contrastive.csv` (indicativo, non sostituisce M2).

Codice: [`tcn_delay.py`](../src/modeling/models/tcn_delay.py) (`enable_contrastive`, `aux_loss`), [`losses.py`](../src/modeling/losses.py) (`info_nce`), [`training.py`](../src/modeling/training.py) (`run_epoch`).

Il masking avviene dopo il preprocessing, su copie dei tensori interessati. Rimuovere il calendario non elimina ogni possibile indizio stagionale; rimuovere il meteo futuro mantiene nubi, calendario e posizioni dei target. Non vengono combinate più ablation nella stessa ricetta. `--ablation none` mantiene le architetture di riferimento. Le ricette sono registrate nel checkpoint e non possono essere cambiate al reload.

Codice: [`src/modeling/ablations.py`](../src/modeling/ablations.py).

## 4. Ensemble e calibrazione

L'endpoint designato nel freeze è `ensemble_calibrated`. I checkpoint non calibrati sono quelli seed 42 delle configurazioni C_H3 (CNN-GRU-D, `no_calendar`, hidden 96, channels 48, kernel 5, 105.714 parametri) e G_H1 (GRU Compact, nessuna ablation, hidden 64, 39.660 parametri). Il totale è 145.374 parametri; servono due forward, non un modello ottenuto mediando i pesi. Non è stato eseguito un training aggiuntivo dell'ensemble.

Per ogni indice, acquisizione e quantile si media con pesi 0.5/0.5 il valore predetto dai due membri **dopo** la denormalizzazione. È una combinazione convessa di quantili (Vincentization), non una miscela delle CDF. L'ordine quantilico è preservato da pesi non negativi e somma unitaria. Le ablation rimangono quelle incorporate nelle ricette dei singoli checkpoint. Il checkpoint CNN ridotto ha il 42,20% di parametri in meno della corrispondente configurazione C_H1; a pari epoche e aggiornamenti il tempo di training non si è ridotto.

Dopo il freeze della selezione, i fattori dell'ensemble sono stimati per VI sulle 5.520 finestre calibration. Indicando con m la mediana, l=q10 e u=q90, si calcola per ciascun target valido il minimo moltiplicatore non negativo delle semilarghezze che include il target: max(0, (m-y)/(m-l), (y-m)/(u-m)). La statistica d'ordine ceil(0.8*n) fornisce il fattore k. L'intervallo diventa [m-k(m-l), m+k(u-m)]; q50 non cambia. Per l'ensemble i fattori NDVI/GNDVI/EVI sono rispettivamente 1.0579568148, 1.0367516279, 1.0789551735. Non si mediano le versioni individualmente calibrate e non si riapplicano i fattori. Il JSON congelato contiene pesi, membri, fattori e digest; vedere [architettura](architecture.md#3-evaluation-di-consegna).

La stessa procedura stima fattori separati per ciascuna finalista. Per Ridge History, invece, la variante calibrata usa la nuova banca dei residui sulla calibration (per indice e step), con coefficienti Ridge invariati ma mediana potenzialmente diversa. Questa variante ha peggiorato i risultati fuori campione rispetto alla Ridge OOF. L'80% è nominale; la procedura empirica non dimostra copertura conformale su dati dipendenti o fuori distribuzione. Nei test l'ensemble calibrato conserva undercoverage. Per metriche, confronto e limiti vedere [esperimenti](experiments.md).

Codice: [`ensemble.py`](../src/modeling/ensemble.py), [`calibration.py`](../src/modeling/calibration.py), [`final_workflow.py`](../src/protocol/final_workflow.py).

## 5. Specializzazione climatica (non eseguita)

M5 non è stata eseguita. L'EDA storica suggeriva una possibile utilità locale della specializzazione, ma non sostiene un routing climatico generalizzato. L'eventuale esperimento riguarda CNN-GRU-D per le classi Csa e Dfb, confrontando il modello generale, il fine-tuning, un aggiornamento generale a budget appaiato e il training da zero sulla classe. Il modello generale rimane il riferimento; nessuno specialista diventa automaticamente un endpoint ufficiale. I criteri di ammissibilità, budget e confronto sono nel [protocollo sperimentale](experiments.md).

## 6. Stato delle verifiche

R.4 attesta tutte e cinque le reti su CPU e MPS con fixture sintetiche, forward/backward, un aggiornamento AdamW e ripetizione a seed fissato. Le prove precedenti su dati reali e i reload delle tre reti originarie sono evidenze storiche. La campagna successiva ha effettivamente eseguito le cinque famiglie su CUDA/Tesla T4, con ablation, tuning e repliche. Non si dimostra equivalenza fra backend o determinismo globale. I finalisti sono CNN-GRU-D e GRU Compact; l’endpoint designato è l’ensemble calibrato. Il confronto delle reti daily e compact non isola l’architettura e il numero di parametri non dimostra un vantaggio di latenza. Vedere [esperimenti](experiments.md) per risultati, limiti e configurazioni definitive. Nessun nuovo training è previsto.

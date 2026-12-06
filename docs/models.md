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
| Ridge Weather Future | `ridge_weather_future_point` | Puntuale, diagnostico |

La persistenza utilizza l'ultima osservazione disponibile per ciascun indice; la variante probabilistica aggiunge i quantili empirici dei residui stimati sulle sole finestre fit, per step e indice. Le baseline non vengono adattate ai test ufficiali.

La Ridge History stima la variazione rispetto all'ultimo valore osservato. Per ciascuna delle nove coppie step/indice utilizza una regressione separata, con 12 feature: i nove valori vegetativi storici, i due gap tra acquisizioni e il lead effettivo. La variante meteo utilizza 60 feature complessive: alle 12 della storia si aggiungono 32 quote di missingness e 16 medie delle variabili meteorologiche future. Le statistiche derivano da quattro segmenti (history prima degli ultimi cinque giorni, ultimi cinque giorni storici, future fino al target, ultimi cinque giorni di quel prefisso); nessuna feature usa VI futuri, calendario, coordinate, clima o nubi.

La regressione lavora in scala originale, standardizza le feature nel solo fit (imputazione media; deviazione standard minima gestita dal codice), usa intercetta non penalizzata e penalità Ridge `0.001 * N_valid` per step/indice. In assenza totale di osservazioni storiche di un indice, ricorre alla media dei target validi del fit. La versione OOF (out-of-fold) stima i residui in tre fold spaziali bilanciati per numerosità delle aree: ogni residuo deriva da un modello allenato sulle altre aree. I quantili empirici 0.1/0.5/0.9 dei residui sono poi aggiunti alla previsione puntuale del modello allenato sul fit completo. La mediana può spostarsi. La banca OOF è distinta dalla successiva banca di calibrazione riservata; non garantisce una copertura prefissata.

Le baseline puntuali ripetono il valore nei tre slot per compatibilità con l'interfaccia. Non sono distribuzioni predittive: nelle tabelle comparative le metriche probabilistiche sono N/A.

Sorgenti: [`src/Eval/baselines.py`](../src/Eval/baselines.py), [`src/Eval/ridge.py`](../src/Eval/ridge.py).

## 2. Architetture neurali

| Modello | Rappresentazione | Componenti principali | Parametri di riferimento |
|---|---|---|---:|
| CNN-GRU-D | Giornaliera | CNN causali, GRU con decadimento, GRU decoder | 182.898 |
| TFT | Giornaliera | Selezione delle variabili, LSTM, attention causale | 366.996 |
| GRU Compact | Per acquisizione | GRU encoder e decoder | 39.660 |
| TCN-Delay | Giornaliera | Convoluzioni causali con ritardi apprendibili (DCLS) | 59.202 |

I conteggi sono stati verificati con le configurazioni base. Tutte le reti restituiscono i quantili delle tre variabili per i tre orizzonti. Le teste predicono un delta rispetto all'ultimo valore vegetativo nella scala target, con due semilarghezze ottenute mediante softplus, così che i quantili siano ordinati per costruzione. La loss comune è la pinball loss sui target validi e sui tre quantili. L'inversa della normalizzazione è applicata dall'evaluator, non due volte.

### CNN-GRU-D

Due convoluzioni temporali causali con kernel 5 e campo ricettivo di 9 giorni estraggono informazioni dalle 18 covariate (anche nubi e calendario); i pesi sono condivisi fra history e future, elaborati separatamente. L'encoder GRU-D elabora gli indici vegetativi, le maschere osservate e il tempo trascorso dall'ultima osservazione. Il decadimento dell'input e dello stato nascosto consente al modello di adattarsi a osservazioni mancanti e irregolari. Il peso di decadimento dell'input parte da 0.01, ma non è vincolato a rimanere positivo. Il decoder GRU elabora le covariate future e le teste leggono lo stato ai tre giorni target. Configurazione base: hidden 128, 64 canali CNN.

Codice: [`Modelli/cnn_grud.py`](../Modelli/cnn_grud.py).

### Temporal Fusion Transformer (TFT)

Versione semplificata senza covariate statiche, con embedding per variabile, reti di selezione delle variabili, encoder/decoder LSTM, attention causale e blocchi di gating. L'encoder rispetta le lunghezze reali; l'attention consente a ciascun giorno futuro di osservare la history reale e il future fino a quel giorno. Anche il TFT riceve maschere e tempo dall'ultima osservazione per i VI, ma non usa i decadimenti GRU-D. Entrambe le reti giornaliere ricevono covariate meteo imputate, non gli otto flag espliciti di missingness meteo dell'interfaccia daily. Le mappe di attention e i pesi di selezione (salvati per l'ultimo batch) non dimostrano relazioni causali. Configurazione base: hidden 64, una testa di attention.

Codice: [`Modelli/tft.py`](../Modelli/tft.py).

### GRU Compact

L'encoder elabora tre step storici da 30 feature e passa il proprio stato a un decoder di tre step da 35 feature future. I gap tra acquisizioni, le condizioni al giorno target, le medie meteorologiche e le frazioni di missingness sono conservati nelle feature compatte. Entrambe le GRU hanno hidden 64 nella configurazione di riferimento; tre teste lineari distinte per acquisizione producono i quantili residuali ordinati.

Il modello riduce sensibilmente il numero di parametri e la lunghezza delle sequenze. Il confronto con le reti giornaliere coinvolge però contemporaneamente rappresentazione, architettura e capacità: non isola l'effetto di una singola componente.

Codice: [`Modelli/gru_compact.py`](../Modelli/gru_compact.py).

### TCN-Delay (ritardi apprendibili)

La risposta della vegetazione al meteo è ritardata (la pioggia agisce sugli indici dopo giorni o settimane). In una TCN classica le posizioni dei tap sono fisse; qui ogni filtro ha 5 tap con posizione continua e apprendibile in [0, 30] giorni, resa differenziabile da un'interpolazione gaussiana sulla griglia giornaliera (Dilated Convolution with Learnable Spacings, Khalfaoui-Hassani et al., ICLR 2023). Le posizioni sono parametrizzate come frazione del ritardo massimo, così che si spostino a una velocità utile con lo stesso ottimizzatore degli altri modelli.

History e future sono concatenate in un'unica timeline giornaliera (33 canali: 18 covariate, 8 flag meteo mancante, 3 VI storici, flag di acquisizione, giorni dall'ultima acquisizione, flag target, flag future). Nel future i VI sono zero. La convoluzione è causale: il giorno t vede solo i giorni ≤ t, e il padding del batch finisce in coda. Il primo strato è depthwise (2 filtri per variabile): i suoi ritardi sono leggibili per variabile. Seguono 3 blocchi residuali (LayerNorm, convoluzione a ritardi depthwise, MLP pointwise 64→128→64), con campo ricettivo massimo di 120 giorni. Le teste leggono i tre giorni target come negli altri modelli.

`learned_delays()` esporta per ogni variabile il ritardo di picco del kernel e i tap; il main interattivo lo salva in `learned_delays.json`. Questi ritardi descrivono ciò che la rete usa, non una relazione causale, e non possono superare la lunghezza reale della history (mediana 11 giorni).

Codice: [`Modelli/tcn_delay.py`](../Modelli/tcn_delay.py).

## 3. Ablation study

Si rimuove una sola componente alla volta, mantenendo partizioni, scaler, seed, loss e budget di training comuni. Le prime due ablation riguardano le rispettive architetture; le altre due si applicano allo stesso migliore riferimento del confronto iniziale, non al vincitore di uno smoke test.

| Intervento (`--ablation`) | Modello | Modifica effettiva |
|---|---|---|
| `no_decay` | CNN-GRU-D | Entrambi i fattori di decadimento sono fissati a 1; cella, maschere e log-gap rimangono. I parametri del decay sono congelati (182.380 addestrabili). |
| `no_attention` | TFT | Rimozione del blocco attention e del gate relativo, con bypass della query LSTM; VSN, LSTM, feed-forward e teste invariati (341.908 parametri). |
| `no_calendar` | Migliore riferimento | Giorno dell'anno e sei armoniche azzerati in tutte le viste, con relative maschere costanti. |
| `no_future_weather` | Stesso riferimento | Otto valori meteo futuri, maschere e aggregati meteo compact azzerati. Il meteo storico rimane. |
| `fixed_delays` | TCN-Delay | Posizioni dei tap congelate alla griglia uniforme iniziale (0, 7.5, 15, 22.5, 30 giorni); pesi invariati (57.912 addestrabili). Fuori dal piano M0-M4. |

Il masking avviene dopo il preprocessing, su copie dei tensori interessati. Rimuovere il calendario non elimina ogni possibile indizio stagionale; rimuovere il meteo futuro mantiene nubi, calendario e posizioni dei target. Non vengono combinate più ablation nella stessa ricetta. `--ablation none` mantiene le architetture di riferimento. Le ricette sono registrate nel checkpoint e non possono essere cambiate al reload.

Codice: [`Modelli/ablations.py`](../Modelli/ablations.py).

## 4. Specializzazione climatica (opzionale)

L'EDA suggerisce una possibile utilità locale della specializzazione, ma non sostiene un routing climatico generalizzato. L'eventuale esperimento riguarda CNN-GRU-D per le classi Csa e Dfb, confrontando il modello generale, il fine-tuning, un aggiornamento generale a budget appaiato e il training da zero sulla classe. Il modello generale rimane il riferimento; nessuno specialista diventa automaticamente un endpoint ufficiale. I criteri di ammissibilità, budget e confronto sono nel [protocollo sperimentale](experiments.md).

## 5. Stato delle verifiche

Le tre architetture e le quattro ablation sono state implementate e verificate con test automatici, training diagnostici e reload esatto sul medesimo backend MPS. I conteggi dei parametri sono effettivi. La campagna completa deve ancora determinare accuratezza, robustezza, costo computazionale e utilità delle singole componenti. Non è stato scelto un modello vincitore.

# Dataset e preprocessing

**Forecasting Vegetation Health from Satellite Time Series · Gruppo 4**

Il progetto utilizza il dataset distribuito per il corso, derivato da GreenEarthNet. L'unità di analisi è una finestra temporale: dalle tre acquisizioni satellitari storiche senza nubi e dalle covariate disponibili si prevedono NDVI, GNDVI ed EVI per le tre acquisizioni successive. Le acquisizioni sono irregolari; la sequenza meteorologica è giornaliera. I dati derivano da GreenEarthNet, con Sentinel-2 e meteo giornaliero E-OBS; gli indici sono aggregati sui pixel agricoli validi. Le tre acquisizioni future corrispondono indicativamente a due settimane, non a tre giorni consecutivi. I modelli non ricevono immagini multispettrali.

## 1. Organizzazione dei dati

I dati non sono inclusi nel repository. La root si configura tramite `GREENEARTHNET_DATA_DIR` oppure con una directory locale `DATA/`:

```text
DATA/
├── train_multi_output_clear_sky/
├── val_chopped_multi_output_clear_sky/
├── ood-s_chopped_multi_output_clear_sky/
└── ood-t_chopped_multi_output_clear_sky/
```

Il train ufficiale contiene 104.699 finestre. I conteggi seguenti provengono dal manifest E.1 usato nella campagna conclusa e dalla ricostruzione delle partizioni nel pacchetto analitico del 12 dicembre; non dalla precedente EDA. Il manifest attesta le assegnazioni, non l’identità numerica byte per byte degli NPZ. Come comunicato dai docenti, nel solo TRAIN si usano le finestre delle 31 aree con terreno coltivabile pari o superiore al 60% (elenco in [`configs/train_tiles_crop60.txt`](../configs/train_tiles_crop60.txt)) e circa il 20% di queste finestre è la validation interna. I docenti non specificano come sia scelto il 20%: il gruppo usa una validation **temporale**, più vicina al compito di previsione e senza sovrapposizioni con il fit. Il fit contiene le finestre che terminano prima del 6 maggio 2019; la validation quelle che iniziano dal 13 maggio 2019 (11.011 finestre, 19,9% delle 55.298 filtrate); le finestre a cavallo del taglio sono escluse. La validation è divisa a metà: la selection serve per early stopping e scelta degli iperparametri, la calibration per gli intervalli predittivi dopo la selezione.

| Partizione | Finestre | Aree | Utilizzo |
|---|---:|---:|---|
| Fit | 40.408 | 30 | Stima di scaler, baseline e pesi |
| Selection | 5.491 | 28 | Early stopping, scelta di modelli e configurazioni |
| Calibration | 5.520 | 28 | Intervalli predittivi dopo la selezione |
| Escluse | 53.280 | 76 | Aree fuori elenco (49.401) e finestre a cavallo del taglio (3.879) |
| **Train ufficiale** | **104.699** | — | |

Le aree non vanno sommate fra partizioni: la stessa area contribuisce al fit con il periodo storico e alla validation con quello recente. Tre aree (30UXD, 31TCN, 33VWE) hanno dati solo nel periodo del fit; 34TFP solo in quello della validation, e con essa la classe Dfa. Selection e calibration sono divise per finestra con SHA-256 di (seed 42, salt `calibration`, nome del file di area, indice), identico su ogni macchina e indipendente dai seed dei modelli (`src/preprocessing/splitting.py`). I nomi e gli ID esatti delle partizioni sono registrati in [`configs/split_manifest.json`](../configs/split_manifest.json); il subset seed 2026 dei sottoinsiemi diagnostici è indipendente dai seed dei modelli.

| Split ufficiale | Finestre nello snapshot | Scopo |
|---|---:|---|
| ID (`val_id`) | 3.336 | Valutazione in-distribution |
| OOD-S (`ood_s`) | 25.576 | Generalizzazione spaziale |
| OOD-T (`ood_t`) | 6.511 | Generalizzazione temporale |

Questi conteggi sono quelli dello snapshot effettivamente valutato. La traccia riportava 55.338 finestre crop60, 3.336 ID, 25.619 OOD-S e 6.512 OOD-T; lo snapshot contiene rispettivamente 55.298, 3.336, 25.576 e 6.511. Le discordanze non dimostrano corruzione e richiedono chiarimento con i docenti. Il filtro crop60 non si applica ai test. Gli split ufficiali sono rimasti immutati. La scelta dei modelli e la calibrazione hanno utilizzato esclusivamente il TRAIN. Vedere il [protocollo sperimentale](experiments.md).

### Dipendenza e limiti della reservation

Le 5.491 finestre selection e le 5.520 calibration sono disgiunte per ID, non necessariamente indipendenti. Nell'audit strutturale E.1 sono stati riportati 2.192 gruppi CSV condivisi, 3.989 coppie selection/calibration sovrapposte e 1.984 coppie con target calibration nella history selection. Sono evidenze strutturali da metadati: non dimostrano un leakage numerico. La sovrapposizione statistica rimane una questione metodologica, non un problema risolto dal solo hashing. L’audit strutturale E.1 riportava 29 chiavi temporali crop60 coincidenti con ID, nessuna nel fit. La ricostruzione successiva (archivio analitico, `partition_reconstruction.json`) riporta 55 corrispondenze di righe selection–ID e 44 calibration–ID; sono righe appaiate, non necessariamente chiavi distinte. I controlli numerici esportati non rilevano input identici, né coppie input/target identiche fra fit, selection o calibration e gli split ufficiali. Nello snapshot ufficiale risultano collisioni di chiavi di metadati per 709/5.219/1.286 finestre ID/OOD-S/OOD-T, ma nessun duplicato numerico esatto entro split e nessun gruppo con input ammessi identici e target differenti (`duplicate_checks.json`). Il controllo `snapshot_checks.json` ha appaiato tutte le finestre ufficiali con lo snapshot, verificando ID, target, maschere, anchor, clima e lead. OOD-S non dispone di etichette climatiche informative. L’identità spaziale e l’assenza di ogni possibile dipendenza non sono dimostrate. Non deduplicare o cambiare gli split sulla base di queste evidenze.

L'[EDA storica](eda.md) precede il manifest crop60: fit 81.476, val_s 4.209, val_t 12.504 ed escluse 6.510. La precedente reservation per area non corrisponde alla divisione corrente per finestra. Le popolazioni analizzate possono sovrapporsi a quelle ora riservate. Le 44 evidenze restano consultabili senza ricalcolo e non rendono la calibration indipendente o vergine.

### Nomi usati dall'API

`GreenEarthNetDataset(split="train")` restituisce il fit; `train_val` restituisce la validation interna completa (11.011 finestre), prima della separazione selection/calibration, che si ottiene da `dataset.partitions`. Il runner sperimentale usa `split_fixed_validation` e il manifest per separare i due subset; durante il training valuta soltanto la selection sotto il nome `train_val`. Il Dataset integrale non va usato come validation di training. Gli split noti si risolvono nelle rispettive directory ufficiali; `custom` è riservato ai dati esterni e non può essere usato come fit arbitrario.

## 2. Formato e controllo dei dati in ingresso

Le finestre ufficiali sono contenute in file NPZ accompagnati da metadati JSON. I campi principali sono `history`, `future`, le relative maschere e timeline, `target`, `target_mask`, `future_target_positions`, `target_timestamps` e `climate`. L'ordine delle 21 colonne è definito in [`src/config.py`](../src/config.py):

- 8 variabili meteorologiche: vento, umidità, radiazione solare, precipitazioni, pressione, temperatura media, minima e massima;
- 3 variabili relative a nubi e ombre;
- 7 variabili calendariali: giorno dell'anno e tre coppie di armoniche Fourier;
- 3 indici vegetativi storici: NDVI, GNDVI ed EVI.

Le maschere originali usano `True` per i valori mancanti. I controlli verificano coerenza con la finitezza dei valori, ordine delle colonne, metadati, date giornaliere consecutive, tre acquisizioni storiche valide per almeno un indice e tre posizioni future intere, distinte, crescenti e corrispondenti alle date target. L'ultima posizione target coincide con l'ultimo giorno futuro. Non vengono corretti artificialmente timestamp, posizioni o valori perturbati.

I modelli utilizzano solo le 18 covariate future consentite, già perturbate nel benchmark. Il campo `future_noise` non viene letto e gli indici vegetativi futuri non sono input del modello. Gli NPZ con object array richiedono pickle: caricare esclusivamente dati attendibili.

## 3. Normalizzazione e valori mancanti

Si applica la trasformazione

$$z=\operatorname{arcsinh}\left(\frac{x-\mu}{\sqrt{\sigma^2+10^{-5}}}\right).$$

Le statistiche delle feature e dei target sono distinte. Lo scaler sperimentale è stato stimato sulle sole 40.408 finestre fit, usando le osservazioni valide non imputate (history e covariate future ammesse), varianza di popolazione e accumulo incrementale in float64. Giorni ripetuti in più finestre contribuiscono più volte. Lo scaler ufficiale è disponibile come alternativa diagnostica, non è il riferimento della campagna. Il digest fit-ID vincolante dello scaler è `d48586f508c726ce334598dcaa81f2c4955a9b41d84f122d1e32e7e0e7ba9e1c`. Il supporto atteso dei target fit è 40.408 x 3 x 3 = 363.672; lo scaler congelato registra 121.224 target per ciascun VI e la ricostruzione numerica già eseguita conferma 363.672 target validi, 49.419 in selection e 49.680 in calibration. Questi controlli non equivalgono a una nuova stima indipendente dello scaler o a una certificazione universale del dataset.

L'imputazione è causale: per gli indici storici e le sette variabili meteo continue si riutilizza l'ultima osservazione valida; il meteo può propagarsi dalla history al future. Pioggia e nubi mancanti assumono zero nella scala normalizzata, così come le lacune iniziali senza osservazioni precedenti. Zero normalizzato equivale alla media nella scala originale, non a zero fisico. Le maschere conservano l'informazione sulla missingness; i target mancanti sono esclusi dalla loss e dalle metriche. Il dropout di meteo e clima è disabilitato nel protocollo comune.

Lo stesso scaler è riutilizzato per training, selezione, calibrazione e inferenza. Il JSON e i checkpoint ne conservano statistiche, conteggi e provenienza fit. L'inversa non applica clipping; usare `target_axis=-1` per i target `(B,3,3)` e `target_axis=-2` per le predizioni `(B,3,3,3)`.

## 4. Interfaccia comune dei modelli

Il preprocessing produce due rappresentazioni: sequenze giornaliere di lunghezza variabile per CNN-GRU-D, TFT e TCN-Delay, e tre step di acquisizione per GRU Compact e TSMixer. Le feature compatte future aggregano soltanto l'intervallo fino al target corrente incluso.

| Chiave | Shape per finestra | Contenuto |
|---|---|---|
| `history_seq` | `(T_h,31)` | 18 covariate, 3 VI, flag clear-sky, età /10, 8 flag meteo mancante |
| `future_seq` | `(T_f,28)` | 18 covariate, flag target, giorni dall'ultima acquisizione /15, 8 flag meteo mancante |
| `hist_clear_steps` | `(3,30)` | 18 covariate, 3 VI, 8 flag meteo mancante, gap /10 (primo zero) |
| `future_step_features` | `(3,35)` | 18 covariate al target, 8 medie meteo osservate normalizzate, 8 frazioni missing, durata intervallo /10 |
| `history_observed_mask` | `(T_h,21)` | Bool: True = osservato |
| `future_observed_mask` | `(T_f,18)` | Bool: True = osservato |
| `history_clear_positions` | `(3,)` | Indici delle acquisizioni storiche, int64 |
| `future_target_positions` | `(3,)` | Indici delle acquisizioni future, int64 |
| `last_clear_target_raw` | `(3,)` | Ultimo valore osservato per VI; NaN se assente |
| `last_clear_target_norm` | `(3,)` | Stesso riferimento, nella scala dei target; zero se assente |
| `climate_idx` | scalare | Classe climatica int64 (0 = unknown) |
| `is_spatial_val` | scalare | Bool, sempre falso: nessuna validation spaziale nel protocollo attuale |
| `target_raw`, `target_norm` | `(3,3)` | Target nelle due scale, zero dove non validi |
| `target_valid` | `(3,3)` | Float binario: 1 = valido |
| `has_target` | scalare | Bool: presenza del campo target |

I valori numerici sono float32 salvo le eccezioni indicate. `collate_greenearthnet` costruisce i batch con padding a destra, a zero. `history_lengths` e `future_lengths` sono vettori int64 di lunghezza B; `history_valid_mask` e `future_valid_mask` sono booleane e identificano i giorni reali (True), mentre le maschere osservate sono False sul padding. Gli altri tensori sono impilati lungo il batch. L'adattatore di CNN-GRU-D e TFT usa i primi 21/18 canali e le maschere individuali; la maschera di padding dell'adattatore è la negazione della valid mask.

L'output comune ha shape `(B,3,3,3)`: batch, acquisizione futura, indice vegetativo, quantile (0.1, 0.5, 0.9). Le reti producono valori nella scala target normalizzata; le baseline producono valori nella scala originale. L'evaluator verifica forma, finitezza e ordine dei quantili e applica l'inversa quando necessario.

`model_inputs` in [`src/preprocessing/contracts.py`](../src/preprocessing/contracts.py) separa gli input ammessi da target, maschere di supervisione, identificativi e appartenenza alla validation. Questi ultimi non entrano nel forward. `IndexedDataset` aggiunge `sample_ids` per mantenere l'allineamento delle predizioni con area, clima, target e date. Il preprocessing è lazy, i dati grezzi sono in RAM, la cache trasformata è opzionale; si consiglia inizialmente `num_workers=0`.

### Lead e gap: due origini temporali

Indicando con `history_end` l'ultimo giorno della history, con `last_clear` la data dell'ultima acquisizione con almeno un VI osservato e con `target_date` la data prevista, il lead dell'evaluation avanzata e delle feature Ridge è `target_date - history_end = future_target_positions + 1` giorni. Il tempo dall'ultima acquisizione è invece `target_date - last_clear = lead + (history_end - last_clear)`. Coincidono solo se l'ultima acquisizione è nell'ultimo giorno della history. `future_seq` codifica quest'ultimo tempo diviso 15; la prima durata compact comprende anche il tratto finale della history, le successive i gap tra target, divisi 10. L'anchor per indice può essere precedente a `last_clear` se quell'indice non era osservato.

## 5. Provenienza e inferenza senza etichette

Gli identificativi posizionali sono univoci nello snapshot. La chiave semantica combina area, CSV, timeline storica e date target. Le collisioni semantiche degli split ufficiali non vengono deduplicate automaticamente. Gli hash degli ID attestano le assegnazioni, non l'integrità byte per byte di tutti i valori NPZ.

Il formato `custom` ammette future con 18 colonne e finestre senza target, se timeline e posizioni rispettano il contratto. Gli ingressi di inferenza escludono i membri target già in lettura; i file e i sidecar risolti sono controllati. Per gli NPZ custom numerici il pickle è disabilitato per default; `--trusted-npz` è ammesso solo per archivi object di provenienza verificata. Una maschera presente ha precedenza sui valori; in assenza di metadati si assume l'ordine ufficiale, senza poterlo certificare. Quando le etichette mancano, `has_target=False` e `target_valid=0`: i target segnaposto non possono essere valutati. La comunicazione docente del 4 dicembre 2026 indica che il test nascosto avrà lo stesso formato NPZ/JSON, con `target` e `target_mask`. Il dataset non è disponibile. L’ingresso `run_evaluation.py` legge le label separatamente per le metriche e usa il Dataset custom per l’inferenza; `final_protocol predict-hidden` è invece sola predizione. Vedere [architettura](architecture.md#3-evaluation-di-consegna).

La separazione fra partizioni è logica: il Dataset può caricare in memoria gli array completi di un file di area, ma durante la selezione non usa le etichette riservate per loss, metriche o fit. Le protezioni del runner non sono una sandbox contro accessi manuali al dataset.

Codice di riferimento: [`src/preprocessing/`](../src/preprocessing/), [`src/config.py`](../src/config.py), [`src/preprocessing/contracts.py`](../src/preprocessing/contracts.py), [`src/protocol/experiment_manifest.py`](../src/protocol/experiment_manifest.py). Per risultati esplorativi e verifiche: [EDA](eda.md) e [esperimenti](experiments.md).

# Decision Log

Il documento raccoglie le decisioni metodologiche e implementative rilevanti del progetto.

La primissima versione (Preprocessing Foundation), è dedicato al consolidamento dell'infrastruttura comune di preprocessing.

Le modifiche al codice e le relative decisioni sono registrate nello stesso commit.

---

## DL-001 — Centralizzazione della configurazione

**Data:** 1 Dicembre
**Componente:** Preprocessing

### Contesto

I parametri sperimentali erano distribuiti tra config.py e dataset.py.

### Decisione e motivazione

Centralizzare i parametri condivisi in config.py, distinguendo i requisiti della consegna dalle configurazioni sperimentali.

Mantenere provvisoriamente le date e le aree di validazione già definite, in attesa della verifica diagnostica del protocollo di splitting.

Mantenere la risoluzione portabile dei percorsi del dataset, senza percorsi personali nel codice.

### File coinvolti

- src/config.py
- src/Prep/dataset.py

---

## DL-002 — Disattivazione iniziale della data augmentation

**Data:** 1 Dicembre
**Componente:** Preprocessing

### Contesto

Il climate dropout era attivo di default con probabilità pari a 0.25.

### Decisione e motivazione

Impostare inizialmente climate dropout e weather dropout a 0.0, conservando entrambe le implementazioni.

L'obiettivo è ottenere una configurazione di riferimento priva di augmentation, rispetto alla quale misurare successivamente il contributo delle singole tecniche mediante ablation studies.

### Limiti

L'efficacia delle tecniche di dropout non è ancora stata verificata sperimentalmente.

### File coinvolti

- src/config.py
- src/Prep/dataset.py

---

## DL-003 — Gestione coerente del seed

**Data:** 1 Dicembre
**Componente:** Preprocessing

### Contesto

Il seed impostabile dall'orchestratore non veniva propagato al generatore utilizzato per lo shuffle del DataLoader.

### Decisione e motivazione

Mantenere 42 come seed di riferimento e consentire la propagazione esplicita di eventuali seed alternativi dall'orchestratore al DataLoader.

### Limiti

L'impostazione del seed non garantisce da sola la  completa riproducibilità tra hardware, backend e configurazioni differenti.

### File coinvolti

- src/config.py
- src/Prep/dataset.py
- orchestrator.py

---

## DL-004 — Conferma del protocollo di splitting spazio-temporale

**Data:** 1 dicembre 2026
**Componente:** Preprocessing / splitting

### Contesto

Andrea proponeva un holdout spaziale di otto aree e una separazione temporale a date fisse. Gabriele proponeva un taglio cronologico basato sull'80° percentile delle date di inizio previsione, con gap temporale.

### Decisione e motivazione

Conservare il protocollo di Andrea per misurare distintamente la generalizzazione temporale e spaziale. Centralizzare le regole in `SplitPolicy`; verificare sia l'ultimo target sia la fine effettiva delle covariate future. Conservare il confronto con l'alternativa temporale di Gabriele nello script diagnostico.

### Evidenza diagnostica

104.699 finestre, 84 file. Fit 81.476, validation spaziale 4.209, validation temporale 12.504, escluse 6.510. Ultimo giorno del fit 30 giugno 2019; prima history della validation temporale 8 luglio 2019. Nessuna sovrapposizione geografica fit/val_s. La validation combinata contiene 16.713 finestre ed e' l'unione disgiunta delle due partizioni. SHA256 delle assegnazioni: `19a4e374a7e433666b29fa06ef5647e3cf6fb94e63d06588c26bf9f157ecfd2d`. Alternativa Gabriele: cutoff 11 giugno 2019, fit 80.795, val_t 17.139, escluse 6.765.

### Limiti

La separazione spaziale vale per le aree riservate e quella temporale per le altre aree. Restano squilibri climatici (Dfa: 35 finestre nel fit, 404 nella validation temporale). L'hash delle assegnazioni non certifica il contenuto dei file. Approfondire la distribuzione e la dipendenza delle finestre durante l'EDA.

### File coinvolti

- `src/config.py`
- `src/Prep/splitting.py`
- `src/Prep/dataset.py`
- `scripts/split_diagnostico.py`

---

## DL-005 — Protezione della provenienza dei dati

**Data:** 1 dicembre 2026
**Componente:** Preprocessing / data loading

### Contesto

Il percorso arbitrario `data_dir` poteva aggirare l'associazione fra split e directory ufficiale, anche per il fit.

### Decisione e motivazione

Vincolare gli split nominali alle directory ufficiali configurate. Risolvere i link simbolici e verificare che gli NPZ degli split interni appartengano alla directory del train. Conservare il supporto `custom` per l'inferenza esterna, senza shuffle da training né augmentation. Non utilizzare `future_noise` e non accettare gli indici vegetativi futuri come input.

### Limiti

La protezione impedisce gli errori di percorso nella pipeline, non certifica che file manualmente copiati o rinominati abbiano una provenienza lecita. Gli NPZ con array object devono provenire da una fonte attendibile.

### File coinvolti

- `src/config.py`
- `src/Prep/raw_data.py`
- `src/Prep/dataset.py`
- `orchestrator.py`

---

## DL-006 — Scaler fit-only e riproducibilità delle statistiche

**Data:** 1 dicembre 2026
**Componente:** Preprocessing / scaler

### Contesto

Entrambe le implementazioni originali utilizzavano la normalizzazione arcsinh. Lo scaler ufficiale comprende le finestre riservate alla validation interna. Gabriele aveva implementato anche una stima alternativa sul solo fit.

### Decisione e motivazione

Adottare fit-only come riferimento sperimentale nell'orchestratore, mantenendo lo scaler ufficiale come alternativa. Stimare le statistiche prima dell'imputazione, soltanto sui valori validi del fit, con accumulo incrementale float64 per area e varianza di popolazione. Includere history e le 18 covariate future perturbate, separando le statistiche dei tre target. Passare esplicitamente lo stesso scaler a ogni Dataset/DataLoader e salvarne le statistiche e la provenienza nei checkpoint. Validare dimensioni, finitezza, varianze e eps; richiedere l'asse dei target esplicito nell'inversa per tensori di rango almeno tre. Non usare il clipping ±15: segnalare l'overflow invece di nascondere errori numerici.

### Evidenza diagnostica

Stima riprodotta sulle 81.476 finestre di fit: massimo scostamento delle medie rispetto allo scaler ufficiale 0,139349 deviazioni standard per le feature e 0,045924 per i target. SHA256 dei soli ID di fit: `a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320`. Verificati round-trip NumPy/PyTorch e serializzazione.

### Limiti

La pesatura e' per osservazione nelle finestre, non per giorno unico; osservazioni ripetute possono contribuire piu' volte. La scelta dello scaler deve rimanere tracciata e non puo' essere cambiata a posteriori per un modello gia' addestrato. Non sono ancora disponibili checkpoint condivisi.

### File coinvolti

- `src/config.py`
- `src/Prep/scaler.py`
- `src/Prep/dataset.py`
- `scripts/scaler_diagnostico.py`
- `orchestrator.py`

---

## DL-007 — Validazione dei metadati e identificativi delle finestre

**Data:** 1 dicembre 2026
**Componente:** Preprocessing / data loading

### Contesto

Gabriele utilizzava i JSON associati alle aree, mentre la pipeline di Andrea si basava prevalentemente sui file NPZ.

### Decisione e motivazione

Verificare ordine delle feature e dei target, conteggi, area, classe climatica e date dei record JSON rispetto agli NPZ. Conservare un identificativo posizionale univoco per ciascuna finestra e una chiave semantica costruita da area, CSV e date. Richiedere l'unicita' della chiave semantica nel train interno. Negli split ufficiali di valutazione segnalare le collisioni senza rimuovere o riordinare arbitrariamente finestre: il benchmark rimane quello distribuito.

### Evidenza diagnostica

104.699 chiavi semantiche uniche nel train ufficiale. Finestre con chiave gia' incontrata: ID 357 su 3.336, OOD-S 2.618 su 25.576, OOD-T 645 su 6.511. Nel confronto con la prima finestra per ciascuna chiave, nessuna di queste ripetizioni ha tutte le matrici e maschere identiche; le covariate future differiscono in tutti i confronti. In una parte delle ripetizioni differiscono anche history e target. Non assumere che la chiave semantica sia un identificativo universale del minicubo.

### Limiti

La causa delle ripetizioni non e' stata stabilita. Valutare in EDA il loro effetto sulla dipendenza statistica senza modificare il benchmark. Nei file custom senza JSON la provenienza semantica e l'ordine delle colonne non sono verificabili in modo indipendente.

### File coinvolti

- `src/Prep/raw_data.py`
- `src/Prep/dataset.py`
- `scripts/split_diagnostico.py`
- `scripts/dataset_diagnostico.py`

---

## DL-008 — Imputazione causale e maschere delle osservazioni

**Data:** 1 dicembre 2026
**Componente:** Preprocessing / feature engineering

### Contesto

Andrea distingueva le strategie di imputazione per tipo di variabile; Gabriele manteneva maschere individuali di osservazione, necessarie anche per GRU-D e TFT.

### Decisione e motivazione

Mantenere l'imputazione differenziata: forward fill causale per meteo continuo e indici vegetativi storici, zero normalizzato per precipitazioni e nubi mancanti, calendario obbligatorio. Le maschere originali hanno precedenza sui valori. Integrare maschere individuali di osservazione booleane con `True = osservato`, conservando le maschere meteo gia' presenti nelle rappresentazioni di Andrea. Verificare che augmentation opzionale, cache e maschere rimangano coerenti. I target non validi assumono placeholder zero ed esclusione tramite `target_valid`.

### Limiti

Le strategie di imputazione sono una configurazione iniziale, non scelte gia' ottimizzate. L'efficacia delle augmentation resta da valutare. Zero normalizzato corrisponde alla media e non allo zero fisico.

### File coinvolti

- `src/Prep/raw_data.py`
- `src/Prep/preprocessing.py`
- `src/Prep/dataset.py`

---

## DL-009 — Contratto dei dati e gestione delle anomalie

**Data:** 1 dicembre 2026
**Componente:** Preprocessing / Data Contract

### Contesto

Andrea proponeva due rappresentazioni complementari, ma il codice ricostruiva artificialmente acquisizioni storiche e applicava clipping alle posizioni future in presenza di anomalie. Gabriele utilizzava un'interfaccia giornaliera diversa.

### Decisione e motivazione

Preservare history daily (T_h,31), future daily (T_f,28), history compact (3,30) e future compact (3,35). Aggiungere maschere individuali, posizioni storiche e indicatore della presenza dei target. Validare le finestre senza correggere silenziosamente date, acquisizioni o posizioni. Mantenere padding a destra, maschere dei giorni reali e seed configurabile. Usare preprocessing lazy e cache opzionale, inizialmente disattivata per limitare la RAM. Per inferenza custom senza etichette, utilizzare placeholder con `has_target=False` e `target_valid=0`, non calcolare metriche sui placeholder.

### Evidenza diagnostica

Controlli sui batch di tutti e sei gli split superati nel runtime CPU Linux sui dati dell'archivio originale. La validation combinata coincide con l'unione delle due partizioni interne. Smoke test sintetici: 15/15 superati. Verifica di tutte le 3.336 finestre ID trasformate con scaler fit-only completata.

### Limiti

I test esaustivi di P.4 sul Mac e con le dipendenze del repository sono ancora da completare. L'Hidden Test reale non e' disponibile: e' stata verificata soltanto la gestione sintetica di un file compatibile senza target. L'adattamento delle interfacce di CNN-GRU-D e TFT e dell'evaluator rimane oggetto di A.3–A.5. Le maschere dei target non devono essere usate come input del modello.

### File coinvolti

- `src/Prep/raw_data.py`
- `src/Prep/preprocessing.py`
- `src/Prep/dataset.py`
- `orchestrator.py`
- `scripts/dataset_diagnostico.py`
- `tests/test_preprocessing_foundation.py`
- `docs/data_contract.md`

---

## DL-010 — Verifica esaustiva e criteri di accettazione del preprocessing

**Data:** 1 dicembre 2026
**Componente:** Preprocessing / testing e documentazione

### Contesto

Il controllo di un batch per split non verifica ogni finestra effettivamente trasformata. Occorre distinguere i test sintetici dalle verifiche sul benchmark completo e dalle prove di compatibilita' con i modelli.

### Decisione e motivazione

Aggiungere una suite di regressione e una verifica esaustiva delle sei partizioni assegnate, con scaler fit-only gia' stimato, senza tuning sugli split ufficiali di valutazione. Verificare Data Contract, maschere, padding, inversa sui target validi, identificativi e unione della validation interna. Documentare separatamente i risultati osservati, il runtime e le limitazioni. Non richiedere nuove dipendenze. Prima del rilascio, replicare i controlli in ambiente locale e verificare una copia pulita del repository.

### Evidenza diagnostica

Mac (P.2/P.3): 15/15 test sintetici, caricamento e primo batch dei sei split, impronte dello splitting e del fit coincidenti, MPS rilevato. Linux CPU (P.4): 22/22 test sintetici e di regressione, 133.612 finestre in 1.046 batch verificate, validation combinata di 16.713 ID esattamente coincidente con l'unione disgiunta delle due validazioni interne, errore massimo assoluto dell'inversa dei target validi 2,384e-7. Dettagli in `docs/validation.md`.

### Aggiornamento delle evidenze (1 dicembre 2026)

Mac: 22/22 test superati (0,541 s), 133.612 finestre in 1.046 batch, 1.202.508 target validi, errore massimo assoluto dell'inversa 2,384e-7, collisioni semantiche identiche a Linux, unione disgiunta delle due validazioni interne e round-trip dello scaler su MPS superati. Il diff non presenta errori di whitespace. Il codice pubblicato nel commit `0511b283` coincide, per tutti i 16 file Python tracciati, con quello verificato nel runtime Linux di P.4. In una nuova directory separata i 22 test e la stima dello scaler sono riusciti; il successivo check dell'orchestratore e' stato interrotto per limite di tempo del runtime. La prova finale da worktree pulito e il merge autorizzato rimangono criteri della chiusura P.5.

### Limiti

La replica esaustiva P.4 sul Mac e' stata completata con esito positivo. Il test sul device non e' un benchmark di training. Le prove non certificano la compatibilita' dei modelli non ancora integrati, l'Hidden Test reale o l'assenza di tutte le forme di dipendenza statistica fra finestre.

### File coinvolti

- `scripts/verifica_integrazione.py`
- `tests/test_preprocessing_regressions.py`
- `README.md`
- `docs/data_contract.md`
- `docs/validation.md`

---

## DL-011 — Interfaccia comune e adattamento delle architetture

**Data:** 1 dicembre 2026
**Componente:** Modeling / Data Contract
**Stato:** validata tecnicamente; revisione del gruppo ancora necessaria.

Conservare la Foundation come unica sorgente dei dati; importare CNN-GRU-D e TFT dal commit `dbc403f6`. Introdurre una allowlist comune degli input; adattare le feature daily (21 storiche, 18 future), maschere booleane e padding. Usare `last_clear_target_norm` per il residual forecasting, incluso il fallback zero normalizzato in assenza di storia per un indice. Correggere l'inizializzazione del decadimento GRU-D con peso positivo 0.01 e bias zero, preservando la formula ReLU originale. Non si introduce alcuna nuova feature o modifica sperimentale dell'architettura. I vecchi checkpoint non sono compatibili automaticamente con il nuovo protocollo. Il valore 0.01 e' un'inizializzazione tecnica, non un iperparametro selezionato mediante tuning.

**Verifica richiesta:** forward/backward, gradiente del decadimento, causalita', padding, shape, finitezza e monotonia, CPU/MPS. Test superati; evidenze in docs/validation.md.

## DL-012 — Trainer comune, checkpoint e protezione degli split

**Data:** 1 dicembre 2026
**Componente:** Training / Riproducibilita'
**Stato:** validato tecnicamente in A.5.1a.

Riutilizzare AdamW, scheduler, clipping, early stopping e i parser architetturali di Gabriele. Utilizzare esclusivamente lo scaler fit-only e le partizioni della Foundation. La loss condivisa e' la pinball normalizzata; l'early stopping provvisorio usa la media pooled pesata per target valido delle validation spaziale e temporale; e' disponibile anche la media equa delle due loss. Il criterio definitivo sara' fissato dopo EDA. Saltare gli step senza target validi, interrompere per valori non finiti, usare seed comune e device CPU/CUDA/MPS esplicito. Debug su subset tracciati, senza evaluation ufficiale. Salvare scaler completo, ordine feature/target/quantili, protocollo, impronte degli ID selezionati, iperparametri, versione del codice, stato del modello e criterio di validation. Checkpoint di inferenza, non resume del training. Gli hash degli ID non certificano l'integrita' dei dati.

## DL-013 — Evaluation e predizioni senza etichette

**Data:** 1 dicembre 2026
**Componente:** Evaluation
**Stato:** validato tecnicamente; convenzioni metriche da confermare con i docenti.

Importare l'evaluation di Andrea da `d57f7f9a`, preservando entrambe le baseline, la loss, le metriche e i grafici. La persistence probabilistica usa solo il fit, con conteggi dei residui, ID e fallback dello scaler fit-only forniti dall'orchestratore. Maschera target obbligatoria nell'evaluation supervisionata; `predict` non richiede etichette e non esporta target fittizi. Controllare shape, finitezza e quantile crossing su tutte le predizioni, conservare ID negli export NPZ, indicare i risultati mancanti come N/A. Correggere conteggio dei gruppi e rifiutare confronti grafici ambigui. Le chiavi `mase` e `crps` sono alias legacy di `relmae_persistence` e `crps_quantile_approx` (2 * pinball media, WIS con tre quantili), non un MASE classico o CRPS esatto. Le definizioni definitive restano da concordare. Nessuna calibrazione o fine-tuning e' attivata in questo passaggio.

## DL-014 — Chiusura tecnica dell'integrazione A.5.1a

**Data:** 1 dicembre 2026

**Componente:** Integrazione e validazione

**Stato:** validato tecnicamente.

Superati i test automatici, gli smoke test delle due
architetture su CPU e MPS, i controlli degli artefatti
e il reload indipendente del checkpoint CNN-GRU-D.

Aggiunto un test di regressione per il parsing della CLI.
Conservata la protezione contro la sovrascrittura dei run.

Si consolida il nucleo comune nel branch personale
gianluca/integration, senza merge verso main.

Le evidenze sono registrate in docs/validation.md.
Le decisioni scientifiche restano demandate ad A.5.2.
Calibrazione e fine-tuning rimangono nel perimetro A.5.1b.

---

## DL-015 — Reservation interna e calibrazione empirica degli intervalli

**Data:** 1 dicembre 2026

**Componente:** Calibration / Experimental methodology

**Stato:** validato tecnicamente in A.5.1b.

Il modulo originale `Modelli/evaluation.py` risulta assente al commit `dbc403f6`. Si conserva l'idea documentata di un fattore per indice attorno alla mediana; nuova implementazione esplicitamente indipendente in scala raw. Si riservano aree intere da ciascuna validation interna prima del training, per separare early stopping da stima dei fattori. Quantile empirico per ordine statistico dei moltiplicatori minimi di copertura, nominale 0.8; nessuna garanzia conformale, dati dipendenti, coverage non necessariamente generalizzabile. Niente fit di calibration su ID/OOD. Checkpoint derivato distinto; si conservano mediana e modello originale, scala, conteggi, provenienza e hash del genitore. Valutazione su selection gia' utilizzata per early stopping: diagnostica, non stima indipendente. La scelta di fraction, pooling, strategia e dimensioni minime resta ad A.5.2.

## DL-016 — Fine-tuning climatico a budget di aggiornamenti confrontabile

**Data:** 1 dicembre 2026

**Componente:** Modeling / Fine-tuning

**Stato:** validato tecnicamente in A.5.1b.

Si adatta la procedura originale di Gabriele (`Modelli/finetune.py`, `dbc403f6`) conservando modello generale, specializzato, controllo generale aggiuntivo e from scratch. Il controllo generale usa un campione di uguale dimensione dalla stessa popolazione di fit del genitore, non l'intero fit per un numero uguale di epoche. Tutte le varianti addestrate hanno uguale batch size, numero di finestre, epoche, LR e weight decay; budget fisso senza early stopping o scheduler durante il confronto. Batch senza supervisione bloccano il confronto. Congelamento opzionale dei pesi di CNN/encoder nelle due varianti preaddestrate; dropout resta attivo in training, from scratch allena tutti i pesi. Lo scaler comune non viene ristimato; media storica GRU-D della variante scratch stimata solo sul suo subset. Seed prima della costruzione, provenance e hash del genitore. Confronto sulla selection per classe e complemento; gruppi vuoti segnalati, niente ID/OOD. Il flag debug e' ereditato. Auto-climate e limiti di finestre sono soltanto per smoke test; non determinano una scelta scientifica. Se freeze e' attivo, scratch vs fine-tuned non isola solo il pretraining (diversa trainabilita'). A.5.2 decide protocollo, budget e classi effettivi.

---

## 1 dicembre 2026 - P.5.1: manifest sperimentale immutabile

**Stato:** candidato, replica software sul worktree richiesta. Manifest A.5.2.8 riprodotto sul Mac senza discrepanze.

- Identita' manifest SHA256 `335468d026872812d60d5e30150b0d6f5215d0f892afb30cbc9630bca1fc66f5`. Fit 81476; selection_s 3361; selection_t 9551; calibration_s 848; calibration_t 2953; excluded 6510. Fit e scaler invariati. Selection preserva Csa/Dfb in entrambi gli split.
- Il seed della rete (42/43/44) non sceglie le aree o i subset pilot (seed 2026). Gli hash sono verificati sul Dataset prima del training e ricostruiti al reload. La loss di selection e' la media equa delle due loss normalizzate pooled.
- Checkpoint con manifest, ricetta di subset e provenienza riservata; le varianti FT ereditano l'identita' del parent. Checkpoint di debug non comparabili ai training completi. Nessun uso della calibration del protocollo fisso prima del freeze. Gate temporanei per official/custom; P.5.6 introdurra' il freeze definitivo.
- Confronto calibrazione Gabriele: commit `2ae36cb3e983a603193f5e44a09c63820df715df` in `modeling` pubblica l'analogo calibratore in `src/Eval/evaluator.py`. Manteniamo il metodo empirico A.5.1b (statistica d'ordine, rifiuto semilarghezze degeneri, reservation separata e checkpoint derivato), riconoscendo il contributo originale e la convergenza della formulazione. Confronto statico, non esecuzione del codice del collega.
- Rettifica EDA A.5.2.4: TFT usa esplicitamente le maschere VI e la loro eta' temporale; manca il decadimento GRU-D. Entrambe le reti ignorano le maschere meteo esplicite della Foundation. Nessuna modifica alle architetture in P.5.1.
- L'archivio dei dati originali e il codice comune restano le fonti. Le identita' di metadati e ID non certificano la parita' numerica degli array. Nessun training scientifico o uso ID/OOD. Protocollo e budget da approvare collegialmente prima della campagna M.

---

## 1 dicembre 2026 - P.5.2: ingresso pubblico per l'integrazione

**Stato:** candidato da verificare sul Mac; P.5.1 validata (49 test, manifest, multi-seed, reload MPS e fine-tuning con reservation ereditata).

- Separiamo la consegna dell'integrazione tecnica dalla futura campagna scientifica A.5.2.8. Entry point `orchestrator.py` per check, pipeline/train, eval interna e predict custom debug; `Modelli.main` resta unico runner di training/evaluation. Niente secondo trainer o secondo preprocessing.
- `pipeline` usa per default entrambi i modelli, 128 finestre fit, una epoca, scaler comune fit-only e manifest fisso; confronta gli artefatti soltanto a parita' di ID, target, maschere, scaler, codice e provenance. Baseline di persistenza deduplicate nella tabella comune dopo controllo di identita'. Le metriche di controllo ricavate dalle predizioni non sostituiscono `src/Eval`.
- Check delle sole popolazioni autorizzate; no forward/metriche sulla calibration, ID/OOD non utilizzabili. Predict custom solo debug e percorso esterno. Gate P.5.1 preservati. Checkpoint di vecchio codice non ricaricabili dal nuovo orchestrator fixed-manifest.
- `session.json` distingue pending/running/verified/failed, directory nuove, errori espliciti e nessuna ripresa automatica: i checkpoint sono di inferenza, non resume. La campagna M0-M5, Ridge, ablation, compact, freeze e calibrazione definitiva restano estensioni successive alla revisione tecnica. Non eseguire merge senza revisione e autorizzazione del gruppo.

### P.5.3 - Baseline residuale Ridge

**Data:** 1 dicembre 2026

**Decisione:** implementare B2 history point, B3 history OOF probabilistica e B4 weather future point dal protocollo A.5.2.8, senza calendario o nuove feature. Conservare B0/B1 di Andrea e l'evaluator comune. Per B3 stimare i quantili dai residui dei tre fold spaziali interni al fit; nessun uso della selection per stimare coefficienti o quantili. B4 solo diagnostica puntuale; nessun ampliamento del piano. Modulo NumPy separato, runner e verificatore di reload, stesse popolazioni P.5.2. I risultati della fase EDA motivano il confronto, non sono risultati della campagna M. Il lavoro prosegue sul branch gianluca. Validazione Mac completata.

### P.5.4 - Evaluation avanzata

**Data:** 1 dicembre 2026

**Decisione:** conservare le metriche canoniche dell'evaluator e aggiungere un postprocessore indipendente dalle architetture. Verificare appaiamento degli artefatti P.5.2/P.5.3 contro le selection ricostruite, non forzare l'uguaglianza dei code hash storici con quello del postprocessore. Lead da timestamp reali, macro-area distinta da macro-index, tail misses, N/A per distribuzioni point-only, bootstrap appaiato di 2.000 repliche di area seed 2026, media equa degli split. Nessun uso della calibration o del test per fit/metriche/selezione; nessuna graduatoria automatica dei pilot. La campagna completa e il freeze sono ancora da implementare. Lavoro sul solo branch gianluca, validazione Mac richiesta prima del commit.

### P.5.5 - GRU Compact e ablation controllate

**Data:** 1 dicembre 2026

**Decisione:** realizzare G (GRU encoder/decoder 30/35, hidden64, teste residuali monotone) e A1-A4 come interventi singoli, ricostruibili dalla ricetta. Conservare C/T e le interfacce di Andrea e Gabriele; A1 congela i parametri gamma e forza i due decadimenti a uno, A2 bypassa attention e gate, A3/A4 azzerano i blocchi e i relativi canali derivati in entrambe le rappresentazioni. Introdurre `--fixed-budget` per M1/M2, registrare tempi, LR e optimizer steps effettivi. Le prove diagnostiche non determinano il parent scientifico di A3/A4, che sara' scelto dopo M1. Nessuna modifica remota; solo branch gianluca. Il formato delle sessioni storiche P.5.2/P.5.4 resta invariato. Validazione Mac richiesta.


## P.5.6 - Doppio freeze prima della valutazione ufficiale

**Data:** 1 dicembre 2026

Si mantiene il gate P.5.1 sulle CLI storiche. Nuovo workflow dedicato: freeze della selezione (campagna M0-M4 verificata, seed42 predefinito, Ridge e baseline, approvazione esplicita), calibrazione con reservation fisse, freeze finale (checkpoint derivati, pesi parent immutati, ricalcolo fattori/banca dai residui, hash). V soltanto con digest finale e flag esplicito, endpoint e split fissi; retry tecnico documentato senza sovrascritture. Hidden predict senza metriche per endpoint predesignato; formato finale da confermare. Si esclude routing climatico e calibrazione aggiuntiva di B1 dal protocollo base; nessuna scelta da calibration/test. Le approvazioni nominali non sono firme crittografiche, il gate e' metodologico, non sandbox. P.5.7 deve fornire il verificatore della campagna; nessun accesso ufficiale prima dell'accordo del gruppo. Validazione Mac ancora richiesta.

### 1 dicembre 2026 — P.5.7: orchestrazione scientifica e archivio EDA

- Implementare il piano A.5.2.8 senza allargare le 17 ricette generali: M0 diagnostico, M1–M4 sequenziali, M5 opzionale e interno solo con CNN-GRU-D finalista. Batch/backend/scaler/manifest/ambiente comuni. Verificare stage, history, budget, ricette e artefatti prima di promozione o freeze. Conservare i tentativi tecnici falliti; retry motivati con identica ricetta e directory nuova.
- Selezione a WIS raw medio delle due selection; best checkpoint a pinball normalizzata media; repliche e tie-break fissati dal piano. Nessun ranking dai pilot. Nessuna promozione automatica di specialisti o approvazione inventata. Peak memory non disponibile nel runner portabile: N/A; misurare sul dispositivo durante M0.
- Conservare sintesi delle 44 evidenze in `docs/eda.md` e codice EDA originale con piccoli riferimenti aggregati in `scripts/eda/`. Non versionare dati grezzi, inventari finestra, output pesanti, checkpoint o archivi ZIP.
- Stato: candidato verificato con regressioni sintetiche; accettazione locale dopo suite cumulativa e smoke reale. Nessuna campagna scientifica o evaluation ufficiale eseguita in P.5.7.

## 2 dicembre 2026 — Riorganizzazione della documentazione

Il README introduce il progetto; la documentazione corrente è organizzata per argomento in quattro file:
[dataset e preprocessing](docs/data.md), [analisi esplorativa](docs/eda.md),
[modelli e architetture](docs/models.md), [esperimenti e valutazione](docs/experiments.md).
I riferimenti alle vecchie milestone e ai precedenti percorsi nei paragrafi storici conservano il significato originario.
La [documentazione precedente](https://github.com/andreanoce/vegetation_forecasting-gruppo4/tree/4eee02b5d14167d80380a1e583eb8f7f45923b75/docs)
resta recuperabile dalla storia Git, incluse tutte le evidenze di validazione e il registro delle 44 analisi.
Questa modifica è esclusivamente editoriale: non cambia codice, dati, manifest, configurazioni, budget, criteri di selezione o risultati numerici.

# Decision Log

> Registro cronologico: per lo stato operativo al 12 dicembre 2026 vedere la sezione conclusiva. Le decisioni, i percorsi e i digest storici sono conservati nel loro contesto; non sono istruzioni correnti.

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

## 6 dicembre 2026 — E.3.2: conformità del nucleo di evaluation

**Base:** PR #1, branch `gianluca`, commit `686380e9090a15f626151e10fa1b1efbe93197db`.

**Stato:** implementazione candidata autorizzata dalla chat madre 01; nessuna integrazione nella PR. Il nucleo è verificato su fixture sintetiche CPU; la ratifica collegiale del supporto WIS resta pendente. Nessuna autorizzazione alla campagna.

**Conformità a `metrics.py` dei docenti (D1, D4):** valutazione in unità VI raw per coppia finestra-step, per VI e split. `target_valid=True` corrisponde a `target_mask=False`; escludere target non finiti e `abs(target)>1`, includere entrambi gli estremi, senza clipping delle predizioni. Riprodurre MSE, RMSE, MAE, WMAPE, MASE, Pinball, CRPS trapezoidale senza extrapolazione, coverage, interval width, crossing e deviazioni standard come nello script docente. MASE: MAE del modello su tutti gli item validi, divisa per MAE della persistenza sul supporto finito disponibile; denominatori nulli danno NaN. Q=1 restituisce solo metriche puntuali; una previsione puntuale non diventa probabilistica duplicandone artificialmente i quantili. La verifica del recupero reale della persistenza e degli adattatori point-only resta a E.3.3.

**Scelte metodologiche interne (D1–D3):** mantenere `relmae_persistence` sul supporto comune con tolleranza storica `METRIC_EPS`; `wis` separata da `crps` e definita per la griglia del piano (0.1, 0.5, 0.9), senza introdurre nuove griglie. Applicare alla WIS candidata la stessa soglia raw dei docenti: approvazione della madre per implementare, ratifica collegiale obbligatoria prima della campagna perché può cambiare il ranking. Non cambiare la funzione di scoring né la loss di training. Mantenere i controlli strutturali del Data Contract (maschera binaria obbligatoria, shape, target dichiarati validi finiti, tutte le predizioni finite in `compute_all_metrics`), più restrittivi dell'oracolo sui dati malformati. Le diagnostiche esistenti di coverage e crossing restano; `mpiw` mantiene NaN se un estremo superiore è inferiore a quello inferiore, mentre `interval_width` riproduce il valore con segno dei docenti. `n_items` e `n_valid` contano gli stessi item, `n_mase_valid` il supporto della persistenza; `n_windows` non si somma tra VI. Macro e breakdown restano diagnostiche interne, non sostituiscono le metriche ufficiali pooled per VI.

**Migrazione e riproducibilità (D5):** rimuovere l'alias ambiguo `crps_quantile_approx` dal candidato; le chiavi `crps`, `mase` cambiano semantica. Conservare artefatti storici immutati. I consumer, i verificatori, lo schema/versione degli artefatti e le nuove convenzioni di freeze richiedono E.3.3; vietata la ripresa di campagne incompatibili. Non usare il nucleo candidato come pipeline integrata prima della verifica successiva.

**Evidenza:** 36 fixture sintetiche CPU, seed 42/43/44 per i test randomizzati, confronto di tutte le chiavi applicabili con lo script dei docenti originale (SHA-256 `c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad`). Fixture MASE 1.25 e RelMAE 0.50; soglie, maschere, predizioni non finite, persistenza mancante, denominatori nulli/piccoli, gruppi vuoti, point-only, breakdown e CRPS/WIS verificati. L'esecuzione è su una copia parziale isolata del file metrics del commit, con blob Git verificato `fad61b7b4029da607384a44754d42f272d16b460`; non è una validazione del checkout completo. L'append al registro è fornito come patch contestuale, da applicare alla copia Git integrale. Nessun launcher, splitting, training, M0, test ufficiale, push o merge.

**Validazione locale integrativa (6 dicembre 2026):** patch applicata personalmente da Gianluca nel checkout Git completo del branch `gianluca`, con HEAD `686380e9090a15f626151e10fa1b1efbe93197db`. Integrità SHA-256 della patch e dello script docente confermata. Applicabilità, reverse check e git diff --check superati.

- Ambiente: macOS, CPU, Python 3.13.7, NumPy 2.5.5, Pytest 9.0.2.
- Risultato: 36/36 fixture superate in 6,74 secondi, senza fallimenti o skip.
- Dipendenze: installati pytest e relative dipendenze tramite uv; successivamente installato pip 25.2 tramite ensurepip. Nessuna modifica a requirements.txt.
- Impronta Git del nucleo validato: `29fa0349348b91038b8e9f1087c09f5bd63548b3`.
- Impronta Git delle fixture validate: `c4d36470e1c20f8a5f94d56df2c76ed87ec575ee`.
- Variazione operativa: utilizzo del branch locale gianluca anziché di un ulteriore worktree isolato, su indicazione di Gianluca, da formalizzare presso la chat madre.
- Nessun commit, push, merge della PR, training, M0 o valutazione ufficiale. Consumer e Final Protocol non ancora migrati. Ratifica collegiale della popolazione WIS pendente.

## 6 dicembre 2026 — E.3.3: migrazione dei consumer (candidato consolidato)

**Autorizzazione e base:** la chat madre 01 ha accettato E.3.2 e ratificato il branch locale `gianluca`. Base Git `686380e9090a15f626151e10fa1b1efbe93197db`; candidato E.3.2 intatto. Integrita' locale e HEAD remoto `gianluca` verificati prima del blocco A. Blocco A (`advanced_metrics.py` e fixture pertinenti): 14/14 regressioni sintetiche CPU superate sul Mac in 5,35 s, 5 deselezionate; la popolazione WIS resta candidata.

**Consumer e schema (candidato):** `greenearthnet.metrics.e32.v1` identifica il significato distinto di MASE docente, RelMAE, CRPS trapezoidale e WIS. JSON e CSV nuovi riportano la versione e, nei report, tipo di forecast e griglia di trasporto; i confronti non mescolano report legacy/non versionati con quelli nuovi. I verificatori conservano un percorso legacy in sola lettura, con la precedente formula WIS e popolazione dichiarata, senza promuovere gli originali a report E.3.2. La campagna nuova rifiuta i report legacy; sessioni advanced/campagna/M5 passano a schema v2, senza ripresa di campagne incompatibili.

**Point-only e persistenza (candidato):** gli slot Q=3 degeneri restano solo un formato di trasporto; evaluator, Ridge, grafici e verificatori usano Q=1 per le metriche e non attribuiscono WIS, CRPS, coverage, width o crossing probabilistici a un forecast puntuale. L'anchor raw resta l'ultima osservazione valida per VI, senza sostituire i valori mancanti con il fallback della previsione nella denominazione MASE. Nuova fixture confronta oracolo docente, preprocessor/collate, Ridge e popolazione avanzata, esclusivamente su dati sintetici.

**Verifica e vincoli:** le nuove fixture verificano separazione WIS/CRPS, supporto raw, adattatori, report/CSV, oracolo indipendente dei verificatori (overall, per VI, step e macro) e rifiuto degli schemi incompatibili. Il codice candidato e' stato predisposto dalla copia sorgente di 69 file; test e applicazione sul checkout reale ancora da eseguire personalmente da Gianluca. Nessun launcher, Final Protocol, loss, fit, splitting, scaler, budget, piano o artefatto storico modificato. `main_interattivo.py` resta dipendenza non migrata di competenza Gabriele; le convenzioni di `Modelli/final_protocol.py` e `scripts/final_protocol.py` restano legacy e fuori perimetro. Il summary v2 non autorizza il freeze v1 e `approval-template` resta sospeso fino ad approvazione esplicita. Ratifica collegiale WIS, M0, training, accesso a calibration/test ufficiali, commit, push e merge non autorizzati. E.3.3 ancora in validazione.

**Validazione locale E.3.3 (6 dicembre 2026):** patch SHA-256 `cbcbab20750b9edead68ac970448769e3d5a2d4f928a874f890468276b412f42`, applicata personalmente da Gianluca. Verificatore AFTER: 71 file, branch e HEAD conformi; 96/96 test e 7 subtest superati in 12,93 s, CPU/macOS/Python 3.13.7, NumPy 2.5.5, pytest 9.0.2. E.3.3 accettata dalla madre; versionamento ratificato. WIS ancora candidata.

## 6 dicembre 2026 — E.3.4: Final Protocol e validazione integrata (candidato)

**Autorizzazione e perimetro:** la madre 01 ha autorizzato esclusivamente l'adeguamento del Final Protocol alle convenzioni metriche e la validazione sintetica integrata. Base Git `686380e9090a15f626151e10fa1b1efbe93197db`, candidato E.3.3 ricostruito e confrontato con tutte le 71 impronte del manifest precedente. Prima dell'applicazione sul checkout reale, verifica locale e dei branch remoti obbligatoria. Nessuna autorizzazione di esecuzione scientifica.

**Doppio freeze e versioni (candidato):** summary campagna v2 con `greenearthnet.metrics.e32.v1`; approval, selection freeze, final freeze, calibration session ed evaluation session v2. Il template torna generabile soltanto su summary v2 verificato, con decisione pendente, approvanti vuoti, `conventions_confirmed=False` e `wis_support_ratified=False`; nessuna ratifica automatica. Il gate richiede esplicita ratifica nominale oltre alle convenzioni e alle evidenze precedenti. Copie di approval/summary, checkpoint seed42, run, sorgenti e hash coerenti tra selezione e campagna; conservati controlli su identita', budget, endpoint, lock, tentativi e immutabilita'. I report legacy non sono ammessi nel nuovo freeze. La ratifica collegiale prima della campagna resta un prerequisito esterno: non e' stata acquisita e la campagna non e' autorizzata.

**Calibration ed evaluation (candidato):** metodo, fit support e scheme dei calibratori invariati: target dichiarati validi e finiti; Ridge richiede anche anchor finita. La soglia raw E.3.2 si applica al supporto delle metriche esportate, non alla stima di fattori e banca; scelta conservativa per non cambiare un metodo non autorizzato. Il verificatore ricalcola diagnostiche del CSV da predizioni NPZ congelate con il consumer canonico gia' verificato, controlla ID/aree e la relazione fra raw e calibrato; la stima dei fattori/offset rimane circoscritta alle reservation. Tabelle metriche, area stats e bootstrap della fase V riportano lo schema; point-only resta privo di metriche probabilistiche. Nessuna modifica al formato degli NPZ esistenti o al metodo di bootstrap.

**Legacy (candidato):** i freeze v1 sono ispezionabili soltanto in lettura mediante check-selection/check-final con `--legacy-readonly`: hash, sorgenti, convenzioni storiche e legami del doppio freeze; per il finale anche ricalcolo dei calibratori storici. Non si attesta equivalenza con il codice corrente e non si ricalcolano tabelle legacy come E.3.2. Nessun legacy puo' autorizzare calibration, V, hidden o retry della nuova versione. I verificatori dei report legacy E.3.3 restano intatti.

**Fixture e limiti:** aggiornate le regressioni P.5.6 e la sola aspettativa E.3.3 relativa al gate v1/v2. Incluse fixture di approval non ratificata, versioni incompatibili, copia approval alterata, sessioni e doppio freeze, ricalcolo calibration, tamper CSV e ID con hash aggiornati, supporto fit vs metriche, simulazione producer calibration e fase V, isolamento legacy read-only e gate retry. Attese 122 fixture selezionate (96 precedenti incluse, P.5.6 26), da eseguire personalmente da Gianluca. Nessun test E.3.4 dichiarato superato prima dell'esecuzione locale. Preservati E.3.2, blocco A, consumer E.3.3 eccetto interfaccia approval e regressione di gate, launcher Gabriele, splitting, modelli, loss, fit, budget, piano e criteri di selezione. Nessun M0, training, accesso a dati reali di calibration/ID/OOD, push, commit o merge. E.3.5 non autorizzata.


**Validazione locale conclusiva E.3.4 (6 dicembre 2026):**
applicazione e test eseguiti personalmente da Gianluca sul
branch `gianluca`, base `686380e9090a15f626151e10fa1b1efbe93197db`.
La prima esecuzione ha superato 121/122 test; l'unico errore
riguardava la serializzazione JSON del template di approvazione.
Corretta una sola riga di `run_campaign.py`, verificando
che l'inversione della correzione ricostruisse il file
originale. Nessuna fixture eliminata o indebolita.
Patch definitiva SHA-256
`0ab8b1157849795a29c73f4ee8dbe17353d6eefd8945a6e2f4d8823f244f257a`.
Validazione finale: 122/122 test e 7 subtest superati in
14,24 s; 71 file conformi, reverse check e git diff --check
superati. E.3.4 accettata dalla madre. Nessun freeze operativo,
accesso ai dati ufficiali o campagna reale.

## 6 dicembre 2026 — E.3.5: consolidamento finale

**Autorizzazione e risultato:** E.3.5 e l'intero intervento E.3
accettati dalla madre come tecnicamente validati nel
perimetro autorizzato.

**Audit cumulativo:** 122/122 test e 7 subtest superati in
14,01 s, macOS/CPU, Python 3.13.7, NumPy 2.5.5,
PyTorch 2.15.0, pandas 3.1.1, scikit-learn 1.9.1,
matplotlib 3.11.2, pytest 9.0.2.
Sintassi: 23/23 file Python conformi. Pip check senza
conflitti rilevati. Integrità dello script docente,
branch, HEAD, remoti, 71 file del manifest E.3.4,
staging vuoto e perimetro delle modifiche confermati.

**Candidato precedente all'allineamento documentale:**
20 file tracciati modificati, 4 nuovi, 2219 inserimenti
e 335 rimozioni. Patch cumulativa verificata mediante
applicabilità alla base e reverse check.
SHA-256 pre-allineamento:
`ff6f8e3479bbdda184b66413ae82594f6786c293317ea58b66f15f73aeefea80`.
Evidenze conservate in `~/Downloads/E35_audit.GGEKZd/`.

**Dipendenze residue:** il launcher `main_interattivo.py`
resta di competenza Gabriele. Occorre migrare i riferimenti
a `crps_quantile_approx`, distinguere WIS/CRPS e MASE/RelMAE,
gestire point-only Q=1 e verificare il nuovo schema dei report.
Nessuna modifica al launcher in E.3.

### Allineamento documentale conclusivo

Autorizzato esclusivamente l'aggiornamento delle convenzioni
metriche in `docs/experiments.md` e il presente append.
La documentazione EDA storica viene preservata.
Le voci `MASE definition` e `CRPS definition` in
`configs/experiment_plan.json` sono open questions,
non definizioni operative. Il JSON resta invariato
byte per byte; SHA-256:
`87ecf9757038e0551b623567c12b75984eed8752341cbf3bd792e35f0e647ae8`.
Il controllo PLAN_SHA256 del runner resta invariato.

Nessun sorgente applicativo, modello, loss, fit,
splitting, scaler, budget, piano, criterio di selezione
o artefatto storico modificato. La popolazione WIS
rimane candidata, in attesa di ratifica collegiale.

La validazione cumulativa di riferimento rimane quella
E.3.5: nessuna nuova esecuzione scientifica.
Patch, manifest e proposta di commit vengono rigenerati
includendo l'allineamento documentale. Le nuove impronte
sono conservate negli artefatti esterni alla repository
per evitare riferimenti hash circolari.

Nessun commit, staging, push o merge autorizzato.
Nessun M0, training, run a pagamento, freeze operativo,
calibration ufficiale, valutazione ID/OOD o hidden prediction.

---

## 7 dicembre 2026 — R.2-A: piano, identità del codice e provenienza

**Stato:** verificato nel perimetro R.2-A. Gianluca ha eseguito il controllo
del piano, `pip check`, la raccolta completa di 187 test e le regressioni
mirate su cinque file. Esito 93 test e 9 sottotest superati in 7,79 s,
ambiente di progetto macOS arm64 con PyTorch 2.15.0 e pytest 9.0.2.
Le impronte dei file del candidato, dei file protetti e dei tre documenti
personali sono risultate conformi. SHA-256 dell'output di verifica
`2f7aa255f9b706854861c06f32227e0692aaa2a04081c9d324b336dbea4ee80a`.

- **R1-001.** Il piano usa l'hash degli ID delle 40.408 finestre fit del
  manifest E.1, `d48586f508c726ce334598dcaa81f2c4955a9b41d84f122d1e32e7e0e7ba9e1c`.
  Il nuovo SHA-256 del piano è
  `f0accc2f843bd05d0ec08672ce72072907f8e9af3529b15874fdd2cd0c451395`.
  Runner e Final Protocol verificano lo stesso piano, con controllo di hash,
  schema, manifest, tipo di scaler, numero di finestre e hash degli ID di fit.
- **R1-008.** L'identità dei checkpoint e della campagna copre tutto il Python
  sotto `src/`, `Modelli/` e `scripts/`, i due ingressi
  `main_interattivo.py` e `run_campaign.py`, i JSON direttamente sotto
  `configs/` e la lista crop60. Il digest usa i path relativi POSIX ordinati
  e i byte dei file. L'identità del protocollo aggiunge i requisiti runtime.
  I confronti d'identità operativi rifiutano gli artefatti con hash precedenti.
  Conservare tali artefatti con la base e le impronte originali.
- **R1-006.** I verificatori conservano l'invariante attesa di tre indici
  per tre lead per finestra fit. Il trainer continua a contare i target
  ammessi dalla maschera. Per attestare lo snapshot prima di una futura
  campagna, misurare su autorizzazione il supporto effettivo del solo fit
  canonico contando i target validi su batch senza augmentation né optimizer,
  dopo aver verificato gli ID. Il supporto totale atteso è 363.672.
  Registrare anche i conteggi per indice e lead e il numero di finestre con
  supporto parziale. Un esito diverso richiede un chiarimento prima del
  training. Il supporto effettivo dello snapshot resta da verificare.
- **R1-018.** Proposta per la futura attestazione dello snapshot. Una fonte
  fidata pubblica, per uno scope esplicitamente autorizzato, un inventario con
  versione di schema, identificativo del rilascio, scope, hash del manifest
  E.1 e, per ogni NPZ atteso, path relativo POSIX, dimensione in byte e SHA-256
  dei byte originali. Ordinare i record per path, serializzare in JSON
  UTF-8 canonico (chiavi ordinate, separatori compatti, LF finale) e
  pubblicare lo SHA-256 dell'inventario nel registro delle evidenze.
  Il controllo futuro verifica l'elenco dei file e i digest in streaming,
  rifiutando percorsi fuori dalla root autorizzata. La lettura va autorizzata
  anche quando un archivio contiene finestre assegnate a più ruoli.
  Gli hash dei metadati e degli ID attestano le partizioni. L'inventario
  degli NPZ attesterebbe i byte del rilascio. Una ricompressione richiede una
  nuova attestazione dei byte. Lo snapshot numerico resta da attestare.
- **R1-033.** La procedura di test usa `python -m pytest -q`. La dipendenza
  di sviluppo è separata dai requisiti runtime. Le regressioni di questo
  blocco usano fixture sintetiche e l'oracolo E.3 resta quello dei docenti.

---

## 7 dicembre 2026 — R.2-B: reservation e gate sperimentali

**Stato:** verificato nel perimetro R.2-B. Gianluca ha verificato il piano,
le impronte cumulative e quelle dei tre documenti personali. L'intera
suite sintetica ha superato 191 test e 42 sottotest in 7,71 s.
Evidenze in `~/Downloads/R2B.ukKwnf/`. SHA-256 di `pytest.log`
`ac5e78cdbdba1052cad62dca371e3a3aa09f798b177beb235ba26e53fa62ee22`.

- **R1-002 e R1-032.** Il trainer verifica la reservation del manifest o
  del debug canonico prima di costruire il modello. Valutazione interna e
  fine-tuning ricostruiscono una selection appaiata al checkpoint. La
  calibrazione supervisionata passa dal freeze della selezione. Gli NPZ
  misti vengono materializzati dal loader, e la divisione canonica produce
  i subset prima che il trainer o i diagnostici numerici iterino i campioni.
  L'isolamento qui riguarda il consumo scientifico delle osservazioni.
- **R1-005.** M1–M4 richiedono un record collegiale legato ai byte di
  `campaign.json`, controllato prima di entrare nello stage e pin-nato
  nelle evidenze della campagna. Il template è una richiesta di ratifica.
  Supporto WIS e sua ratifica effettiva restano una decisione del gruppo.
- **R1-009.** Scope esplorativo esplicito nei checkpoint e nelle sessioni.
  La verifica delle ricette e il freeze richiedono l'identità di campagna.
- **R1-017 e R1-031.** I diagnostici degli split ufficiali leggono i JSON.
  I loader numerici rifiutano gli split ufficiali fuori dal Final Protocol.
  Il launcher mostra i passaggi di ratifica e approvazione usati dal backend.
- **R1-039.** M5 resta facoltativo. Quando viene avviato, il runner lega le
  evidenze della sua conclusione alla campagna. M5 e il freeze condividono
  un lock sulla campagna. L'avvio del freeze viene registrato prima di
  scrivere le copie dei suoi artefatti, e chiude l'ingresso di M5.
- **R1-010.** Selection e calibration rimangono disgiunte per identificativo.
  La loro dipendenza statistica e il modo di dichiararla restano decisioni
  metodologiche. R.2-B preserva popolazioni, metriche e doppio freeze.

---

## 7 dicembre 2026 — R.2-C: regressioni dei modelli e stabilità del kernel

**Stato:** verificato nel perimetro R.2-C. Gianluca ha verificato il piano,
le impronte cumulative e quelle dei tre documenti personali. Su CPU, la
suite sintetica ha superato 199 test e 62 sottotest in 8,13 s.
Evidenze in `~/Downloads/R2C.ver29k/`. SHA-256 di `pytest.log`
`72529d643f9c33f95a82f38c72c320d9ac86113be0e8a9321528c72155075978`.

- **R1-013.** Le fixture esercitano TSMixer e TCN-Delay con batch sintetici
  preprocessati, padding variabile, gradienti causali, loss mascherata,
  ablation e reload. I due optimizer step sono test unitari, uno per
  modello. Il replay sintetico applica la ricetta vigente e porta TSMixer
  attraverso M2, M3 e M4 con tutti e tre i seed. Le famiglie ammesse e
  il piano restano quelli del manifest già verificato.
- **R1-014.** Una sola fixture CLI conserva i casi precedenti e aggiunge
  TSMixer e TCN-Delay.
- **R1-015.** Con ritardo a 0,5 giorni e sigma 0,01, i logaritmi dei pesi
  più grandi sono -1250. In float32 i pesi diventano zero e la divisione
  per la loro somma produce NaN. Centrare le distanze al quadrato sul
  tap più vicino prima della softmax conserva la normalizzazione gaussiana.
  La fixture verifica i valori e il gradiente analitico del caso limite,
  e confronta il kernel ordinario con la formula diretta in float64.
  Il modello rifiuta lunghezze giornaliere oltre i tensori del batch.
- **R1-033.** La procedura canonica è pytest anche per i casi unittest.
  L'oracolo E.3 verifica la stessa impronta per il file dei docenti nel
  checkout o per una copia esterna. Il file originale viene preservato.

---

## 7 dicembre 2026 — R.2-D: verifica indipendente e recovery tecnico

**Stato:** R.2-D verificata su CPU e R.2 conclusa nel perimetro autorizzato.

La seconda suite eseguita da Gianluca ha superato **206 test e 62
sottotest in 8,55 s**. Verificate le 42 impronte del candidato (39 file
interessati e 3 file protetti), i tre documenti personali, l'applicabilità
inversa della correzione e la pulizia del diff. Evidenze del rerun in
`~/Downloads/R2D-fix.VuJqbF/`. SHA-256 di `pytest.log`
`42ce515e57f89d17b9bee5ebeb018ff38ac8f2e3af177bca3977ab3dd94b5867`.

Il collaudo ha usato fixture sintetiche. Restano aperti il conteggio
numerico del supporto fit, l'identificazione numerica dello snapshot e le
decisioni collegiali su WIS, indipendenza selection/calibration, coincidenze
TRAIN/ID, famiglie ammesse ed eventuale M5. R.3 richiede il riscontro
della 05.0 sulla struttura proposta.

La prima suite R.2-D ha registrato 205 test e 62 sottotest superati, un
test fallito in 8,04 s. Il verificatore costruiva il confronto ufficiale
dalle sole righe overall e perdeva le colonne macro che il produttore
conserva nel CSV. Ora ricostruisce la tabella completa prima del filtro,
mantenendo lo schema pubblicato. La lettura CSV usa la precisione
predefinita di pandas, come indicato dall'avviso di deprecazione.
Evidenze del primo tentativo in `~/Downloads/R2D.tAe6Sa/`. SHA-256
di `pytest.log` `0a085a6ab14dd6a885c83a6756ac4b226526713c1b3202e906cc3e585b74162e`.

- **R1-004.** Ispezione legacy v1 in sola lettura. Usa il manifest e le
  copie congelate dell'epoca, verifica gli hash e i legami, accetta una
  copia della selezione spostata. I gate operativi conservano la v2.
- **R1-011 e R1-037.** Il loader custom è inference-only già in lettura:
  ignora i membri del target, verifica i file risolti e i sidecar, e
  disabilita pickle per default. Gli archivi originali distribuiti e
  quelli custom esplicitamente dichiarati fidati possono contenere array
  object. Questo controllo di provenienza non certifica i byte numerici
  dello snapshot reale.
- **R1-020 e R1-036.** Replay opzionale del forward neurale appaiato sulla
  selection autorizzata. Ricalcolo indipendente di statistiche e intervalli
  bootstrap. Verificatore offline delle sessioni V con metriche e tabelle
  ricostruite dagli artefatti NPZ, inclusi ID, maschere, lead e clima.
  Le prove di questo blocco usano fixture sintetiche.
- **R1-021.** Lock con proprietario, recovery POSIX sullo stesso host e
  archivio delle prove dell'interruzione. Campagna e valutazione possono
  riprovare con motivazione tecnica in un nuovo tentativo. Il launcher
  indirizza al recovery senza eliminare direttamente i lock. La
  calibrazione conserva il gate di tentativo unico e la revisione tecnica
  dopo un'interruzione. Il resume dell'optimizer resta fuori perimetro.

## R.3 · Blocco 1 · Core e utility condivise

- Il preflight ha confermato il branch `gianluca` su `bf196da8`, lo staging vuoto,
  i sei head remoti, le 42 impronte finali di R.2 e le tre impronte personali.
  La chiusura del Decision Log era già applicata.
- Hash dei file e JSON atomico confluiscono in `src/core/artifacts.py`. Il JSON
  conserva codifica, formattazione e rifiuto dei valori non finiti. Ogni
  scrittore usa un temporaneo proprio. Il recovery conserva lock, ricevute
  e regole di convalida, usando la stessa funzione SHA-256 per i file.
- `src/core/paths.py` conserva le due politiche. La pipeline esclude output
  sovrapposti alle sorgenti in entrambe le direzioni. Il trainer continua
  a escludere l'output dentro DATA o nella directory di un archivio custom.
- `src/core/runtime.py` conserva seed globale, priorità CUDA/MPS/CPU, errori
  del dispositivo esplicito e fallback MPS disattivato per i processi
  interessati. Il controllo strutturale dei batch va in
  `src/data/batch_validation.py`; gli import utilitari storici delegano.
- L'identità operativa confluisce in `src/core/identity.py`. Algoritmo, campi
  e perimetro di R.2 restano gli stessi. I nuovi moduli ricadono in
  `src/**/*.py` e cambiano il digest operativo. Restano validi i gate
  che rifiutano un'identità diversa nei flussi operativi.
- Il collaudo di questo blocco è registrato a parte dopo l'esecuzione locale
  su fixture sintetiche CPU. R1-008 prosegue con la verifica del perimetro
  dopo la migrazione dei pacchetti e R1-022 con la separazione dei servizi.

Collaudo locale di Gianluca per il blocco 1, con fixture sintetiche CPU.
Impronte e controlli Git conformi. Il dry-run storico con `all` ha
prodotto i comandi CNN-GRU-D e TFT senza creare la directory di output.
Suite mirata: 97 test e 25 sottotest in 8,35 s. Suite completa: 210 test
e 64 sottotest in 8,54 s. Identità del codice
`d47cb7968692543f2268e6b475897d9652d8d1b8de01b6ee87bfcaa258effff4`.
Evidenze in `~/Downloads/R3-1.WRurLS/`. SHA-256 di `pytest.log`
`0dc5fd954af7a22d3a5ff108cbb791a617722dabc86b9d46de335fdb0d339757`.

## R.3 · Blocco 2 · Registry e servizi

- **R1-016.** `src/modeling/registry.py` risolve le cinque architetture
  disponibili. `all` nella pipeline P.5.2 espande CNN-GRU-D e TFT.
  La campagna ammette CNN-GRU-D, TFT, GRU compatta e TSMixer, con
  associazioni C/T/G/M confrontate con il piano congelato. TCN-Delay
  resta disponibile per l'esplorazione e per i checkpoint compatibili.
- **R1-022.** Il trainer integrato, l'I/O dei checkpoint e la produzione
  del report hanno ingressi applicativi. Il builder del manifest, il
  controllo degli artefatti P.5.2 e Ridge e la verifica degli abbinamenti
  P.5.4 sono richiamabili senza importare i rispettivi ingressi CLI.
- Campagna e workflow del Final Protocol sono in `src/protocol/`.
  Gli ingressi storici conservano parser, comandi e deleghe. Nomi degli
  endpoint, argomenti e campi dei checkpoint, gate e verifiche in sola
  lettura conservano le convenzioni dei candidati precedenti.
- Le impronte operative cambiano per i file spostati e aggiunti. Il
  piano e il manifest E.1 conservano le impronte ratificate. Il collaudo
  del blocco 2 è da registrare dopo l'esecuzione di Gianluca.

Primo collaudo locale del blocco 2. Impronte, identità, piano e CLI
storiche conformi. La suite mirata ha riportato un test fallito, 111 test
e 42 sottotest superati in 8,17 s. La fixture di `test_metadata_subset`
sostituiva `rows` nel wrapper storico e lasciava attiva la lettura del
builder canonico sulla directory sintetica vuota. Il log è in
`~/Downloads/R3-2.AV7euI/pytest-mirate.log`, SHA-256
`7f02fe181e89787f1d92d01d36b663b60c04359926f356fd5c8697043ef26d61`.

La correzione collega la fixture al builder canonico e il test E.3.3 di
approvazione al servizio di campagna che applica il gate. Entrambi
continuano a usare fixture sintetiche. L'identità operativa del blocco
resta `5a25d683cadeb2248a4cf31651b0cb722c7f1578919f3f59b6d0bf5732a6c7d0`.

Riesecuzione di Gianluca dopo la correzione, su fixture sintetiche CPU.
Suite mirata: 121 test e 42 sottotest in 7,87 s. Suite completa: 213 test
e 64 sottotest in 8,55 s. Identità e 95 impronte conformi, piano e CLI
storiche verificati. Evidenze in `~/Downloads/R3-2-fix.JCyzck/`.
SHA-256 di `pytest.log`
`a6c92bef7d1a3e97a8381983b7c0ddb920cd22d1678bae5da9bd7bcd0fe68a2b`.

## R.3 · Blocco 3 · Migrazione dei pacchetti

- Preprocessing, dataset, scaler, split e Data Contract sono in `src/data/`.
  Valutazione, report e verificatori condivisi sono in `src/evaluation/`.
  I modelli, il training, le loss e la calibrazione sono in `src/modeling/`.
  Manifest, pipeline e servizi del protocollo sono in `src/protocol/`.
- Gli ingressi eseguibili sono in `src/cli/`. Gli ingressi storici
  conservano gli argomenti e delegano. Gli import storici dei moduli
  applicativi risolvono agli oggetti canonici. La CLI storica di
  calibrazione conserva il gate del Final Protocol.
- Il loader dell'oracolo punta ancora al file fisico
  `src/Eval/metrics.py`. Il manifest, la lista crop60, lo script docente
  e l'EDA conservano le impronte. I percorsi predefiniti dei checkpoint
  CNN-GRU-D e TFT restano in `Modelli/checkpoints/`.
- L'identità operativa include implementazioni canoniche e wrapper.
  Il pin del runner Ridge per nuove sessioni, campagna e freeze usa
  `src/evaluation/ridge_runner.py`. L'ispezione delle sessioni storiche
  mantiene le impronte memorizzate e i gate che richiedono identità
  correnti continuano ad applicarli.
- Il collaudo del blocco 3 è da registrare dopo l'esecuzione di Gianluca.

Collaudo locale di Gianluca per il blocco 3, con fixture sintetiche CPU.
173 impronte conformi, piano e dry-run storici e canonici identici.
Suite mirata: 104 test e 34 sottotest in 7,74 s. Suite completa: 216 test
e 65 sottotest in 8,12 s. SHA-256 di `~/Downloads/R3-3.FqOnmd/pytest.log`
`6910ce2b0919c5101705a316488e927c4b159a760ea8a7963581629b2e27cd87`.

## R.3 · Blocco 4 · Quantili, report e fixture

- **R1-023.** Le cinque teste neurali riusano la somma del delta
  all'anchor e le due semilarghezze softplus in `src/modeling/quantiles.py`.
  I livelli parametrizzati e le chiavi dello state dict conservano
  struttura e posizione.
- **R1-034.** `greenearthnet.window_counts.v1` esplicita le finestre
  della popolazione e quelle con almeno un target che supera la maschera
  e la soglia raw. `n_valid` conta i target. Il campo storico
  `n_windows` conserva la popolazione nei report densi e le finestre
  valutate nelle tabelle avanzate. I macro contano l'unione delle
  finestre, evitando la doppia somma. Il ricalcolo dei report salvati
  riconosce le due versioni. Le tabelle congelate della campagna e
  ufficiali conservano la proiezione storica.
- **R1-035.** Il launcher ordina le righe per selection, run ed endpoint.
  Il riepilogo lega ciascun run addestrato alla ricetta, agli ID di fit e
  selection, allo scaler e al checkpoint. Due run con la stessa ricetta
  conservano identità distinte. Le aggregazioni scientifiche M0–M4
  seguono le ricette e le regole del piano.
- Le fixture NPZ condivise sono in `tests/fixtures_preprocessing.py`.
  Il collaudo del blocco è da registrare dopo l'esecuzione di Gianluca.


## R.4 - Validazione integrata (7 dicembre 2026)

- R1-019: tutti e cinque i modelli verificati su CPU e MPS con
  fixture sintetiche, seed fissato, forward, backward e AdamW.
  Fallback MPS disabilitato. Determinismo globale non garantito.
  CUDA rinviata alla validazione Colab.
- R1-038: verificati rendering effettivo, esportazione JSON/CSV/NPZ
  e segnalazione esplicita dei fallimenti di rendering climatico
  e reliability.
- Ripristinata la compatibilita CLI di Modelli.pipeline.
- Aggiunti tre casi di regressione. Suite cumulativa finale:
  222 test e 65 sottotest superati.
- Nessuna modifica alle architetture, alle metriche scientifiche,
  al preprocessing, allo scaler o al protocollo sperimentale.
- Nessun accesso ai dataset ufficiali e nessuna campagna scientifica.
- Evidenze iniziali R.4: ~/Downloads/R4.GTVPZ4.
- Chiusura tecnica subordinata alla ratifica della 05.0.

Evidenze del collaudo finale: `/Users/gianlucaaddorisio/Downloads/R4-fix.JLvktv`.


## R.5 - Allineamento documentale (7 dicembre 2026)

**Contesto e stato:** R.3 e R.4 ratificate dalla madre operativa. R.3.4: 219 test e 65 sottotest sintetici CPU, 177 impronte; R.4: 222 test e 65 sottotest CPU, 178 impronte, 52/52 ingressi per import e cinque architetture verificate sinteticamente su CPU/MPS. Il presente aggiornamento documentale non costituisce una nuova validazione funzionale o una ratifica scientifica. La chiusura R.5 resta subordinata all'applicazione e alla verifica locale della patch e al riscontro della 05.0.

La cronologia precedente conserva i nomi dei file, i digest, le popolazioni e le evidenze delle rispettive epoche; riferimenti a documenti poi accorpati (come `docs/validation.md` e `docs/data_contract.md`) sono storici. Le istruzioni correnti sono nel [README](README.md), nelle guide [architettura](docs/architecture.md), [dati](docs/data.md), [modelli](docs/models.md) ed [esperimenti](docs/experiments.md). L'EDA originaria rimane byte per byte invariata, insieme ai sorgenti, alle configurazioni, ai test, ai requisiti e ai documenti personali.

- Identita operativa R.4 da preservare: `2beb68e66c4423efae026babf8db4720e8ef5ee2d279ac5856ecada14fd80a73`.
- Piano da preservare: `f0accc2f843bd05d0ec08672ce72072907f8e9af3529b15874fdd2cd0c451395`.
- Protocollo corrente: crop60, fit 40.408, selection 5.491, calibration 5.520; quattro riferimenti C/T/G/M nel piano, TCN-Delay disponibile fuori M0-M4, 18 training e massimo 264 epoche M1-M4; M5 opzionale.
- R1-024: fallback probabilistici differenti esplicitati; non modificati, incidenza reale non certificata.
- R1-025: supporto dei calibratori distinto dal supporto raw delle metriche; scelta E.3 conservata, nessuna nuova ratifica WIS.
- R1-026: confronto daily/compact non identifica la sola architettura; limite interpretativo dichiarato.
- R1-027: lead da fine history distinto dal tempo dall'ultima acquisizione, senza cambiare la definizione dei report.
- R1-028: EDA e split precedenti contestualizzati; possibile sovrapposizione con reservation corrente non eliminata.
- R1-029: ritardi TCN per strato, padding, interpretazione del picco del kernel e fixed_delays documentati; pesi dei kernel ancora addestrabili.
- R1-030: guide operative, registry, CLI, testing, conteggi, metriche, gate e stato delle verifiche riallineati.

### Registro cumulativo R.1 (39 rilievi)

Stato risultante dal perimetro documentale R.5, con le chiusure documentali da confermare nel collaudo locale. Le ratifiche R.2-R.4 sono conservate; un limite esplicitato non equivale a un problema scientifico risolto.

| Rilievi | Stato | Destinazione / evidenza |
|---|---|---|
| R1-001, 002, 004, 008, 011, 013, 014, 015, 017, 031, 033, 036 | Risolti | R.2 ratificata |
| R1-016, 022, 023, 034, 035 | Risolti | R.3 ratificata; correzione CLI in R.4 |
| R1-038 | Risolto nel perimetro verificato | R.4 ratificata: rendering, export, warning |
| R1-027, 029, 030 | Risolti documentali, verifica locale R.5 richiesta | Definizioni lead, TCN e documentazione corrente |
| R1-005, 009, 039 | Mitigati/condizionati | WIS, scope campagna, M5 e approvazioni |
| R1-006, 018 | Mitigati; attestazione numerica pendente | Supporto fit e inventario NPZ da fonte fidata |
| R1-019 | Mitigato | CPU/MPS attestati; CUDA rinviata a R.7, determinismo globale non garantito |
| R1-020, 021, 032, 037 | Mitigati/condizionati | Replay, recovery, materializzazione vs consumo, pickle e provenienza |
| R1-024, 025, 026, 028 | Limiti scientifici esplicitati, non eliminati | Fallback, supporti, confronto rappresentazioni, EDA storica |
| R1-010 | Aperto, decisione metodologica | Dipendenza selection/calibration e questioni connesse |
| R1-003 | Rinviato | R.6, checkout scientifico pulito con salvaguardia dei documenti personali |
| R1-007, 012 | Rinviati | R.7, portabilita Colab, RAM/VRAM e CUDA |

Bilancio dopo esito positivo R.5: 21 risolti (di cui tre documentali), 14 mitigati/condizionati o limiti esplicitati, 1 decisione metodologica aperta, 3 rinviati. Totale 39.

Restano esplicitamente pendenti: ratifica supporto WIS, dipendenza selection/calibration, coincidenze TRAIN/ID, attestazione numerica dello snapshot reale e supporto fit, scelta definitiva delle architetture ammesse, eventuale M5. Non si introducono nuove scelte di metodologia. La procedura di verifica R.5 controlla la patch, tutte le impronte del candidato (incluse quelle dei documenti personali in locale), i link interni, il piano e i comandi in modalita non operativa; riutilizza le evidenze R.4 senza rieseguire la suite completa per sole modifiche documentali. Nessun training, freeze operativo, calibration, valutazione ufficiale, commit, push o merge. R.6 non autorizzata da questo aggiornamento.

## A.1 — TCN-Delay ammessa nella campagna (8 dicembre 2026)

**Decisione.** TCN-Delay (`tcn_delay`) diventa la quinta famiglia di riferimento della campagna, con sigla D, accanto a C/T/G/M.

**Motivazione.** Prima la campagna addestrava solo C/T/G/M. Una famiglia esclusa da M1 non può ottenere una WIS sulla selection, quindi non può mai diventare finalista. L'amendment arriva prima di qualsiasi training scientifico: nessun risultato M1-M4 o ufficiale ha guidato la scelta.

**Modifiche al piano** (`configs/experiment_plan.json`):
- `reference_models.D`: `tcn_delay`, hidden 64, 3 blocchi, ff_dim 128 (configurazione base del modello).
- M0 e M1 includono D; M1 `max_runs` passa da 4 a 5.
- M3 `reduced_capacity.D`: hidden 32, ff_dim 64.
- Budget M1-M4: 19 training, 272 epoche, 42.976 step con batch 256 (85.952 con batch 128).
- Ablation M2, M4 e M5 invariati: `fixed_delays` resta fuori dal piano; A3/A4 si applicano a D se D è il migliore riferimento M1.
- SHA-256 del piano: da `f0accc2f843bd05d0ec08672ce72072907f8e9af3529b15874fdd2cd0c451395` a `8764c0ce7d4a199dbfec10e8158883aa45d371f4f0b9eb13430da0bd96b37684`.

**Codice.** `CAMPAIGN_REFERENCES` nel registry, `PLAN_SHA256`, cap di 19 run in `campaign.complete`, test della campagna, del registry e del final protocol.

**Da ratificare.** Lo `status` del piano resta una proposta: l'amendment va approvato dal gruppo insieme alla scelta definitiva delle famiglie.

## A.2 — Ricetta A5 `contrastive_aux` per TCN-Delay in M2 (8 dicembre 2026)

**Decisione.** M2 aggiunge la ricetta A5: TCN-Delay con loss di training pinball + 0,1 · InfoNCE fra lo stato ai giorni target e la variazione osservata degli indici (allineamento contrastivo stile CLIP), confrontata con il riferimento D di M1.

**Motivazione.** Verificare se una rappresentazione del meteo allineata alla risposta della vegetazione migliora la previsione. È un intervento additivo, non una rimozione: entra nello slot M2 perché applica un solo intervento a una famiglia e segue la stessa regola di promozione (guadagno di S di almeno l'1%). Se viene promossa e D arriva in finale, nel report la versione con λ=0 è l'ablation del modello finale. L'amendment precede qualsiasi training scientifico.

**Modifiche al piano** (`configs/experiment_plan.json`):
- M2 `max_runs` da 4 a 5; variante A5 con parent D e parametri fissati (λ 0,1, dimensione 32, temperatura iniziale 0,07, input vegetazione = variazione dall'ultimo valore osservato, negativi esclusi = stessa finestra e stessa area con periodo sovrapposto).
- Budget M1-M4: 20 training, 280 epoche, 44.240 step con batch 256 (88.480 con batch 128).
- SHA-256 del piano: da `8764c0ce7d4a199dbfec10e8158883aa45d371f4f0b9eb13430da0bd96b37684` a `f92d990b077e47b69a3f0c896f256cf2ecb4527cb0549180834775f382d9116a`.

**Codice.** Ricetta `contrastive_aux` in `ablations.py` (solo `tcn_delay`); `enable_contrastive` e `aux_loss` in `tcn_delay.py`; `info_nce` in `losses.py`; termine ausiliario solo in training in `run_epoch` (validation e checkpoint restano sulla sola pinball); area e periodo come metadati del batch in `contracts.py` (fuori da `MODEL_INPUT_KEYS`); A5 in `campaign_design.py`; cap di 20 run in `campaign.complete`; `PLAN_SHA256`; test dedicati in `tests/test_contrastive_aux.py` e aggiornamento dei test di campagna e final protocol. Nel menu interattivo, scegliendo TCN-Delay, si può addestrare anche la variante con la stessa ricetta e confrontarle sulla selection.

**Da ratificare.** Lo `status` del piano resta una proposta: l'amendment, il budget aggiuntivo (+1 run, +8 epoche) e la scelta di λ vanno approvati dal gruppo.

## 12 dicembre 2026 — Chiusura della campagna e allineamento documentale

**Stato documentato:** campagna scientifica conclusa, doppio freeze e valutazione ufficiale completati. Le sezioni precedenti sono cronologiche: le indicazioni di attesa, i percorsi precedenti al consolidamento e le versioni A.1/A.2 del piano non rappresentano più lo stato operativo corrente. Non si riscrivono retroattivamente decisioni o hash.

### Popolazioni e preprocessing

Il TRAIN originale (104.699 finestre) è stato filtrato secondo la lista docente crop60, soltanto sul TRAIN: 55.298 finestre, 31 aree. Il taglio temporale e la reservation deterministica per finestra producono fit 40.408, selection 5.491, calibration 5.520, purged 3.879. Le 49.401 finestre fuori crop60 non partecipano alla campagna. Scaler, regressioni e pesi sono fit-only; selection e calibration sono disgiunte per ID, non indipendenti. Si conservano le rappresentazioni daily/compact, la normalizzazione arcsinh e le maschere del Data Contract. Le evidenze EDA storiche precedono il protocollo definitivo.

### Campagna e selezione

Commit di training `bd3f20db9220f4e8934e0d1601a63f20e9876c6c`; piano effettivo SHA-256 `641fdcf870dd6aa7185c08c1eb7d36915320c55a30562097427270126819fd27`. M0: pilot delle cinque famiglie, non ranking. M1–M4: 20 training scientifici, 279 epoche, 44.082 aggiornamenti, CUDA/Tesla T4, batch 256. M5 non eseguito. Le cinque reti di M1 superano le baseline probabilistiche sulla selection. M2 valuta quattro rimozioni e InfoNCE a seed 42; `no_calendar` migliora C, `no_future_weather` peggiora C del 6,23%, InfoNCE migliora D del 3,44%. `fixed_delays` non è una ricetta eseguita: nessun isolamento del contributo dei ritardi apprendibili. WIS raw sulla selection guida il confronto, pinball normalizzata la selezione del checkpoint per run. La ratifica WIS è registrata automaticamente (`approved_by: ["automatica"]`), non attestata come approvazione collegiale. Il freeze contiene i nominativi registrati, non una verifica indipendente del consenso.

M3 seleziona C_H3 (`no_calendar`, hidden 96, 48 canali, 105.714 parametri) e G_H1 (hidden 64, 39.660 parametri). Il tuning riduce i parametri CNN del 42,20%, senza ridurre il tempo di training osservato a pari budget. M4 conferma il ranking individuale C > G sulla selection per seed 42/43/44. Il seed di consegna è 42 come previsto; i checkpoint non sono selezionati dal test. Ensemble raw a pesi 0.5/0.5 dei due quantili raw, 145.374 parametri totali, WIS selection migliore di C_H3 dell'1,51%. Endpoint designato `ensemble_calibrated`; fattori empirici per VI stimati dopo il freeze della selezione, senza cambiare la mediana o i pesi. Nessuna garanzia conformale dimostrata.

### Valutazione, limiti e consegna

`official_attempt_001` registra 12 endpoint sui tre split ufficiali, 36 combinazioni. MAE pooled dell'endpoint designato ID/OOD-S/OOD-T = 0.05294/0.06856/0.05735; WIS = 0.03541/0.04606/0.03900; coverage = 75,96%/74,05%/73,24%. Gli score per VI/split dei docenti e gli score pooled sono distinti; MASE e CRPS seguono `metrics.py` originale. L'ensemble supera la migliore baseline statistica in MAE del 13–16% circa; la Ridge calibrata peggiora fuori campione rispetto alla OOF. Restano dipendenza delle finestre, differenze di rappresentazione, undercoverage, incertezza sulla comparabilità del benchmark e assenza di risultati Hidden. Nessun nuovo training, modifica della selezione o ricalibrazione sui test. I conteggi e le evidenze di collisione non autorizzano una deduplicazione del dataset.

Al momento dell'allineamento il `main` esaminato è `0501026d600f526aa4d7ff213cd434d728a8c16d`, distinto dall'identità scientifica congelata. `run_evaluation.py` è l'ingresso supervisionato di consegna; usa i due checkpoint non calibrati, lo scaler condiviso e il record originale `ensemble_calibration.json`. Non sostituisce le verifiche di V. Il formato Hidden etichettato è stato comunicato il 4 dicembre; il dataset non è disponibile. La pubblicazione degli artefatti rimane sospesa, nessuna relazione scientifica separata. Il refactoring del codice richiede controllo finale della documentazione e della compatibilità del runner, senza toccare la campagna conclusa.

Riferimenti correnti: [dataset](docs/data.md), [modelli](docs/models.md), [esperimenti](docs/experiments.md), [architettura](docs/architecture.md). Evidenze locali: archivi della campagna, della sessione ufficiale e pacchetto analitico definitivo (incluso `consolidation/`); non dichiarati disponibili sul repository.

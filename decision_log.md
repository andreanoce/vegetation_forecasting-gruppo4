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

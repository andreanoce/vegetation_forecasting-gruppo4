# Evidenze di validazione — Preprocessing Foundation v0.1.0

**Data:** 1 dicembre 2026. **Stato al 1 dicembre 2026:** verifiche P.4 concluse; branch pubblicato, integrazione in main da completare.

## Perimetro

Verifica del preprocessing, non delle prestazioni di forecasting. I dati sono quelli originali di `PROJECT.zip`. Nessun modello addestrato, nessuna statistica stimata su ID/OOD-S/OOD-T, nessuna finestra rimossa dagli split ufficiali. Il train ufficiale comprende 104.699 finestre, di cui 6.510 escluse dal protocollo interno. La validation combinata non viene contata una seconda volta.

## Risultati effettivi

| Controllo | Mac di sviluppo, P.4 | Linux CPU, P.4 |
|---|---|---|
| Test automatici | 22/22, 0,541 s | 22/22, inclusi 7 test di regressione |
| Assegnazioni del train | 104.699; hash coincidente | Confermate nelle diagnostiche P.2/P.3 |
| Provenienza scaler | 81.476 finestre, hash ID coincidente | Confermata dalla verifica del fit |
| Caricamento e batch iniziale | 6/6 split | 6/6 split |
| Iterazione esaustiva dei batch | 133.612 finestre, 1.046 batch | 133.612 finestre, 1.046 batch |
| Validation combinata | Unione esatta degli ID val_s e val_t (16.713) | Unione esatta degli ID val_s e val_t |
| Backend | Round-trip scaler su MPS superato | Round-trip scaler su CPU superato |

Ambiente Linux: Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu. Sul Mac e' stata utilizzata la `.venv` del repository con le dipendenze condivise; i log P.2/P.3 e P.4 confermano la riuscita dei controlli, inclusi i 22 test e la verifica esaustiva. Le versioni del runtime Linux non coincidono con quelle del Mac.

### Integrazione esaustiva Linux e Mac (batch size 128)

| Split | Finestre | Batch | Target validi / elementi | Errore assoluto massimo round-trip | Collisioni semantiche |
|---|---:|---:|---:|---:|---:|
| train | 81.476 | 637 | 733.284 / 733.284 | 2,384e-7 | 0 |
| train_val_s | 4.209 | 33 | 37.881 / 37.881 | 1,788e-7 | 0 |
| train_val_t | 12.504 | 98 | 112.536 / 112.536 | 1,788e-7 | 0 |
| val_id | 3.336 | 27 | 30.024 / 30.024 | 1,192e-7 | 357 |
| ood_s | 25.576 | 200 | 230.184 / 230.184 | 1,788e-7 | 2.618 |
| ood_t | 6.511 | 51 | 58.599 / 58.599 | 1,788e-7 | 645 |
| Totale | 133.612 | 1.046 | 1.202.508 / 1.202.508 | 2,384e-7 | 3.620 |

Le numerosità, i conteggi delle collisioni e gli errori massimi per split riportati nella tabella coincidono nei log Linux e Mac. Tutti i batch hanno superato la verifica del Data Contract: forme, finitezza, padding, maschere, posizioni, placeholder, coerenza dei canali daily/compact e inversa sui target validi. Gli ID posizionali sono univoci e le partizioni interne sono disgiunte. L'hash degli identificativi non certifica l'integrita' numerica dei dati, e la distinzione tra ID posizionali di split ufficiali non dimostra l'assenza di correlazioni o osservazioni fisiche condivise. Il conteggio delle collisioni indica righe successive alla prima con la stessa chiave semantica, non necessariamente copie identiche.

### Impronte riproducibili

- SHA256 assegnazioni del train: `19a4e374a7e433666b29fa06ef5647e3cf6fb94e63d06588c26bf9f157ecfd2d`
- SHA256 degli ID del fit: `a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320`
- Scaler fit-only: massimo scostamento delle medie in deviazioni standard ufficiali 0,139349 (feature) e 0,045924 (target).

## Riproduzione delle verifiche

```bash
python -m compileall -q src scripts tests orchestrator.py
python -m unittest discover -s tests -v
python -m scripts.split_diagnostico
SCALER_PATH="$(mktemp -d)/scaler_fit_only.json"
python -m scripts.scaler_diagnostico --save "$SCALER_PATH"
python -m scripts.verifica_integrazione --scaler-path "$SCALER_PATH" --batch-size 128
```

La suite sintetica usa dati temporanei e non richiede l'archivio ufficiale. La verifica esaustiva richiede la versione del dataset e il protocollo di splitting di questo rilascio; conteggi e impronte attesi sono intenzionalmente specifici dello snapshot. Il controllo finale su MPS/CUDA/CPU e' un test di round-trip dello scaler sul device, non un test di training. Il preprocessing dei batch avviene sulla CPU. L'output contiene anche i tempi di esecuzione locali, che non sono benchmark comparabili fra hardware diversi.

## Criteri di accettazione e limiti

- Suite sintetica superata, diagnostiche e verifica esaustiva coerenti con le evidenze attese.
- Revisione del diff e dello staging: nessun dato, ambiente virtuale o artefatto pesante; decisioni metodologiche insieme al relativo codice.
- Documentazione e Data Contract disponibili; percorsi portabili e scaler riproducibile.
- Prima del merge: prova da un clone o worktree pulito, dipendenze installate e dataset configurato localmente; verifica degli aggiornamenti concorrenti dei branch; revisione del gruppo e autorizzazione esplicita.
- Restano aperti l'Hidden Test reale, la compatibilita' effettiva dei modelli CNN-GRU-D e TFT, l'evaluation end-to-end, l'EDA approfondita e gli esperimenti. Non si dichiara assenza assoluta di leakage o generalizzazione dimostrata soltanto sulla base di questi test.

## Verifica del codice pubblicato e stato della chiusura

Il 1 dicembre 2026 il commit `0511b283f87560aff35686bad692c2d96b7fdbb4` è stato pubblicato su `gianluca/preprocessing`. I 16 file Python tracciati coincidono byte per byte (hash blob Git) con il codice usato per le verifiche Linux di P.4. Una nuova esecuzione dei 22 test in una directory temporanea, contenente soltanto quei file Python, è riuscita; anche la stima e la serializzazione dello scaler sono riuscite con le statistiche attese. La successiva verifica dell'orchestratore in tale directory è stata interrotta dal limite di tempo del runtime Linux, non da un errore diagnostico del codice. Questo controllo non sostituisce la prova da un worktree Git pulito sul Mac con le dipendenze del repository.

La replica esaustiva P.4 sul Mac è stata completata con successo. Prima del tag restano la prova finale del checkout pulito, la revisione del gruppo e il merge autorizzato. La pubblicazione del branch non equivale al rilascio nel main.

---

## Validazione integrazione A.5.1a - 1 dicembre 2026

Branch: gianluca/integration.

### Test automatici

- CPU: 36/36 test superati.
- MPS: 13/13 test di integrazione superati prima
  dell'aggiunta del test di regressione della CLI.
- Tutti i 22 test della Preprocessing Foundation superati.
- Parsing delle modalita' train, eval e predict verificato.

### Scaler e protocollo

- Scaler fit-only stimato su 81476 finestre.
- SHA256 degli ID del fit:
  a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320
- Serializzazione e round-trip superati.
- Nessun utilizzo degli split ufficiali ID/OOD.

### Smoke test su dati reali

Configurazione: 32 finestre di fit, 8 di validation spaziale,
8 di validation temporale, batch size 8, una epoca.

| Modello | Device | Train loss | Val selection loss |
|---|---|---:|---:|
| CNN-GRU-D | CPU | 0.103074 | 0.123329 |
| CNN-GRU-D | MPS | 0.102583 | 0.123474 |
| TFT | CPU | 0.168494 | 0.155726 |
| TFT | MPS | 0.170399 | 0.165982 |

Tutti i run hanno completato training ed evaluation.
288 target validi nel fit, 72 per ciascuna validation.
Zero batch saltati e zero quantile crossing.

### Verifica degli artefatti

- Quattro checkpoint verificati.
- 24 export NPZ dei training verificati.
- Shape delle predizioni: (8, 3, 3, 3).
- Predizioni finite, quantili ordinati e ID univoci.
- Scaler e provenienza presenti nei checkpoint.
- Reload indipendente CNN-GRU-D su CPU:
  predizioni e sample ID esattamente identici all'originale.

### Esito e limitazioni

A.5.1a tecnicamente validata.

Gli smoke test non costituiscono esperimenti di performance
e non autorizzano una scelta architetturale definitiva.
Calibrazione, fine-tuning, Hidden Test reale, training completo
e convenzioni metriche definitive rimangono da verificare.

---

## Validazione A.5.1b - 1 dicembre 2026

- CPU: 43/43 test automatici superati.
- MPS: 7/7 nuovi test automatici superati.
- Training generale: 128 finestre di fit, una epoca.
- Reservation: 25% delle aree per ciascuna validation.
- 32 finestre per ciascun subset di selection e calibration.
- Calibration empirica CPU/MPS completata.
- 192 osservazioni valide per indice nella calibration.
- Fattori NDVI/GNDVI/EVI: 0.601588, 0.656178, 0.523014.
- Coverage empirica dopo calibration: 80.2083% per indice.
- Mediane, pesi originali e sample ID invariati.
- Fine-tuning climatico Csa: 16 finestre per variante.
- Due optimizer steps per ciascuna variante addestrata.
- CPU: fine-tuning senza freeze.
- MPS: freeze di CNN ed encoder verificato.
- Reload dei checkpoint calibrati: predizioni identiche
  alle rispettive esecuzioni originali.
- Verifica degli artefatti CPU/MPS superata.
- Predict calibrato su dati sintetici senza target superato.
- Nessun utilizzo degli split ufficiali ID/OOD.

Esito: integrazione A.5.1b validata tecnicamente.

La calibrazione e' un'implementazione indipendente di riferimento.
Rimane aperto il confronto con il modulo originale di Gabriele.
Gli smoke test non costituiscono evidenze di superiorita'
predittiva. Protocollo scientifico definitivo demandato ad A.5.2.

## Validazione P.5.1 - 1 dicembre 2026

- Suite automatica: 49/49 test superati.
- Manifest verificato sul Dataset reale.
- Fit: 81.476 finestre.
- Selection spaziale/temporale: 3.361 / 9.551.
- Calibration spaziale/temporale: 848 / 2.953.
- Escluse: 6.510 finestre.
- Seed differenti: stessi ID, scaler, codice e target.
- Reload MPS: predizioni, ID e maschere identici.
- Fine-tuning: manifest, ricetta e reservation ereditati.
- Budget identico fra le varianti di fine-tuning.
- Reload specialistico: selection spaziale del parent
  ricostruita senza includere la calibration.

Verifiche esclusivamente tecniche, non risultati scientifici.
Nessuna calibrazione definitiva o valutazione ufficiale.

## Validazione P.5.2 - 1 dicembre 2026

- Suite automatica: 59/59 test superati.
- Corretta la portabilita' del test dei percorsi su macOS.
- Preprocessing verificato con manifest immutabile.
- Pipeline reale CNN-GRU-D e TFT su MPS:
  128 finestre di fit, 32 per ciascuna selection, 1 epoca.
- Otto report comparativi verificati.
- Baseline identiche tra i due training.
- Quantile crossing nullo.
- Reload dei due modelli con predizioni identiche.
- Nessun utilizzo della calibration o degli split ufficiali.

Smoke test tecnici, non risultati scientifici definitivi.

## Verifica pre-merge - 1 dicembre 2026

- Installazione da copia pulita del repository.
- Python 3.13.7 ARM64, PyTorch 2.15.0.
- 121 dipendenze installate e compatibili.
- Suite automatica: 59/59 test superati.
- Preprocessing e manifest verificati.
- Nessuna modifica alle versioni delle dipendenze.
- Su Apple Silicon utilizzare Python ARM64 nativo,
  evitando interpreti Anaconda x86_64.
- Nessuna valutazione ufficiale effettuata.

## Validazione P.5.3 - 1 dicembre 2026

- Suite automatica: 68/68 test superati.
- Ridge History point, Ridge History OOF e Ridge Weather Future verificate.
- Smoke test: 128 finestre fit, 32 per ciascuna selection.
- Tre fold spaziali OOF disgiunti.
- Sei report interni verificati.
- Reload esatto di quantili e report.
- ID, target e maschere identici alla sessione neurale P.5.2.
- Nessun fit o valutazione sulla calibration o sugli split ufficiali.

Risultati diagnostici, non conclusioni scientifiche definitive.

## Validazione P.5.4 - 1 dicembre 2026

- Suite automatica: 82/82 test superati.
- 14 report interni appaiati verificati.
- Metriche per area, clima, indice, step e lead effettivo.
- Aggregazioni pooled, macro-index e macro-area.
- 22 confronti bootstrap appaiati.
- Tabelle identiche byte per byte nella ripetizione.
- Nessun nuovo training o accesso agli split ufficiali.

## Validazione P.5.5 - 1 dicembre 2026

- Suite automatica: 94/94 test superati.
- Tre architetture e quattro ablation verificate su MPS.
- Sette training diagnostici appaiati.
- 128 finestre fit, 32 per ciascuna selection.
- 16 optimizer step per ricetta, learning rate costante.
- Reload esatto di tutti i checkpoint.
- Conteggi dei parametri confermati.
- Nessun ranking scientifico o evaluation ufficiale.

## Validazione P.5.6 - 1 dicembre 2026

- Suite automatica: 109/109 test superati.
- Checkpoint diagnostico reale rifiutato dal freeze scientifico.
- Calibration ed evaluation ufficiale legacy bloccate.
- Doppio freeze verificato mediante test sintetici.
- Nessun accesso reale a calibration o test ufficiali.

## Validazione P.5.7 - 1 dicembre 2026

- Suite automatica: 123/123 test superati.
- Piano sperimentale verificato tramite SHA256.
- Smoke M0 su MPS: tre architetture neurali e Ridge.
- Fit e selection appaiati, budget e artefatti verificati.
- Runner e registri della campagna funzionanti.
- Freeze correttamente non autorizzato per sessioni debug.
- Consolidamento delle 44 evidenze EDA in docs/eda.md.
- Nessun training scientifico completo, calibration definitiva
  o evaluation ufficiale effettuata.

## Verifica conclusiva di rilascio - 1 dicembre 2026

- Commit verificato: bbf8d3d.
- Installazione da copia pulita del repository.
- Python 3.13.7 e PyTorch 2.15.0.
- 121 dipendenze installate e compatibili.
- Suite cumulativa: 123/123 test superati.
- Piano sperimentale e manifest verificati.
- Preprocessing reale verificato con scaler fit-only esterno.
- Nessuna evaluation ufficiale effettuata.

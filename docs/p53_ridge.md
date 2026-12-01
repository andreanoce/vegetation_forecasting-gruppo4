# P.5.3 - Baseline Ridge residuale

**Stato:** validata mediante smoke test sul Mac. Data: 1 dicembre 2026.

## Metodo

B2: Ridge history point, 12 feature raw (9 VI, due gap storici, lead fisico). B3: stesso modello con banca dei quantili dei residui out-of-fold (OOF). B4: Ridge weather future point, 60 feature (H + 32 quote di missingness dei quattro segmenti + 16 medie meteo future). B0/B1 restano quelle implementate in `src/Eval/baselines.py`. B4 e' un confronto diagnostico, non un modello probabilistico candidato: non aggiungiamo una banca B4 non prevista dal piano. L'output point-only ripete il punto nei tre slot per compatibilita'; PICP, MPIW e WIS di questi output degeneri non descrivono una distribuzione utile.

- Usa `RawWindow` della Foundation (accesso interno read-only a `_windows`), non apre autonomamente i file NPZ. Le timeline gia' validate consentono di ricavare i lead da `positions+1` e i gap dalla distanza fra acquisizioni. Feature raw, senza calendar, climate, coordinate, nubi o future VI. Segmenti meteo: history precedente agli ultimi 5 giorni, ultimi 5 giorni, future fino al target incluso, ultimi 5 giorni di tale prefisso. Medie dei soli osservati, missingness distinta. Feature nell'identico ordine HM+W_F di A.5.2.3/6.
- Target residuale `y-last` in scala originale, regressione distinta per step e indice; standardizzazione delle feature nel solo training, imputazione media (zero dopo centering), intercept non penalizzato, alpha `0.001*N_valid` per step/indice. Nello snapshot con maschere complete coincide con `0.001*N_fit` del protocollo. Nessun tuning. In assenza totale di osservazioni storiche di un indice, fallback puntuale esatto alla sua media dei target validi del fit; nessuna distribuzione artificiale. Il percorso custom/hidden non e' ancora autorizzato nel runner.
- Banca B3: tre fold spaziali bilanciati greedy per numerosita' di area, spareggio lessicografico (A.5.2.3). Ogni residuo del fit e' prodotto dal modello addestrato sulle altre aree. Quantili empirici .1,.5,.9 per step/indice, aggiunti al point finale addestrato su tutto fit. La mediana puo' spostarsi. Banca OOF non equivale alla calibrazione riservata; la dimensione del training nei fold e' inferiore a quella del fit finale. Nessuna garanzia di coverage.
- `run_ridge.py`: usa manifest P.5.1, scaler verificato, stesso subset P.5.2, metriche ed exporter di Andrea consolidati. La selection e' valutata, non entra nel fit. Nessun forward/fit su calibration, nessun accesso a split ufficiali. Come P.5.2, il Dataset comune puo' caricare gli array delle validation complete in RAM prima del subset. La scala di Ridge e' raw, non applicare una seconda inversa. Macro per indice, non per area.

## Artefatti e verifiche

`ridge.json` contiene feature names, coefficienti, statistiche, fallback, conteggi, banca OOF, aree/hash dei fold, provenienza e ricetta; `session.json` registra hash di codice e runner, stato e tempo. Si salvano sei report JSON/CSV/NPZ in due selection, confronto pooled e macro. Reload senza ristima di coefficienti/banca; verifica codice, scaler, manifest, popolazione fit e hash della sessione parent. Nessun overwrite di run esistenti. `verify_ridge.py` verifica reload e appaiamento con un precedente smoke test P.5.2; non usa i suoi score per scegliere modelli. Un hash non dimostra l'integrita' dei valori numerici dello snapshot NPZ.

## Accettazione

Suite sintetica + nove nuove regressioni; smoke `--limit 128` e reload con la stessa ricetta. `--limit 0` e' consentito esplicitamente ma riservato alla campagna approvata. Il fit completo deve ricostruire 81.476 finestre, fold con 27.160/27.157/27.159 test windows e 3.361/9.551 finestre per le due selection. Nessuna calibrazione definitiva o ID/OOD prima del freeze. P.5.4 estendera' area, lead, code e bootstrap; P.5.6 integrera' la banca calibration, non ancora implementata. I risultati EDA non sono benchmark definitivi.

# P.5.6 - Freeze e protezione degli split ufficiali

Data: 1 dicembre 2026. **Candidato da verificare sul Mac; il freeze scientifico effettivo non e' ancora avvenuto.** Prosegue il [protocollo sperimentale](experimental_protocol.md) sul solo branch `gianluca`. La PR #1 non viene aggiornata automaticamente dall'applicatore. La fase M precede necessariamente il freeze.

## Due congelamenti, tre operazioni distinte

1. **Freeze della selezione:** dopo M0-M4, verifica campagna completa, tutte le repliche 42/43/44, fit e selection canonici, code/plan hash, checkpoint del best epoch e budget, Ridge OOF, persistenza probabilistica. L'approvazione nominale del gruppo fissa l'endpoint di consegna e le convenzioni. Copia i due checkpoint neurali seed42, Ridge, persistenza, scaler e configurazioni in una directory nuova. Conserva gli SHA256 delle evidenze sorgente e della copia. Nessun dato di calibration usato per il ranking.
2. **Calibrazione:** richiede `selection.json` e il relativo SHA256 esplicito, verifica gli artefatti e la snapshot interna. Ricalcola i fattori empirici per indice dai soli calibration_s/t (848 + 2953 finestre), con ordine ceil(0.8*n) e mediana neurale raw identica. Preserva pesi e ricette dei parent; crea checkpoint derivati. Stima una nuova banca Ridge per step/indice dai residui del modello puntuale sulle reservation; non refitta coefficienti, non usa la selection per la banca. La mediana Ridge puo' cambiare. Conserva la banca OOF. Esporta predizioni e diagnostiche su calibration e selection, marcate come descrittive. Registra un unico tentativo di calibration per selection e non sovrascrive i risultati. Un fallimento richiede revisione tecnica documentata, non cancellazione automatica della reservation/registro.
3. **Freeze finale e fase V:** `final.json` e SHA256 fissano tutti gli endpoint, lo schema, i parent, i fattori, le due banche e le predizioni di calibration. Il gate ricalcola fattori e banca dai residui esportati, verifica pesi e mediana neurale, code/plan hash e stato completato. Solo `evaluate --execute-official` con questo manifest valido puo' istanziare i Dataset ufficiali nel nuovo workflow. La vecchia CLI `Modelli.main` e `Modelli.calibration` restano bloccate per evaluation ufficiale e calibration fixed-manifest; nessuna scappatoia con `--official-final`.

La firma qui e' un'approvazione **nominale registrata**, non crittografica. Il digest da conservare esternamente rileva modifiche accidentali, non protegge da una persona che riscrive deliberatamente tutti i file e i digest. Il gate e' di processo, non una sandbox: import Python arbitrari, accessi diretti ai NPZ, copie esterne e modifica del codice possono aggirarlo. Le reservation sono logicamente separate; il Dataset puo' caricare gli array completi di un file di area in RAM. Nessun nuovo accesso agli split ufficiali e' necessario per validare P.5.6.

## Endpoint fissati prima della calibration

| Endpoint | Tipo |
|---|---|
| `persistence` | Puntuale |
| `persistence_prob` | Probabilistico fit-only |
| `ridge_history_point` | Puntuale |
| `ridge_history_oof` | Probabilistico OOF interno al fit |
| `ridge_weather_future_point` | Puntuale diagnostico |
| `ridge_history_calibrated` | Banca residui reservation |
| Due finaliste neurali (seed42) | Raw, non calibrate |
| Le stesse due finaliste | Calibrate |

Dieci endpoint, tre split ufficiali (`val_id`, `ood_s`, `ood_t`), 30 combinazioni. M5 opzionale resta analisi interna; nessun routing climatico automatico. B1 non riceve una nuova calibrazione nel protocollo base. Gli endpoint puntuali non sono distribuzioni: WIS/PICP/MPIW ecc. N/A nelle tabelle avanzate. L'evaluation usa le metriche canoniche P.5.4 per indice, step, lead, area e clima, macro-index/macro-area, e bootstrap appaiato. Report, predizioni e popolazioni sono conservati con hash. Un retry tecnico richiede motivazione e stesso freeze, solo dopo un tentativo fallito; nessun retry dopo una campagna completata. Un crash con stato running richiede revisione manuale. Nessuna nuova selezione dai test.

La consegna hidden usa esclusivamente l'endpoint predesignato, senza metriche, su custom esterno. Esporta NPZ `sample_ids`, `y_pred` (B,3,3,3) raw; e' un formato interno, non ancora il formato di consegna verificato coi docenti. Il conteggio atteso dello snapshot ufficiale e' 3336/25576/6511; eventuale differenza blocca V. MASE = RelMAE vs persistence e CRPS~ = WIS a tre quantili: convenzioni correnti, non definizioni classiche. Occorre la conferma delle convenzioni e dello snapshot prima di freeze; se i docenti richiedono modifiche, versionare un amendment prima di M/V, non modificare retroattivamente gli score. La calibrazione empirica non offre garanzia conformale sulle aree nuove. Il bootstrap e' descrittivo, condizionato ai checkpoint.

## CLI e prerequisito P.5.7

Non eseguire i comandi operativi ora: M1-M4 non sono stati eseguiti. P.5.7 deve implementare `scripts.run_campaign.verify_completed_campaign(summary_path)` che restituisce il summary esatto solo se ha verificato l'intera campagna, le ricette e le evidenze; il freeze fallisce esplicitamente se manca. Interfaccia del summary:

```json
{
  "schema": "greenearthnet.campaign_summary.v1",
  "status": "completed_internal",
  "scope": "internal_only",
  "debug": false,
  "identity": {"code_sha256": "...", "protocol_sha256": "...", "plan_sha256": "...", "commit": "..."},
  "manifest_sha256": "...",
  "completed_stages": ["M0", "M1", "M2", "M3", "M4"],
  "scientific_runs": 17,
  "scientific_epochs": 256,
  "scientific_steps": 81664,
  "device": "mps", "batch": 256, "val_batch": 128,
  "scaler_path": "/absolute/path/scaler.json",
  "ridge_run": "/absolute/path/ridge",
  "finalists": {"cnn_grud": {"42": "/...", "43": "/...", "44": "/..."},
                "gru_compact": {"42": "/...", "43": "/...", "44": "/..."}},
  "inputs": {"/absolute/path/artifact": "sha256"}
}
```

I valori sono esempi di struttura, **non risultati o finaliste scelte**. `scientific_epochs/steps` devono essere misurati (i numeri sopra sono cap), seed42 di ciascuna finalista e' M3, gli altri M4. P.5.7 deve esportare `persistence_prob.json` nel run seed42 di ciascuna finalista (o in ogni M3), con lo stesso fit. `inputs` deve includere ledger, history, ricette, report e predizioni verificati di M0-M4 e Ridge. Il verificatore deve riprodurre le scelte dal protocollo, senza usare i dati di calibration/test. `protocol_identity` include tutti gli script Python diretti in scripts/, configs/*.json, requirements.txt oltre al code hash del trainer. Il lavoro scientifico richiede codice committato, worktree pulito, stesso stack e backend. Conservare tutti i file sorgente (path assoluti verificati) fino alla conclusione di V; la migrazione della campagna fra macchine non e' implementata.

L'approvazione `selection_approval.json` contiene `schema=greenearthnet.selection_approval.v1`, `decision=approve_selection_freeze`, `approved_by` (tre nomi distinti, da registrare solo con accordo reale), `approved_on`, `selection_reason`, `campaign_summary` (path assoluto), `campaign_summary_sha256`, `designated_endpoint` (una delle due finaliste calibrate o Ridge calibrata), `conventions_confirmed=true`, `conventions` uguale a `Modelli.final_protocol.CONVENTIONS`. P.5.7 fornira' un template; non fabbricare approvazioni.

```bash
# Solo DOPO M0-M4, approvazione e verifiche del gruppo:
python -m scripts.final_protocol freeze --approval runs/campaign/selection_approval.json --run-dir runs/selection_freeze
python -m scripts.final_protocol check-selection --manifest runs/selection_freeze/selection.json --sha256 <DIGEST_SELECTION>
python -m scripts.final_protocol calibrate --manifest runs/selection_freeze/selection.json --sha256 <DIGEST_SELECTION> --run-dir runs/final_freeze
python -m scripts.final_protocol check-final --manifest runs/final_freeze/final.json --sha256 <DIGEST_FINAL>
# Solo dopo l'accordo per aprire il test:
python -m scripts.final_protocol evaluate --manifest runs/final_freeze/final.json --sha256 <DIGEST_FINAL> --execute-official
```

## Validazione P.5.6

15 nuovi test in `tests/test_final_protocol_p56.py`: approvazione e scope, rifiuto debug/seed/ricette/popolazioni errate, history/budget, hash alterati, mediana e immutabilita' parent, banca Ridge con maschere, ricostruzione dei fattori, rifiuto sessioni incomplete/endpoint alterati, gate prima del caricamento, retry e report da tre popolazioni *sintetiche* con 10 endpoint. I test nel banco di prova Linux usano moduli reali di metriche/calibrazione e sorgenti P.5.5 ricostruite, fixture per dataset/inferenza; non simulano performance ufficiali e non sono una prova del trainer o della calibration full-scale.

Sul Mac, dopo P.5.5 committata, attesi 109 test cumulativi. `python -m scripts.final_protocol check-debug --ckpt <run P55>/C/best.pt` verifica i gate su un checkpoint reale gia' esistente; nessun forward, target di calibration o test. Non richiede riaddestramento dei vecchi checkpoint. P.5.7 completera' il runner e la verifica integrata, la documentazione EDA e la review del gruppo. Nessuna evaluation ufficiale, calibrazione reale fixed-manifest, freeze scientifico o hidden reale e' stata eseguita.

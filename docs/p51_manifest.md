# P.5.1 - Manifest sperimentale e seed

**Stato:** candidato, validazione Mac richiesta. Il protocollo A.5.2.8 e' stato riprodotto sul Mac; P.5.1 integra la specifica nel codice, non seleziona modelli.

## Identita' e perimetro

`configs/split_manifest.json` e `configs/experiment_plan.json` sono le copie byte per byte della specifica A.5.2.8. Il manifest e' verificato con SHA256 fissato nel codice. Ogni training fixed-manifest replica il builder sui soli metadati JSON del train ufficiale. Controlla successivamente il Dataset effettivo: policy Foundation, ID ordinati, conteggi, aree, distribuzioni climatiche, gruppi area/CSV e provenienza dello scaler fit-only. Il fit originale resta 81476; nessun nuovo fit dello scaler richiesto se si riusa il file validato. Gli ID e i metadati non costituiscono un hash numerico dei tensori; valgono anche i controlli di Foundation P.4. Le finestre sono dipendenti; le aree temporalmente riservate possono apparire nel fit storico. La calibration spaziale comprende Cfa/Csb soltanto.

## Uso

- `--fixed-manifest` solo in modalita' train, incompatibile con `--calibration-fraction` e `--val-reduction pooled`. Il default di `--val-reduction` diventa `equal`. Training senza limite richiede il manifest.
- Il subset pilot e' sempre determinato da seed 2026, dopo la separazione delle aree; `--limit N` seleziona al massimo N finestre di fit e `max(1,N//4)` per ciascuna selection e calibration. Nessuna etichetta calibration entra nei forward o nelle loss di selection. Il Dataset puo' caricare gli array completi in RAM come gia' avviene nella Foundation; non e' un isolamento fisico dei file.
- `--seed` determina inizializzazione, RNG e ordine dei batch di training. I run directory contengono `split_manifest.json`, `calibration_reserved.json`, `best.pt`, history e report. Il checkpoint contiene `args.fixed_manifest`, `manifest_sha256`, `subset_seed`, e `provenance.experiment_manifest` oltre alle provenienze effettive. Il codice fingerprint ora include manifest e builder.
- `eval`/`predict` interno di un checkpoint fixed-manifest ricostruisce le selection esatte, rifiuta codice cambiato e un ulteriore `--limit`. Vietata la combined validation, come in A.5.1b. FT eredita la ricetta e la provenienza del parent; nessun nuovo routing specialistico.
- Fino a P.5.6: blocco degli split ufficiali prima del caricamento, della calibrazione fixed-manifest o non-debug, della modalita' eval custom e del predict custom non-debug. Il predict custom di debug e' permesso fuori da DATA configurata, per test sintetico. Gate CLI temporanei, non sandbox di sicurezza: non impediscono a codice arbitrario di leggere file o copie esterne. Non eseguire accessi ufficiali manuali.
- Vecchia reservation frazionaria e vecchi checkpoint debug restano per compatibilita'; non usarli per la campagna M. Il codice P.5.1 e' cambiato: non usare vecchi checkpoint per calibration/fine-tuning che richiedono code hash identico.

## Verifiche

1. `python -m unittest discover -s tests -v`: suite esistente + 6 regressioni manifest; le nuove verifiche metadata-only non dipendono da MPS.
2. `python -m scripts.verify_experiment_manifest --scaler-path runs/a51_scaler/scaler.json --pilot-limit 128`: cinque ruoli completi e subset pilot. Non fa forward o training. Gli hash completi devono coincidere col manifest; quelli pilot devono coincidere fra run sullo stesso stack NumPy.
3. Due smoke train fixed-manifest con stesso device/modello e seed 42 e 43; verificatore del pacchetto controlla provenienza, predizioni, ID e loss equal. Ripetere su CPU/MPS. Eval interno e FT di debug verificano ricostruzione e derivazione del checkpoint. Non calibrare il fixed-manifest in questa fase. Nessuna scelta di modello dagli smoke test.

## Limiti

P.5.1 non e' l'orchestrator definitivo: non impone ancora i cap M0--M5, non implementa Ridge, GRU Compact, ablation, nuovo evaluation o freeze P.5.6. La specifica machine-readable non e' ancora consumata da un runner. Le nuove soglie e il manifest restano soggetti alla revisione del gruppo; un amendment deve essere versionato e verificato, mai scelto sulle performance calibration/test.

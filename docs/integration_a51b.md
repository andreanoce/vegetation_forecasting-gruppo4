# A.5.1b - Estensioni validate

## Provenienza e limiti

Base: A.5.1a validata sul Mac, Foundation `a6bb67b8`, modeling `dbc403f6`, evaluation `d57f7f9a`. Il fine-tuning riprende le quattro varianti dell'originale `Modelli/finetune.py`; non sostituisce le architetture. Il modulo `Modelli/evaluation.py` originale non e' disponibile: il calibratore implementa un riferimento indipendente, non una ricostruzione verificata di quello di Gabriele. Nessun merge, nessuna scelta architetturale, nessuna valutazione ufficiale.

## Protocollo

- Training comune invariato salvo `--calibration-fraction` (default 0, disattivata). Per un valore in (0,0.5], si estrae deterministicamente `ceil(fraction * n_areas)` aree da ciascuna validation interna, lasciandone almeno una per selection. Il limite di debug si applica dopo la divisione a ciascun subset. La frazione riguarda le aree, non la percentuale esatta di finestre. La selection resta l'unico input per early stopping. Fit e scaler invariati.
- Calibration: pooling dei subset riservati alla **calibration** spaziale e temporale, per indice e su tutti e tre gli orizzonti. Per ogni target valido, score = max(0,(median-y)/(median-low),(y-median)/(high-median)). Ordine statistico ceil(0.8*n) per indice. Richiede semilarghezze strettamente positive e almeno un target valido per indice; nessun fallback. Scala raw; mediana immutata. Copertura empirica nominale, non garanzia fuori campione. Ties e arrotondamenti possono incidere sul valore effettivo.
- La calibration viene stimata e salvata in un nuovo checkpoint: non riscrive il genitore. Si ricostruiscono selection e reservation con hash e aree, si rifiutano checkpoint senza reservation e codice differente. Report prima/dopo su calibration_fit e selection_diagnostic, che non sono stime indipendenti di generalizzazione. `Modelli.main --mode eval/predict` riconosce automaticamente il wrapper e usa la selection salvata per gli split interni espliciti. Niente calibration di una variante fine-tuned: necessita' di protocollo dedicato da discutere in EDA.
- Fine-tuning: solo CNN-GRU-D come originale. Ricostruzione del fit effettivo del genitore (non ampliarlo), selection originale e reservation; esclude i gruppi riservati. Confronto fra general, fine_tuned, general_matched e from_scratch; tre varianti addestrate a pari numero di finestre, batch, epoche e aggiornamenti, LR/WD uguali, nessun scheduler o early stopping. Il controllo generale include eventualmente anche la classe target secondo la distribuzione del fit. Freeze opzionale solo dei pesi di CNN/encoder nelle varianti preaddestrate, dropout ancora attivo; scratch non congelato. Con freeze, confronto scratch vs specializzato non isola unicamente il pretraining. I gruppi classe/complemento vuoti sono riportati come tali. `--climate auto` e' ammesso soltanto per debug e sceglie in base ai conteggi, non a metriche.
- Provenienza: checkpoint con hash degli ID, codice, scaler, policy, budget e genitore. Nessuna promessa di hash completo dei file dati o di resume optimizer. `debug` propagato. Nessun uso degli split ID/OOD.

## Verifiche sul Mac

Usare il worktree personale `gianluca/integration` e lo stesso ambiente/dataset della Foundation. I comandi vanno eseguiti dalla root. Applicare soltanto su A.5.1a committata e worktree pulito. Nessun commit automatico.

```bash
python -m unittest discover -s tests -v
PYTORCH_ENABLE_MPS_FALLBACK=0 A51_TEST_DEVICE=mps python -m unittest discover -s tests -p test_integration_a51b.py -v
```

Smoke test: nuovo checkpoint generale di debug (necessaria reservation), 128 finestre di fit, massimo 32 per ciascuna selection e calibration. Le dimensioni effettive possono essere minori se una partizione e' piccola.

```bash
SCALER=runs/a51_scaler/scaler.json
BASE="runs/a51b_base_$(date +%Y%m%d_%H%M%S)"
python -m Modelli.main --mode train --model cnn_grud --epochs 1 --limit 128 --batch 8 --val-batch 8 --device cpu --scaler-path "$SCALER" --calibration-fraction .25 --run-dir "$BASE"
CAL="runs/a51b_cal_cpu_$(date +%Y%m%d_%H%M%S)"
python -m Modelli.calibration --base-ckpt "$BASE/best.pt" --device cpu --batch 8 --run-dir "$CAL"
FT="runs/a51b_ft_cpu_$(date +%Y%m%d_%H%M%S)"
python -m Modelli.finetune --base-ckpt "$BASE/best.pt" --climate auto --epochs 1 --limit 16 --batch 8 --val-batch 8 --device cpu --run-dir "$FT"
```

Ripetere calibration e fine-tuning su MPS con directory nuove e `PYTORCH_ENABLE_MPS_FALLBACK=0`; il genitore CPU resta lo stesso. Se nessuna classe ha finestre nelle tre partizioni, aumentare il subset di debug del genitore senza usare risultati ufficiali. Ricaricamento checkpoint calibrato: `python -m Modelli.main --mode eval --split train_val_s --ckpt "$CAL/calibrated.pt" --device cpu --val-batch 8 --run-dir "runs/a51b_reload_$(date +%Y%m%d_%H%M%S)"`. Per confrontare con report selection_diagnostic, verificare gli stessi ID, mediana, quantili e metriche. Le directory non possono esistere prima del comando.

## Criteri di accettazione

Regressioni A.5.1a; separazione delle aree, hash e rifiuto provenance incompatibile; identita' k=1, mediana invariata, fattori finiti e quantili ordinati; reload del checkpoint calibrato, anche predict senza target; quattro varianti di fine-tuning, budget uguale, freeze testato, debug propagato; output e metadata coerenti. I numeri degli smoke test non sono confronti scientifici. Dopo i controlli aggiornare docs/validation.md e Decision Log, poi commit locale esplicito. Confronto con algoritmo originale e revisione del gruppo ancora aperti.

# P.5.4 - Evaluation avanzata

**Stato:** candidata da validare sul Mac. Data: 1 dicembre 2026.

## Perimetro

Postprocessing delle sessioni P.5.2 (CNN-GRU-D, TFT, B0/B1) e P.5.3 (B2/B3/B4) completate. Non si carica un modello per eseguire un forward, non si ristimano scaler, coefficienti, quantili o pesi. Si leggono i checkpoint storici soltanto per ricetta/provenienza e hash. I due code hash storici possono essere diversi tra loro e dal codice corrente, come nel caso delle sessioni di smoke gia' validate. Non si disattiva il controllo del code hash per il reload di un modello. Non si riutilizzano checkpoint precedenti per nuovi training/eval.

Il runner accetta soltanto le due sessioni interne previste, con stesso manifest, scaler, fit e ricetta di subset. Verifica gli artefatti Ridge con il verificatore P.5.3; controlla i checkpoint neurali contro i record di sessione, la provenienza delle baseline e le reservation. Ricostruisce le due selection canoniche tramite la Foundation e il seed subset 2026. Controlla in ordine ID, target raw, maschere, ultimo indice osservato, classe climatica e, quando gia' esportati, area/lead. I lead sono giorni da `history_dates[-1]` a `target_dates` e coincidono con `positions+1` per il formato giornaliero validato. Deduplica B0/B1 soltanto se le predizioni dei due run neurali coincidono esattamente. Le metriche pooled storiche di MAE/RMSE/WIS/PICP/MPIW sono controllate da `check_prediction`. Gli hash registrati non costituiscono una firma o una prova che i file numerici del dataset non siano mai stati modificati; l'appaiamento dei target effettivi e' controllato.

Nessun accesso a ID/OOD/hidden e nessun fit o calcolo metrico sulla calibration. Il Dataset comune puo' caricare i dati della validation intera prima del subset (non isolamento fisico); solo le selection sono elaborate. Non e' un runner M0-M5 e non consuma ancora sessioni ablation/GRU Compact; il modulo numerico e' indipendente dai modelli e riutilizzabile. Gli adattatori della campagna e il gate ufficiale saranno completati nelle fasi successive. La PR #1 non viene aggiornata automaticamente; sviluppo sul solo branch `gianluca`.

## Metriche e popolazioni

- Tutti gli score in scala originale, sui target validi. `n_valid` conta elementi (finestra, step, indice); `n_windows` conta le finestre con almeno un elemento valido nella slice. Le classi/aree assenti dal subset non sono inventate; le sette fasce lead e i tre indici sono esportati anche quando privi di supporto, con N/A.
- `compute_metrics_slice` resta l'implementazione comune di MAE, RMSE, WMAPE, RelMAE, pinball, CRPS approx., PICP, MPIW, crossing. Il denominatore RelMAE usa gli stessi elementi con anchor finito, non MASE classico. `wis` = `crps_quantile_approx` = 2*media pinball (.1,.5,.9), WIS con unico intervallo centrale 80%; non CRPS integrale. Convenzioni docente ancora da confermare.
- Bias = media(y - q50), positivo quando il modello sottostima. Code: P(y < q10) e P(y > q90), estremi inclusi in PICP. La somma delle tre frequenze vale 1. Empirical quantile coverage usa y <= q. Gli intervalli non sono garanzie di coverage. Per B0/B2/B4 point-only gli slot quantili sono ripetuti: MAE/RMSE ecc. definite, diagnostiche probabilistiche e WIS riportate N/A (vuoto nel CSV), non zero. Il WIS matematico di un forecast degenere coincide con MAE, ma non lo usiamo per classificare distribuzioni.
- Aggregazioni pooled entro split; macro-index = media aritmetica sui tre indici con metriche definite; macro-area = media equa delle metriche definite delle singole aree. RMSE macro = media delle RMSE di gruppo, non radice di MSE media. Il numero di gruppi definiti e' esportato per ogni metrica macro; il conteggio globale e' mantenuto. `by_step`, `by_step_and_target`, `by_lead`, `by_lead_and_target`, `by_climate`, `by_area`. Lead bin inclusivi: 1-5, 6-10, 11-15, 16-20, 21-25, 26-30, 31+ giorni.
- Score tra modelli: media aritmetica dei due pooled di selection_s e selection_t, MAE e WIS (solo probabilistici). Non pooling tra split di dimensioni diverse. Niente selezione automatica dai risultati debug.

## Bootstrap appaiato

Per ogni split si aggregano per area i conteggi validi e le somme di errori assoluti e WIS per elemento. Confronti predefiniti: MAE di ciascun modello contro persistence, WIS dei probabilistici contro persistence_prob, WIS delle due reti contro Ridge OOF (22 coppie complessive). 2.000 repliche di campionamento con rimpiazzo delle aree osservate con almeno un target valido, seed 2026. Stessa estrazione per i modelli appaiati. Ogni replica ricalcola il pooled con il numero di target validi delle aree campionate. Improvement assoluto = score_ref - score_model; relativo = 100*(score_ref - score_model)/score_ref. Percentili 2,5 e 97,5, non un test di significativita'. Denominatore di riferimento <=1e-12: relativo N/A; se anche una replica ha denominatore nullo, CI relativo N/A con conteggio repliche definite. Con una sola area nessun intervallo; con meno di dieci aree il flag `fragile_few_areas` segnala fragilita' descrittiva (soglia di reporting, non criterio di selezione). Selection_s completa: solo sei aree; nei pilot il supporto puo' essere ancora minore. L'incertezza e' condizionata alle predizioni e alla popolazione osservata; non misura variabilita' di training, seed, dipendenza tra aree o generalizzazione causale.

## Artefatti

| File | Contenuto |
|---|---|
| `metrics.csv` | Formato lungo, colonne split/model/kind/debug/level/group/sub_group e metriche, incluse due macro. |
| `area_stats.csv` | Statistiche sufficienti per ricostruire MAE e WIS pooled e bootstrap. |
| `paired_area_bootstrap.csv` | 22 confronti appaiati, aree migliorate, stime e intervalli. |
| `comparison_equal_split.csv` | Sette forecast, MAE/WIS per split e media equa. |
| `population.csv` | ID, area, clima, tre lead, numero di target validi. |
| `session.json` | Stato, hash degli input e delle tabelle, ricetta, codice, scope, fit, selection, seed, tempo. |

Le tabelle sono nuove e non sovrascrivono gli artefatti precedenti. Il verificatore controlla hash, supporti, identita' pooled, macro, code, score e confronto ripetuto byte per byte. Hash e percorsi locali restano nelle directory `runs/` ignorate da Git. Nessun grafico necessario per la validazione; le figure finali saranno ricavate da tabelle della campagna scientifica. La suite contiene regressioni sintetiche e un test di integrazione del formato delle due sessioni con checkpoint fixture reali; la lettura delle finestre reali e la suite completa sono da verificare sul Mac.

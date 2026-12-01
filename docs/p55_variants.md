# P.5.5 - GRU Compact e ablation

Data: 1 dicembre 2026. **Candidata: validazione reale Mac richiesta.** Continuita' con P.5.1-P.5.4 e [protocollo sperimentale](experimental_protocol.md). Il riferimento sorgente per la patch e' `67d7d4039fad79dc81dd6f7ea0e284eefdd0228d`, pubblicato nella PR #1; le estensioni P.5.3/4 sono additive. Lavoro sul solo branch `gianluca`.

## Modello compatto G

`hist_clear_steps` (B,3,30) e `future_step_features` (B,3,35), gia' costruiti dalla Foundation. Encoder GRU unidirezionale input 30, decoder GRU unidirezionale input 35, hidden 64; inizializzazione del decoder con lo stato dell'encoder. Tre teste lineari distinte per acquisizione, ciascuna da hidden+3 a 9. Il riferimento residuale e' `last_clear_target_norm` (ultimo osservato per indice, zero normalizzato se mai osservato). Mediana = riferimento + delta; q10/q90 da semilarghezze softplus non negative. Output (B,3,3,3) normalizzato, stessa pinball ed evaluator comune. I tre step non sono giorni equidistanti: il preprocessing conserva i gap e aggrega il meteo soltanto fino al target corrente. G usa 3 step, non legge history/future daily; le viste compact non contengono le singole maschere VI esplicite e usano imputazione Foundation. Nel fit storico le acquisizioni VI sono sincrone; non generalizzare questa proprieta' a ogni dato custom.

| Modello | Parametri di riferimento (verificati su CPU) |
|---|---:|
| CNN-GRU-D C | 182898 |
| TFT T | 366996 |
| GRU Compact G | 39660 |

Il confronto tra G/C/T coinvolge rappresentazioni, capacita' e architetture diverse: non isola causalmente il vantaggio di una sola componente.

## Quattro ablation

Una sola scelta `--ablation` per run; ricetta registrata nel checkpoint e ricostruita al reload. `none` preserva il comportamento originario di C e T. A1/A2 sono ammesse solo nelle rispettive famiglie. A3/A4 sono ammesse in tutte e tre, ma la scelta del parent scientifico e' il migliore riferimento M1, non il migliore smoke.

| ID | Flag | Intervento |
|---|---|---|
| A1 | `no_decay` | gamma_x=gamma_h=1; invariati cella GRU-D, x_last, mask, log1p(delta), CNN e teste. Parametri gamma conservati ma congelati, conteggio attivo distinto. |
| A2 | `no_attention` | Rimozione del blocco attention e gate relativo; input della GRN successiva = query LSTM. VSN, LSTM, feed-forward e teste invariati. Inizializzazione delle parti comuni identica a seed uguale. Nessuna mappa di attention fittizia. |
| A3 | `no_calendar` | Sette colonne (day_of_year + sei Fourier) costanti zero in history/future daily e compact, observed mask relative costanti false. |
| A4 | `no_future_weather` | Otto valori meteo futuri, relative maschere daily e 16 colonne di medie/missingness compact costanti zero; storia invariata. |

A3 mantiene i lead, le posizioni e le altre covariate: non elimina ogni possibile indizio stagionale. A4 mantiene nubi, calendario, gap/lead e posizioni; non elimina ogni covariata futura. Nessun input futuro VI, target o informazione di supervisione entra nel forward. Il masking avviene dopo il preprocessing, con copie dei tensori interessati: gli altri run e le cache non sono contaminati. Non interpreta i pesi di attenzione come causalita'.

## Budget

`Modelli.main` riconosce le tre famiglie; `--fixed-budget` disabilita scheduler ed early stopping, conserva il best epoch usando la loss interna. Per M1/M2 saranno otto epoche fisse. M3/M4 senza flag manterranno scheduler ed early stopping comuni. History aggiunge LR usato, LR successivo, tempi wall per train/validation, optimizer steps realmente eseguiti e parametri totali/addestrabili. Con manifest fisso e' obbligatorio eseguire un optimizer step per batch fit e nessuno in validation. I tempi dipendono da backend e stack; nessuna stima di durata full-scale da questo smoke.

L'orchestrator accetta `--model gru_compact` come modello singolo. `--model all` conserva deliberatamente il significato storico P.5.2 (CNN-GRU-D e TFT) per non rompere i report e verificatori P.5.4. La campagna scientifica config-driven usera' il registro completo, senza cambiare retroattivamente il formato storico. L'entry point `Modelli.main` supporta tutte le ablation; eval/predict caricano la ricetta, non accettano una nuova ablation. Gli smoke precedenti rimangono evidence storica; non usare i loro checkpoint per nuovi forward a code hash diverso. P.5.4 puo' ancora postprocessare i report storici.

## Verifica

`python -m unittest discover -s tests -v`: attesi 94 test (82 precedenti + 12 nuovi). Le nuove regressioni controllano conteggi parametri, forward/backward, prefisso causale compact, masking di tutte le viste, invarianti delle feature rimosse su tre modelli, congelamento del decay, rimozione dell'attention, reload state_dict, CLI e budget fisso su tre epoche di loss peggiorativa. Le prove CPU del candidato utilizzano le cinque sorgenti di riferimento ricostruite e verificate tramite Git blob SHA, il contratto reale e fixture di scaler/preprocessing/loss/dati. Non costituiscono un clone integrale o un test su dati reali.

`python -m scripts.run_p55_smoke --scaler-path runs/a51_scaler/scaler.json --run-dir runs/p55_debug --device mps --limit 128 --batch 8 --val-batch 8`: sette training debug, seed 42, budget fisso una epoca e reload su selection_s per ogni ricetta. C/T/G, A1/C, A2/T, A3/G e A4/G (G scelto per coprire i canali compact, non in base agli score). Controlla code hash, manifest, scaler, reservation, ID, target, maschere, step, report raw e quantili identici al reload stesso backend/batch. Scrive session.json con stati, ricette, hash, conteggi, tempo. Se fallisce, conserva gli artefatti, non sovrascrive il run. Non esegue baseline duplicate in questo smoke. Nessun ranking, calibrazione o valutazione ufficiale.

## Limiti e prossime fasi

P.5.6 deve ancora implementare il freeze effettivo prima degli accessi ufficiali e l'uso delle reservation soltanto dopo freeze. P.5.7 deve completare l'automazione M0-M5 e documentare tutte le evidenze EDA, il protocollo, i controlli e i limiti. Nessun modello vincitore o esito di ablation scientifica dichiarato prima della campagna M. Il gate attuale P.5.1 continua a bloccare gli split ufficiali e la calibration fixed-manifest. Le decisioni sono proposte da condividere con il gruppo.

# Integrazione tecnica A.5.1a (validata)

## Provenienza e perimetro

- Foundation: `a6bb67b8a74b757e3d70bc18b24f5b5768e0434b`.
- Architetture: `dbc403f663db2fedeb1c7a2fd973e4fad99339a1`.
- Evaluation: `d57f7f9af26ac9a9e1520f18ea1710dc8b4374f7`.

Si importano i sei moduli originali di Andrea e le due definizioni architetturali di Gabriele con adattamenti circoscritti. Il trainer precedentemente nel file CNN-GRU-D viene sostituito da `Modelli/training.py`. La CLI `Modelli/main.py` e' un ponte provvisorio verso P.5. Gli originali `Modelli/main.py`, `Modelli/finetune.py` e `preprocess.py` rimangono nel branch modeling; il preprocessing alternativo non entra nella pipeline comune. Nessuna modifica remota. Non applicare la patch su snapshot differenti senza riesaminare il diff.

### Verifiche da eseguire localmente

Dalla root del worktree, con l'ambiente gia' verificato della Foundation e `GREENEARTHNET_DATA_DIR` puntato ai dati originali:

```bash
python -m unittest discover -s tests -v
A51_TEST_DEVICE=mps python -m unittest discover -s tests -p test_integration_a51.py -v
```

Il secondo comando e' una prova esplicita sul Mac. Non abilitare fallback MPS silenziosi. Se un'operazione non e' supportata, registrare l'errore esatto e verificare separatamente CPU.

### Smoke test su dati reali (non esperimenti di performance)

Riutilizzare lo scaler fit-only verificato in precedenza, se disponibile; altrimenti stimarlo una volta:

```bash
mkdir -p runs/a51_scaler
python -m scripts.scaler_diagnostico --save runs/a51_scaler/scaler.json
SCALER=runs/a51_scaler/scaler.json
python -m Modelli.main --mode train --model cnn_grud --epochs 1 --limit 32 --batch 8 --val-batch 8 --device cpu --scaler-path "$SCALER" --run-dir runs/a51_cnn_cpu --baselines
python -m Modelli.main --mode train --model tft --epochs 1 --limit 32 --batch 8 --val-batch 8 --device cpu --scaler-path "$SCALER" --run-dir runs/a51_tft_cpu --baselines
```

Entrambi usano la configurazione architetturale predefinita e soltanto 32 finestre di fit, 8 spaziali e 8 temporali. Il caricamento dei dataset e' completo, ma il forward/training limitato ai subset selezionati. Il checkpoint viene caricato prima dell'evaluation del run. I valori ottenuti non misurano la qualita' dei modelli. Ripetere i due comandi con `--device mps` e directory nuove per verificare il backend Apple. Il limite di 32 e' una scelta di test, non un protocollo sperimentale.

```bash
python -m Modelli.main --mode eval --split train_val_s --ckpt runs/a51_cnn_cpu/best.pt --device cpu --limit 8 --val-batch 8 --run-dir runs/a51_reload_cnn_cpu
```

Per verificare `predict` su un file custom compatibile senza etichette (il vero Hidden Test non e' disponibile):

```bash
python -m Modelli.main --mode predict --split custom --data-dir /percorso/file.npz --ckpt runs/a51_cnn_cpu/best.pt --device cpu --val-batch 8 --run-dir runs/a51_predict_custom
```

I test sintetici costruiscono anche un batch senza alcuna chiave target, verificano l'export NPZ e il rifiuto della modalita' eval quando mancano etichette. I run sono in nuove directory, non sovrascrivono run esistenti. Non si devono eseguire ID/OOD nell'audit. Il flag `--official-final` e' riservato ai futuri checkpoint congelati non-debug; l'opzione non certifica che il gruppo abbia approvato l'esperimento.

## Convenzioni provvisorie e lavori ancora aperti

- Training: pinball normalizzata, early stopping pooled sulle due validation (opzione `equal` disponibile), scelta definitiva in EDA. Reporting in scala originale.
- Residual heads: stesso riferimento del Data Contract per entrambi i modelli; solo il decadimento input GRU-D e' corretto mediante inizializzazione positiva.
- Baseline: residui in scala originale stimati sulle finestre effettivamente selezionate del fit. Fallback dalle medie del fit fornite alla costruzione della baseline. Nessuna calibrazione indipendente dimostrata.
- `mase` e `crps` mantengono le chiavi legacy per compatibilita'; usare esplicitamente `relmae_persistence` e `crps_quantile_approx` nei risultati. La convenzione del benchmark dei docenti deve essere confermata prima della valutazione definitiva.
- Le diagnostiche all-output sono separate dalle metriche supervisionate; crossing/non-finiteness bloccano l'export invece di correggere silenziosamente le predizioni.
- `--mode eval` richiede etichette; `--mode predict` ignora le etichette e produce predizioni e ID. L'Hidden Test reale e il formato di consegna non sono verificati.
- Checkpoint originali senza scaler e protocollo non vengono accettati. Non e' implementato resume optimizer/scheduler.
- Il fine-tuning e la calibrazione originali restano da recuperare e adattare in A.5.1b. Non viene inventata un'implementazione sostitutiva attribuita a Gabriele.
- Le nuove funzionalita' hanno superato la suite di test sui sorgenti integrati e gli smoke test CPU/MPS sui dati reali. Vedere docs/validation.md. Nessun addestramento completo, nessuna scelta architetturale finale, nessun merge.

---

## Estensione successiva A.5.1b

Le limitazioni relative a calibrazione e fine-tuning indicate sopra descrivono lo stato di A.5.1a. La nuova implementazione validata tecnicamente e le istruzioni sono in [integration_a51b.md](integration_a51b.md). Rimane aperto il confronto con il modulo originale di Gabriele; non attribuire il nuovo calibratore al suo lavoro.

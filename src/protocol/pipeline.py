"""Comandi e servizi applicativi della pipeline interna P.5.2."""

from __future__ import annotations
import math
from pathlib import Path
import sys
import time
from src.core.artifacts import read_json, sha256, write_json
from src.core.identity import code_identity
from src.core.paths import output_path
from src.core.runtime import run_child
from src.core.validation import require
from src.evaluation.artifact_validation import check_prediction
from src.evaluation.endpoints import PERSISTENCE_BASELINES as BASELINES
from src.modeling.checkpoints import load_fixed_checkpoint
from src.modeling.registry import AVAILABLE_MODELS as MODEL_CHOICES, HISTORICAL_MODELS as MODELS
from src.protocol.inputs import INTERNAL, prepare_scaler

def training_commands(args, root):
    # Costruisce la mappa {modello: argv} per lanciare i training esplorativi con manifest fisso e baseline incluse.
    models = MODELS if args.model == 'all' else (args.model,)
    return {m: [sys.executable, '-m', 'src.scripts.train', '--mode', 'train', '--model', m,
                '--fixed-manifest', '--run-scope', 'exploratory', '--val-reduction', 'equal', '--baselines',
                '--epochs', str(args.epochs), '--limit', str(args.limit), '--seed', str(args.seed),
                '--batch', str(args.batch), '--val-batch', str(args.val_batch),
                '--num-workers', str(args.num_workers), '--device', args.device,
                '--lr', '0.001', '--wd', '0.0001', '--dropout', '0.1',
                '--scaler-path', str(root / 'scaler.json'), '--run-dir', str(root / m)]
                + (['--plots'] if args.plots else []) for m in models}


def inference_command(args, root):
    # Assembla la riga di comando per eseguire `eval` o `predict` da un checkpoint esistente tramite `src.scripts.train`.
    cmd = [sys.executable, '-m', 'src.scripts.train', '--mode', args.mode, '--split', args.split,
           '--ckpt', str(args.ckpt.expanduser().resolve()), '--run-dir', str(root),
           '--device', args.device, '--val-batch', str(args.val_batch), '--num-workers', str(args.num_workers)]
    # Aggiunge i flag opzionali per cartelle custom, archivi NPZ fidati e generazione grafici.
    if args.data_dir is not None:
        cmd += ['--data-dir', str(args.data_dir.expanduser().resolve())]
    if args.trusted_npz:
        cmd.append('--trusted-npz')
    return cmd + (['--plots'] if args.plots else [])


def check_batches(args, data_root):
    # Verifica il preprocessing e la conformità strutturale del primo batch sugli split interni (`train` e `train_val`).
    from src.preprocessing.batch_validation import verify_batch
    from src.preprocessing.dataset import GreenEarthNetDataset
    from src.preprocessing.contracts import make_loader
    from src.protocol.experiment_manifest import check_partition, split_fixed_validation, SUBSET_SEED
    # Se richiesto, valida il percorso di salvataggio dello scaler prima di prepararlo o stimarlo.
    if args.save_scaler is not None:
        target = output_path(args.save_scaler, data_root)
    scaler, manifest = prepare_scaler(args.scaler_path)
    if args.save_scaler is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        scaler.to_json(target)
    splits = ('train', *INTERNAL) if args.split == 'all' else (args.split,)
    for split in splits:
        # Carica lo split senza dropout stocastico, verifica il manifest e testa il primo batch.
        full = GreenEarthNetDataset(split=split, scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
        if split == 'train':
            check_partition(full, manifest, 'fit')
            ds = full
        else:
            ds, cal = split_fixed_validation(full, manifest)
            del cal
        loader = make_loader(ds, args.batch, seed=SUBSET_SEED, num_workers=args.num_workers)
        batch = next(iter(loader))
        verify_batch(batch)
        print(f'{split}: {len(ds)} finestre autorizzate; primo batch verificato.', flush=True)
        del batch, loader, ds, full
    print('OK: check preprocessing interno; nessun forward neurale o metrica sulla calibration.')


def verify_run(folder, model, args, scaler_dict):
    """Controlla manifest, checkpoint, report e predizioni di un training concluso."""
    from src.protocol.experiment_manifest import MANIFEST_SHA256
    import numpy as np
    # 1) Carica il checkpoint `best.pt` e verifica modello, modalità debug, ricetta principale, codice, manifest e scaler.
    ck = load_fixed_checkpoint(folder / 'best.pt')
    require(ck['name'] == model and ck['debug'] == (args.limit > 0), 'Modello o debug incoerenti.')
    for k in ('seed', 'limit', 'epochs', 'batch', 'val_batch', 'num_workers', 'device'):
        require(ck['args'][k] == getattr(args, k), f'Ricetta diversa: {k}')
    require(ck['code']['code_sha256'] == code_identity()['code_sha256'], 'Codice diverso dal checkpoint.')
    require(sha256(folder/'split_manifest.json') == MANIFEST_SHA256, 'Manifest del run alterato.')
    # Confronto semantico dello scaler: evita dipendere da spazi/ordine JSON.
    require(read_json(folder/'scaler.json') == ck['scaler'] == scaler_dict, 'Scaler diverso dal run comune.')
    provenance = ck['provenance']
    require(read_json(folder/'calibration_reserved.json') == provenance['calibration_reserved'], 'Reservation differente.')
    # 2) Controlla coerenza della baseline probabilistica, presenza delle tabelle CSV e integrità di `history.json`.
    bank = read_json(folder/'persistence_prob.json')
    require(bank['fit_provenance'] == provenance['train'], 'Baseline fit diversa dal training.')
    require((folder/'comparison.csv').is_file() and (folder/'comparison_macro.csv').is_file(), 'Tabelle mancanti.')
    history = read_json(folder/'history.json')
    require(0 < len(history) <= args.epochs and 1 <= ck['epoch'] <= len(history), 'History o best epoch non valide.')
    for row in history:
        require(row['selection_reduction'] == 'equal' and row['train']['skipped_batches'] == 0
                and set(row['validation']) == set(INTERNAL) and all(v['skipped_batches'] == 0 for v in row['validation'].values())
                and math.isclose(row['selection_loss'], sum(v['loss'] for v in row['validation'].values())/len(INTERNAL), abs_tol=1e-12), 'History non conforme.')
    # 3) Verifica tutti i report JSON/CSV e le predizioni NPZ su `selection` per il modello e per le baseline di persistenza.
    reports, records = [], {}
    backend = None
    ck_sha = sha256(folder/'best.pt')
    expected_npz = set()
    for split in INTERNAL:
        reference = None
        for name in (model, *BASELINES):
            prefix = folder/f'{name}_{split}'
            report = read_json(str(prefix)+'_metrics.json')
            require(Path(str(prefix)+'_metrics.csv').is_file(), 'CSV di dettaglio mancante.')
            meta = report['metadata']
            if backend is None:
                backend = meta['device']
            require(meta['device'] == backend and (args.device == 'auto' or backend.split(':')[0] == args.device), 'Backend non coerente.')
            require(meta['model_name'] == name and meta['split'] == split and not meta['inference_only']
                    and meta['data'] == provenance['validation'][split] and meta['scaler'] == ck['scaler']
                    and meta['code']['code_sha256'] == ck['code']['code_sha256'], 'Provenienza report incoerente.')
            if name == model:
                require(meta['checkpoint']['sha256'] == ck_sha, 'Report legato a checkpoint diverso.')
            if name == 'persistence_prob':
                require(meta['baseline_fit'] == provenance['train'], 'Report baseline fuori fit.')
            # Valida il file `.npz` delle predizioni e controlla che ID, target e maschere coincidano tra modello e baseline.
            pred_path = Path(str(prefix)+'_predictions.npz')
            expected_npz.add(pred_path.name)
            record = check_prediction(pred_path, provenance['validation'][split], report)
            if reference is None:
                reference = record
            else:
                require(record[0] == reference[0] and np.array_equal(record[1], reference[1], equal_nan=True)
                        and np.array_equal(record[2], reference[2]), 'Popolazioni non appaiate nel run.')
            # Per la persistenza deterministica verifica che gli intervalli siano degeneri (q10 == q90).
            if name == 'persistence':
                require((record[3][..., 0] == record[3][..., -1]).all(), 'Persistence deterministica non degenere.')
            records[(split, name)] = record
            reports.append(report)
    # 4) Assicura che nella cartella del run non siano stati prodotti file `.npz` imprevisti.
    require({p.name for p in folder.glob('*.npz')} == expected_npz, 'Export NPZ inattesi.')
    return {'ck': ck, 'reports': reports, 'records': records, 'checkpoint_sha256': ck_sha, 'backend': backend}


def combine_runs(results, root):
    # Controlla l'appaiamento tra tutti i modelli eseguiti nella sessione e genera le tabelle globali `comparison*.csv`.
    import numpy as np
    from src.evaluation.evaluator import build_comparison_table
    first_model, first = next(iter(results.items()))
    all_reports = list(first['reports'])
    # Confronta ogni modello successivo con il primo su scaler, provenienza, codice, backend, popolazione e predizioni baseline.
    for model, result in list(results.items())[1:]:
        a, b = first['ck'], result['ck']
        require(a['scaler'] == b['scaler'] and a['provenance'] == b['provenance']
                and a['code']['code_sha256'] == b['code']['code_sha256'] and first['backend'] == result['backend'], 'Run non appaiati per scaler/provenienza/codice.')
        for split in INTERNAL:
            x, y = first['records'][(split, first_model)], result['records'][(split, model)]
            require(x[0] == y[0] and np.array_equal(x[1], y[1], equal_nan=True) and np.array_equal(x[2], y[2]), 'Target/ID diversi tra modelli.')
            for baseline in BASELINES:
                x, y = first['records'][(split, baseline)], result['records'][(split, baseline)]
                require(np.array_equal(x[3], y[3]), 'Baseline diversa tra modelli.')
        # Evita di duplicare le baseline, aggiungendo solo i report del modello neurale corrente.
        all_reports.extend(r for r in result['reports'] if r['metadata']['model_name'] == model)
    build_comparison_table(all_reports, save_csv_path=root/'comparison.csv')
    build_comparison_table(all_reports, section='macro_overall', save_csv_path=root/'comparison_macro.csv')
    return len(all_reports)


def execute_pipeline(args, root, project_root):
    # Orchestra l'intera sessione interna: crea `root`, prepara lo scaler, lancia e verifica ogni modello, poi combina i risultati.
    from src.protocol.experiment_manifest import MANIFEST_SHA256
    commands = training_commands(args, root)
    root.mkdir(parents=True, exist_ok=False)
    # Inizializza `session.json` con lo stato 'running' e tutti i modelli in stato 'pending'.
    state = {'schema': 'greenearthnet.integration_session.v1', 'status': 'running', 'scope': 'internal_only',
             'run_scope': 'exploratory', 'debug': args.limit > 0,
             'manifest_sha256': MANIFEST_SHA256, 'code': code_identity(),
             'runs': {model: {'command': cmd, 'status': 'pending'} for model, cmd in commands.items()}}
    write_json(root/'session.json', state)
    results = {}
    try:
        # Prepara e salva lo scaler fit-only condiviso nella cartella della sessione.
        scaler, _ = prepare_scaler(args.scaler_path)
        scaler.to_json(root/'scaler.json')
        scaler_dict = scaler.to_dict()
        state['scaler_sha256'] = sha256(root/'scaler.json')
        # Esegue in sequenza ogni modello come sottoprocesso, lo riverifica e aggiorna `session.json`.
        for model, cmd in commands.items():
            record = state['runs'][model]
            record['status'] = 'running'
            write_json(root/'session.json', state)
            t0 = time.perf_counter()
            try:
                run_child(cmd, project_root)
                results[model] = verify_run(root/model, model, args, scaler_dict)
                record.update(status='verified', elapsed_sec=time.perf_counter()-t0,
                              checkpoint_sha256=results[model]['checkpoint_sha256'], backend=results[model]['backend'])
            except BaseException:
                record['status'] = 'failed'
                raise
            finally:
                write_json(root/'session.json', state)
        # Costruisce le tabelle comparative globali e chiude la sessione come 'completed'.
        state['comparison_rows'] = combine_runs(results, root)
        state['status'] = 'completed'
    except BaseException as e:
        state.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        # Garantisce l'aggiornamento finale di `session.json` anche in caso di errore o interruzione.
        write_json(root/'session.json', state)
    print(f'OK: pipeline interna, {len(results)} modelli, {state["comparison_rows"]} report appaiati. {root}')
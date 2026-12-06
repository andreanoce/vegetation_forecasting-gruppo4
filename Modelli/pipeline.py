"""Ingresso comune P.5.2: riusa la pipeline integrata, non implementa trainer o metriche."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

MODELS = ('cnn_grud', 'tft')  # sessione storica P.5.2/P.5.4
MODEL_CHOICES = (*MODELS, 'gru_compact')
INTERNAL = ('train_val_s', 'train_val_t')
BASELINES = ('persistence', 'persistence_prob')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--mode', choices=('check', 'pipeline', 'train', 'eval', 'predict'), default='check')
    ap.add_argument('--model', choices=(*MODEL_CHOICES, 'all'), default=None)
    ap.add_argument('--split', choices=('train', *INTERNAL, 'all', 'custom'))
    ap.add_argument('--data-dir', type=Path, help='Solo predict custom esterno a DATA.')
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--scaler-path', type=Path, help='Scaler fit-only esistente; solo check/pipeline.')
    ap.add_argument('--save-scaler', type=Path, help='Solo check; nuovo JSON fit-only.')
    ap.add_argument('--scaler-mode', choices=('fit_only',), help='Lo scaler ufficiale non e ammesso in P.5.2.')
    ap.add_argument('--ckpt', type=Path)
    ap.add_argument('--batch-size', '--batch', dest='batch', type=int, default=128)
    ap.add_argument('--val-batch', type=int, default=128)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    ap.add_argument('--limit', type=int, default=None, help='Default pipeline: 128 finestre di debug; 0: fit completo esplicito.')
    ap.add_argument('--epochs', type=int, default=None, help='Default pipeline: 1 epoca di debug.')
    ap.add_argument('--plots', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='Stampa i comandi senza leggere DATA o scrivere file.')
    a = ap.parse_args(argv)
    if min(a.batch, a.val_batch) < 1 or a.num_workers < 0 or a.seed < 0 or a.seed >= 2**32:
        ap.error('Batch positivi, workers non negativi e seed in [0,2**32).')
    if a.mode in ('pipeline', 'train'):
        if a.run_dir is None or any(x is not None for x in (a.split, a.ckpt, a.data_dir, a.save_scaler)):
            ap.error('Pipeline/train richiede run-dir e non accetta split, ckpt, data-dir, save-scaler.')
        if a.limit == 0 and a.epochs is None:
            ap.error('Per il fit completo indicare esplicitamente --epochs.')
        a.limit = 128 if a.limit is None else a.limit
        a.epochs = 1 if a.epochs is None else a.epochs
        if a.limit < 0 or a.epochs < 1:
            ap.error('Limit non negativo ed epochs positivo.')
        a.model = a.model or 'all'
    elif a.mode == 'check':
        if any(x is not None for x in (a.model, a.ckpt, a.data_dir, a.run_dir, a.limit, a.epochs)) or a.plots or a.split == 'custom':
            ap.error('Check: solo scaler e split interni (all = fit e due selection).')
        if a.scaler_path and a.save_scaler:
            ap.error('Indicare scaler-path o save-scaler, non entrambi.')
        a.split = a.split or 'all'
    else:
        if a.run_dir is None or a.ckpt is None or any(x is not None for x in (a.model, a.scaler_path, a.scaler_mode, a.save_scaler, a.limit, a.epochs)):
            ap.error('Eval/predict richiedono ckpt e run-dir; ricetta e scaler dal checkpoint.')
        if a.mode == 'eval' and (a.split not in INTERNAL or a.data_dir is not None):
            ap.error('Eval solo su una delle due selection interne.')
        if a.mode == 'predict' and (a.split != 'custom' or a.data_dir is None or a.plots):
            ap.error('Predict solo custom esterno, senza metriche o grafici; serve data-dir.')
    return a


def output_path(path, data_root, custom=None):
    p = Path(path).expanduser().resolve()
    for value in (data_root, custom):
        if value is not None:
            root = Path(value).expanduser().resolve()
            require(not (p == root or p.is_relative_to(root) or root.is_relative_to(p)), 'Output sovrapposto a DATA o custom.')
    require(not p.exists(), f'Output gia esistente: {p}')
    return p


def training_commands(args, root):
    models = MODELS if args.model == 'all' else (args.model,)
    return {m: [sys.executable, '-m', 'Modelli.main', '--mode', 'train', '--model', m,
                '--fixed-manifest', '--val-reduction', 'equal', '--baselines',
                '--epochs', str(args.epochs), '--limit', str(args.limit), '--seed', str(args.seed),
                '--batch', str(args.batch), '--val-batch', str(args.val_batch),
                '--num-workers', str(args.num_workers), '--device', args.device,
                '--lr', '0.001', '--wd', '0.0001', '--dropout', '0.1',
                '--scaler-path', str(root / 'scaler.json'), '--run-dir', str(root / m)]
                + (['--plots'] if args.plots else []) for m in models}


def inference_command(args, root):
    cmd = [sys.executable, '-m', 'Modelli.main', '--mode', args.mode, '--split', args.split,
           '--ckpt', str(args.ckpt.expanduser().resolve()), '--run-dir', str(root),
           '--device', args.device, '--val-batch', str(args.val_batch), '--num-workers', str(args.num_workers)]
    if args.data_dir is not None:
        cmd += ['--data-dir', str(args.data_dir.expanduser().resolve())]
    return cmd + (['--plots'] if args.plots else [])


def run_child(command, project_root):
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0')
    subprocess.run(command, cwd=project_root, env=env, check=True)


def prepare_scaler(path):
    from src.Prep.scaler import ArcsinhScaler
    from Modelli.experiment_manifest import load_manifest, verify_metadata_snapshot
    manifest = load_manifest()
    verify_metadata_snapshot(manifest)
    scaler = ArcsinhScaler.from_json(path) if path is not None else ArcsinhScaler.fit_on_train()
    require(scaler.source == 'fit_only' and scaler.provenance.get('fit_windows') == manifest['partitions']['fit']['n_windows']
            and scaler.provenance.get('fit_id_sha256') == manifest['scaler_fit_id_sha256'], 'Scaler non coerente con manifest.')
    return scaler, manifest


def check_batches(args, data_root):
    from scripts.orchestrator import verify_batch
    from src.Prep.dataset import GreenEarthNetDataset
    from src.Eval.contracts import make_loader
    from Modelli.experiment_manifest import check_partition, split_fixed_validation, SUBSET_SEED
    if args.save_scaler is not None:
        target = output_path(args.save_scaler, data_root)
    scaler, manifest = prepare_scaler(args.scaler_path)
    if args.save_scaler is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        scaler.to_json(target)
    splits = ('train', *INTERNAL) if args.split == 'all' else (args.split,)
    for split in splits:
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


def load_fixed_checkpoint(path):
    import torch
    from Modelli.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
    ck = torch.load(Path(path).expanduser().resolve(), map_location='cpu', weights_only=True)
    require(ck.get('schema') == 'greenearthnet.integration.v1' and ck.get('name') in MODEL_CHOICES, 'Checkpoint incompatibile.')
    recipe = ck['args']
    require(recipe.get('fixed_manifest') and recipe.get('manifest_sha256') == MANIFEST_SHA256
            and recipe.get('subset_seed') == SUBSET_SEED and ck['provenance'].get('experiment_manifest') ==
            {'sha256': MANIFEST_SHA256, 'subset_seed': SUBSET_SEED}, 'Checkpoint senza manifest fisso.')
    require(ck.get('calibration') is None, 'Checkpoint calibrato non previsto in P.5.2.')
    return ck


def _independent_metrics(y, p, mask, last, kind):
    """Oracolo locale indipendente dal nucleo: solo statistiche di evaluation raw."""
    import numpy as np
    y = np.asarray(y, dtype=np.float64)
    m = mask.astype(bool) & np.isfinite(y) & (np.abs(y) <= 1.0)
    yt, yp = y[m], p[m]
    n = len(yt)
    point = kind == 'point_only'
    e = yp[:, 0 if point else 1] - yt
    ae, sq = np.abs(e), e**2
    nan = float('nan')

    def mean(v):
        return float(np.mean(v)) if len(v) else nan

    def std(v):
        return float(np.std(v)) if len(v) > 1 else nan

    mse, mae = mean(sq), mean(ae)
    rmse = float(np.sqrt(mse))
    sum_y = float(np.abs(yt).sum())
    anchor = last[m]
    has_anchor = np.isfinite(anchor)
    naive_err = np.abs(yt[has_anchor] - anchor[has_anchor])
    den = float(naive_err.sum())
    naive_mae = mean(naive_err) if den > 0 else nan
    out = dict(n_items=n, n_valid=n, n_windows=len(y), n_mase_valid=int(has_anchor.sum()),
               mse=mse, mse_std=std(sq), mae=mae, mae_std=std(ae), rmse=rmse,
               rmse_std=0.5*std(sq)/rmse if rmse > 0 else nan,
               wmape=float(ae.sum())/sum_y if sum_y > 0 else nan,
               wmape_std=std(ae)*n/sum_y if sum_y > 0 else nan,
               naive_mae=naive_mae,
               mase=mae/naive_mae if den > 0 else nan,
               mase_std=std(ae)/naive_mae if den > 0 else nan,
               relmae_persistence=float(ae[has_anchor].sum())/den if den > 1e-12 else nan)
    if point:
        return out

    # Formula indipendente per quantile, integrale trapezoidale a due intervalli.
    q = np.array([.1, .5, .9])
    err = yt[:, None] - yp
    rho = np.maximum(q*err, (q-1)*err)
    pin = rho.mean(axis=1)
    crps = (rho[:, 0]+rho[:, 1])*(q[1]-q[0]) + (rho[:, 1]+rho[:, 2])*(q[2]-q[1])
    coverage = mean((yt >= yp[:, 0]) & (yt <= yp[:, 2]))
    width = mean(yp[:, 2]-yp[:, 0])
    crossing = mean((np.diff(yp, axis=-1)<0).any(axis=-1))
    emp = np.array([mean(yt <= yp[:, j]) for j in range(3)])
    out.update(pinball_loss=mean(pin), pinball_loss_std=std(pin), crps=mean(crps), crps_std=std(crps),
               wis=mean((2/3)*rho.sum(axis=1)), coverage=coverage, picp=coverage,
               interval_width=width, mpiw=width, crossing_rate=crossing, quantile_crossing_rate=crossing,
               calibration_error=abs(coverage-.8), quantile_calibration_error=float(np.mean(np.abs(emp-q))))
    for j, v in enumerate(q):
        out[f'pinball_q{v:.2f}'] = mean(rho[:, j])
        out[f'pinball_q{v:.2f}_std'] = std(rho[:, j])
        out[f'pinball_q{int(round(v*100)):02d}'] = mean(rho[:, j])
        out[f'empirical_coverage_q{int(round(v*100)):02d}'] = float(emp[j])
    return out


def _check_metric_values(observed, expected, label):
    import numpy as np
    require(set(expected) <= set(observed), f'Metriche mancanti: {label}')
    for key, v in expected.items():
        raw = observed[key]
        try:
            actual = float('nan') if raw is None else float(raw)
        except (TypeError, ValueError):
            raise ValueError(f'Metrica non numerica: {label}/{key}') from None
        if key.startswith('n_'):
            ok = actual == v
        else:
            ok = np.isclose(actual, float(v), rtol=1e-6, atol=1e-8, equal_nan=True)
        require(ok, f'Metrica incoerente: {label}/{key}')


def check_prediction(path, expected, report, *, allow_legacy=True):
    """Verifica indipendente degli artefatti, con supporto storico in sola lettura.

    Il formato legacy non e' un report E.3.2 e non puo' alimentare ranking nuovi.
    """
    import numpy as np
    meta, overall = report.get('metadata', {}), report['overall']
    schema = meta.get('metric_schema')
    legacy = schema is None and 'crps_quantile_approx' in overall and 'wis' not in overall
    if legacy:
        require(allow_legacy, 'Report legacy non ammesso nella campagna E.3.2.')
    else:
        from src.Eval.report_schema import METRIC_SCHEMA, CONVENTIONS, POINT_ONLY_NAMES
        require(schema == METRIC_SCHEMA and meta.get('metric_conventions') == CONVENTIONS,
                'Schema/convenzioni delle metriche non conformi.')
        require('crps_quantile_approx' not in overall, 'Alias storico in report E.3.2.')
        kind = meta.get('forecast_kind')
        require(kind in ('point_only','probabilistic'), 'Tipo di forecast non valido.')
        require(meta.get('model_name') not in POINT_ONLY_NAMES or kind == 'point_only',
                'Baseline deterministica dichiarata probabilistica.')
    with np.load(path, allow_pickle=False) as z:
        ids = z['sample_ids'].tolist()
        p = z['y_pred'].astype(np.float64)
        y = z['y_true'].copy()
        mask = z['target_valid'].copy()
        if not legacy:
            keys = [k for k in ('last_clear_target_raw','last_clear_raw') if k in z.files]
            require(len(keys) == 1, 'Anchor raw mancante o ambiguo.')
            anchor = z[keys[0]].astype(np.float64)
    digest = hashlib.sha256(''.join(i + '\n' for i in ids).encode()).hexdigest()
    require(len(ids) == len(set(ids)) == expected['n_windows'] and digest == expected['ids_sha256'], 'ID predizioni non conformi.')
    allowed_q = (3,) if legacy or kind == 'probabilistic' else (1,3)
    require(p.ndim == 4 and p.shape[:3] == (len(ids),3,3) and p.shape[-1] in allowed_q
            and y.shape == mask.shape == p.shape[:-1], 'Shape non conforme.')
    require(np.isfinite(p).all() and (np.diff(p, axis=-1) >= 0).all(), 'Quantili non finiti o non ordinati.')
    require(((mask == 0) | (mask == 1)).all() and mask.any(), 'Maschera non valida.')
    m = mask.astype(bool)
    require(np.isfinite(y[m]).all(), 'Target valido non finito.')

    if legacy:
        yt, yp = y[m].astype(np.float64), p[m]
        error = yt[:, None] - yp
        q = np.array([.1, .5, .9])
        metrics = {'mae': np.mean(np.abs(error[:, 1])), 'rmse': np.sqrt(np.mean(error[:, 1]**2)),
                   'crps_quantile_approx': 2*np.maximum(q*error, (q-1)*error).mean(),
                   'picp': np.mean((yt >= yp[:, 0]) & (yt <= yp[:, 2])),
                   'mpiw': np.mean(yp[:, 2]-yp[:, 0])}
        _check_metric_values(overall, metrics, 'legacy/overall')
        # Se presente, il vecchio CRPS era l'alias WIS.
        if 'crps' in overall:
            _check_metric_values(overall, {'crps': metrics['crps_quantile_approx']}, 'legacy/overall')
        return ids, y, mask, p

    require(anchor.shape == (len(ids),3) and not np.isinf(anchor).any(), 'Anchor raw non conforme.')
    transport_q = [.5] if p.shape[-1] == 1 else [.1,.5,.9]
    require(meta.get('prediction_quantiles') == transport_q, 'Griglia di trasporto non coerente.')
    if kind == 'point_only':
        require(np.array_equal(p[...,0], p[...,-1]), 'Forecast point-only non degenere.')
        pm = p[..., :1]
        require(report.get('quantiles') == [.5], 'Griglia di metriche point-only non coerente.')
    else:
        pm = p
        require(report.get('quantiles') == [.1,.5,.9], 'Griglia di metriche probabilistiche non coerente.')

    last = np.broadcast_to(anchor[:,None,:], y.shape)
    by_target = report.get('by_target', {})
    names = ('NDVI','GNDVI','EVI')
    require(set(by_target) == set(names), 'Metriche per VI mancanti o inattese.')
    slices = [(overall, y, pm, m, last, 'overall')]
    slices.extend((by_target[name], y[:,:,j], pm[:,:,j,:], m[:,:,j], last[:,:,j], name)
                  for j,name in enumerate(names))
    step_keys = tuple(f'step_{i+1}' for i in range(3))
    by_step, by_st = report.get('by_step',{}), report.get('by_step_and_target',{})
    require(set(by_step)==set(by_st)==set(step_keys), 'Breakdown step mancanti o inattesi.')
    for i, step in enumerate(step_keys):
        require(set(by_st[step])==set(names), f'Breakdown per VI non conforme: {step}')
        slices.append((by_step[step], y[:,i,:], pm[:,i,:,:], m[:,i,:], last[:,i,:], step))
        slices.extend((by_st[step][name], y[:,i,j], pm[:,i,j,:], m[:,i,j], last[:,i,j], f'{step}/{name}')
                      for j,name in enumerate(names))
    target_metrics = []
    for obs, yy, pp, mm, ll, label in slices:
        metrics = _independent_metrics(yy, pp, mm, ll, kind)
        if kind == 'point_only':
            require(set(obs) == set(metrics), f'Metriche non puntuali o schema inatteso: {label}')
        else:
            require('crps_quantile_approx' not in obs, f'Alias storico: {label}')
        _check_metric_values(obs, metrics, label)
        if label in names:
            target_metrics.append(metrics)
    macro = {}
    for key in target_metrics[0]:
        vals = [row[key] for row in target_metrics]
        if key in ('n_items','n_valid','n_mase_valid'):
            macro[key] = sum(vals)
        elif key == 'n_windows':
            macro[key] = len(y)
        else:
            finite = [v for v in vals if np.isfinite(v)]
            macro[key] = float(np.mean(finite)) if finite else float('nan')
    observed_macro = report.get('macro_overall',{})
    require(set(observed_macro)==set(macro), 'Schema macro-overall non conforme.')
    _check_metric_values(observed_macro, macro, 'macro_overall')
    return ids, y, mask, p


def verify_run(folder, model, args, scaler_dict):
    """Controlla manifest, checkpoint, report e predizioni di un training concluso."""
    from Modelli.experiment_manifest import MANIFEST_SHA256
    import numpy as np
    from Modelli.training import code_identity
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
    bank = read_json(folder/'persistence_prob.json')
    require(bank['fit_provenance'] == provenance['train'], 'Baseline fit diversa dal training.')
    require((folder/'comparison.csv').is_file() and (folder/'comparison_macro.csv').is_file(), 'Tabelle mancanti.')
    history = read_json(folder/'history.json')
    require(0 < len(history) <= args.epochs and 1 <= ck['epoch'] <= len(history), 'History o best epoch non valide.')
    for row in history:
        require(row['selection_reduction'] == 'equal' and row['train']['skipped_batches'] == 0
                and set(row['validation']) == set(INTERNAL) and all(v['skipped_batches'] == 0 for v in row['validation'].values())
                and math.isclose(row['selection_loss'], sum(v['loss'] for v in row['validation'].values())/2, abs_tol=1e-12), 'History non conforme.')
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
            pred_path = Path(str(prefix)+'_predictions.npz')
            expected_npz.add(pred_path.name)
            record = check_prediction(pred_path, provenance['validation'][split], report)
            if reference is None:
                reference = record
            else:
                require(record[0] == reference[0] and np.array_equal(record[1], reference[1], equal_nan=True)
                        and np.array_equal(record[2], reference[2]), 'Popolazioni non appaiate nel run.')
            if name == 'persistence':
                require((record[3][..., 0] == record[3][..., -1]).all(), 'Persistence deterministica non degenere.')
            records[(split, name)] = record
            reports.append(report)
    require({p.name for p in folder.glob('*.npz')} == expected_npz, 'Export NPZ inattesi.')
    return {'ck': ck, 'reports': reports, 'records': records, 'checkpoint_sha256': ck_sha, 'backend': backend}


def combine_runs(results, root):
    import numpy as np
    from src.Eval import build_comparison_table
    first_model, first = next(iter(results.items()))
    all_reports = list(first['reports'])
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
        all_reports.extend(r for r in result['reports'] if r['metadata']['model_name'] == model)
    build_comparison_table(all_reports, save_csv_path=root/'comparison.csv')
    build_comparison_table(all_reports, section='macro_overall', save_csv_path=root/'comparison_macro.csv')
    return len(all_reports)


def execute_pipeline(args, root, project_root):
    from Modelli.experiment_manifest import MANIFEST_SHA256
    from Modelli.training import code_identity
    commands = training_commands(args, root)
    root.mkdir(parents=True, exist_ok=False)
    state = {'schema': 'greenearthnet.integration_session.v1', 'status': 'running', 'scope': 'internal_only',
             'debug': args.limit > 0, 'manifest_sha256': MANIFEST_SHA256, 'code': code_identity(),
             'runs': {model: {'command': cmd, 'status': 'pending'} for model, cmd in commands.items()}}
    write_json(root/'session.json', state)
    results = {}
    try:
        scaler, _ = prepare_scaler(args.scaler_path)
        scaler.to_json(root/'scaler.json')
        scaler_dict = scaler.to_dict()
        state['scaler_sha256'] = sha256(root/'scaler.json')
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
        state['comparison_rows'] = combine_runs(results, root)
        state['status'] = 'completed'
    except BaseException as e:
        state.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        write_json(root/'session.json', state)
    print(f'OK: pipeline interna, {len(results)} modelli, {state["comparison_rows"]} report appaiati. {root}')


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        if args.mode == 'check':
            print('Check interno: fit/selection, manifest e scaler fit-only; nessun forward.')
        else:
            root = args.run_dir.expanduser().resolve()
            commands = training_commands(args, root) if args.mode in ('pipeline', 'train') else {'inference': inference_command(args, root)}
            print(json.dumps(commands, indent=2))
        return
    from src.config import DATA_DIR, PROJECT_ROOT
    if args.mode == 'check':
        check_batches(args, DATA_DIR)
    else:
        root = output_path(args.run_dir, DATA_DIR, args.data_dir)
        if args.mode in ('pipeline', 'train'):
            execute_pipeline(args, root, PROJECT_ROOT)
        else:
            ck = load_fixed_checkpoint(args.ckpt)
            if args.mode == 'predict':
                require(ck['debug'], 'Predict custom non-debug sospeso fino al freeze.')
            run_child(inference_command(args, root), PROJECT_ROOT)

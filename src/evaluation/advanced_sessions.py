from pathlib import Path

import numpy as np

from src.evaluation.report_schema import POINT_ONLY_NAMES
from src.core.artifacts import read_json, sha256
from src.core.validation import require
from src.evaluation.artifact_validation import check_prediction
from src.evaluation.endpoints import PERSISTENCE_BASELINES as BASELINES, RIDGE_NAMES
from src.protocol.inputs import INTERNAL, prepare_scaler

POINT_ONLY = POINT_ONLY_NAMES
SCHEMA = 'greenearthnet.advanced_evaluation.v2'
TABLES = ('metrics.csv', 'area_stats.csv', 'paired_area_bootstrap.csv', 'comparison_validation.csv', 'population.csv')


def population_from_dataset(dataset):
    """Ricostruisce ID, target, anchor e lead dalle finestre del dataset."""
    from src.preprocessing.contracts import dataset_indices, dataset_provenance
    from src.config import CLIMATE_TO_IDX, FEATURE_NAMES
    from src.evaluation import official
    root, ids = dataset_indices(dataset)
    require(root.split in INTERNAL, 'P.5.4: solo selection interne.')
    y, masks, last, days, areas, climates, names = [], [], [], [], [], [], []
    for i in ids:
        w = root._windows[i]
        require(w.has_target, 'Selection senza etichette.')
        mask = ~w.target_mask
        masks.append(mask); y.append(np.where(mask, w.target, 0).astype(np.float32))
        # Ancora della persistenza: last_observation() dello script ufficiale dei docenti.
        last.append(official.last_observation([w.history], [w.history_mask], FEATURE_NAMES)[0])
        lead = (w.target_dates - w.history_dates[-1]).astype('timedelta64[D]').astype(np.int64)
        require(np.array_equal(lead, w.positions + 1), 'Timestamp e posizioni target non coerenti.')
        days.append(lead); areas.append(str(root.area[i])); climates.append(str(root.climate[i])); names.append(root.sample_ids[i])
    return dict(ids=np.asarray(names), y=np.asarray(y), valid=np.asarray(masks), last=np.asarray(last, dtype=np.float32),
                days=np.asarray(days), area=np.asarray(areas), climate=np.asarray(climates),
                climate_idx=np.asarray([CLIMATE_TO_IDX.get(c, 0) for c in climates]), provenance=dataset_provenance(dataset))


def load_populations(scaler_path, limit):
    """Carica le popolazioni delle validation interne."""
    from src.protocol.experiment_manifest import split_fixed_validation, SUBSET_SEED
    from src.protocol.advanced_protocol import sample_subset
    from src.preprocessing.dataset import GreenEarthNetDataset
    scaler, manifest = prepare_scaler(scaler_path)
    out = {}
    for split in INTERNAL:
        ds = GreenEarthNetDataset(split, scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
        sel, cal = split_fixed_validation(ds, manifest)
        del cal
        out[split] = population_from_dataset(sample_subset(sel, max(1, limit//4) if limit else 0, SUBSET_SEED))
        del ds, sel
    return scaler.to_dict(), out


def same_array(a, b, message, *, equal_nan=False):
    """Verifica che due array siano identici."""
    require(np.array_equal(a, b, equal_nan=equal_nan), message)


def verify_record(folder, name, split, population, scaler, source_code, checkpoint_sha, fit, *, ridge=False, allow_legacy=True):
    """Verifica un report salvato e le sue predizioni rispetto alla popolazione."""
    prefix = folder/f'{name}_{split}'
    report_path = Path(str(prefix)+'_metrics.json'); npz_path = Path(str(prefix)+'_predictions.npz')
    # Hash prima e dopo la lettura: non usare una sorgente modificata durante l'analisi.
    inputs = {str(p.resolve()): sha256(p) for p in (report_path, npz_path)}
    report = read_json(report_path); meta = report['metadata']
    require(meta['model_name'] == name and meta['split'] == split and not meta['inference_only']
            and meta['data'] == population['provenance'] and meta['scaler'] == scaler
            and meta['code']['code_sha256'] == source_code, 'Provenienza report non coerente.')
    if ridge or name not in BASELINES:
        require(meta['checkpoint']['sha256'] == checkpoint_sha, 'Report legato a checkpoint diverso.')
    if ridge or name == 'persistence_prob':
        require(meta['baseline_fit'] == fit, 'Baseline stimata su fit diverso.')
    if ridge:
        require(meta['distribution'] == ('point_only' if name in POINT_ONLY else 'oof'), 'Distribuzione Ridge non coerente.')
    ids, y, mask, pred = check_prediction(npz_path, population['provenance'], report, allow_legacy=allow_legacy)
    if meta.get('metric_schema') is not None:
        require(meta.get('forecast_kind') == ('point_only' if name in POINT_ONLY else 'probabilistic'),
                'Tipo forecast non coerente.')
    if name in POINT_ONLY:
        require(np.array_equal(pred[...,0], pred[...,-1]), 'Point-only non degenere.')
    same_array(ids, population['ids'], 'ID diversi dalla selection canonica.')
    same_array(mask, population['valid'], 'Maschere diverse dalla selection canonica.')
    same_array(y, population['y'], 'Target diversi dalla selection canonica.', equal_nan=True)
    with np.load(npz_path, allow_pickle=False) as z:
        last_key = 'last_clear_raw' if ridge else 'last_clear_target_raw'
        same_array(z[last_key], population['last'], 'Anchor diversi dalla selection canonica.', equal_nan=True)
        same_array(z['climate_idx'], population['climate_idx'], 'Clima non appaiato.')
        if ridge:
            same_array(z['area'], population['area'], 'Area Ridge non appaiata.')
            same_array(z['lead_days'], population['days'], 'Lead Ridge non appaiati.')
    for p, digest in inputs.items():
        require(sha256(p) == digest, 'Sorgente cambiata durante la verifica.')
    return pred, report, inputs

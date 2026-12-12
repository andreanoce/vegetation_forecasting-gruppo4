"""Ingressi comuni per le partizioni interne."""
from src.core.validation import require


INTERNAL = ('train_val',)


def prepare_scaler(path):
    from src.preprocessing.scaler import ArcsinhScaler
    from src.protocol.experiment_manifest import load_manifest, verify_metadata_snapshot
    manifest = load_manifest()
    verify_metadata_snapshot(manifest)
    scaler = ArcsinhScaler.from_json(path) if path is not None else ArcsinhScaler.fit_on_train()
    require(scaler.source == 'fit_only' and scaler.provenance.get('fit_windows') == manifest['partitions']['fit']['n_windows']
            and scaler.provenance.get('fit_id_sha256') == manifest['scaler_fit_id_sha256'], 'Scaler non coerente con manifest.')
    return scaler, manifest

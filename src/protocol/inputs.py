"""Ingressi comuni per le partizioni interne."""
from src.core.validation import require

# Tupla canonica degli split interni di validation usati durante campagna e protocollo.
INTERNAL = ('train_val',)


def prepare_scaler(path):
    # Import locali per evitare cicli di importazione e costi di avvio non necessari.
    from src.preprocessing.scaler import ArcsinhScaler
    from src.protocol.experiment_manifest import load_manifest, verify_metadata_snapshot
    # Carica il manifest congelato dello split e verifica che i metadati su disco coincidano con lo snapshot.
    manifest = load_manifest()
    verify_metadata_snapshot(manifest)
    # Carica uno scaler già salvato su disco se `path` è fornito; altrimenti lo stima sulla sola partizione fit.
    scaler = ArcsinhScaler.from_json(path) if path is not None else ArcsinhScaler.fit_on_train()
    # Garantisce che lo scaler sia `fit_only` e corrisponda esattamente per numero di finestre e SHA-256 al manifest.
    require(scaler.source == 'fit_only' and scaler.provenance.get('fit_windows') == manifest['partitions']['fit']['n_windows']
            and scaler.provenance.get('fit_id_sha256') == manifest['scaler_fit_id_sha256'], 'Scaler non coerente con manifest.')
    return scaler, manifest
"""I/O degli artefatti JSON e impronte dei file."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

def read_json(path):
    # Legge e deserializza un file JSON codificato in UTF-8.
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    # Calcola l'hash SHA-256 del file leggendolo in streaming a blocchi da 1 MiB ed evitando picchi di RAM su file grandi.
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Scrive JSON UTF-8 tramite sostituzione atomica nella stessa directory."""
    path = Path(path)
    # Serializza in JSON formattato vietando NaN/Infinity (allow_nan=False) per garantire JSON standard valido.
    raw = json.dumps(value, indent=2, allow_nan=False) + '\n'
    # Crea un file temporaneo univoco nella stessa cartella (necessario affinché replace sia atomico sullo stesso filesystem).
    tmp = path.with_name(f'.json-{uuid4().hex}.tmp')
    # Apertura in modalità esclusiva 'x' con fine riga Unix ('\n') per hash riproducibili tra Windows e Linux.
    stream = tmp.open('x', encoding='utf-8', newline='\n')
    try:
        with stream:
            stream.write(raw)
        # Sostituisce atomicamente il file di destinazione solo a scrittura completata.
        tmp.replace(path)
    finally:
        # Rimuove il file temporaneo residuo in caso di eccezione prima della sostituzione.
        tmp.unlink(missing_ok=True)


def write_bytes_atomic(path, payload):
    """Pubblica un artefatto completo tramite sostituzione atomica."""
    path = Path(path)
    # File temporaneo univoco nella stessa directory del file finale.
    tmp = path.with_name(f".artifact-{uuid4().hex}.tmp")
    try:
        # Scrive l'intero payload binario in modalità esclusiva 'xb'.
        with tmp.open("xb") as stream:
            stream.write(payload)
        # Pubblica il file con rinomina atomica solo dopo aver scritto tutti i byte.
        tmp.replace(path)
    finally:
        # Pulisce il temporaneo se la scrittura o la sostituzione falliscono.
        tmp.unlink(missing_ok=True)
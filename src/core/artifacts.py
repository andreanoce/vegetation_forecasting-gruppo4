"""I/O degli artefatti JSON e impronte dei file."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Scrive JSON UTF-8 tramite sostituzione atomica nella stessa directory."""
    path = Path(path)
    raw = json.dumps(value, indent=2, allow_nan=False) + '\n'
    tmp = path.with_name(f'.json-{uuid4().hex}.tmp')
    stream = tmp.open('x', encoding='utf-8', newline='\n')
    try:
        with stream:
            stream.write(raw)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_bytes_atomic(path, payload):
    """Pubblica un artefatto completo tramite sostituzione atomica."""
    path = Path(path)
    tmp = path.with_name(f".artifact-{uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as stream:
            stream.write(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

"""Controlli dei percorsi di output."""
from pathlib import Path

from src.core.validation import require


def paths_overlap(first: Path, second: Path) -> bool:
    """Verifica se due percorsi già risolti coincidono o si contengono."""
    return first.is_relative_to(second) or second.is_relative_to(first)


def output_path(path, data_root, custom=None, *, allow_existing=False):
    p = Path(path).expanduser().resolve()
    for value in (data_root, custom):
        if value is not None:
            root = Path(value).expanduser().resolve()
            require(not (paths_overlap(p, root)), 'Output sovrapposto a DATA o custom.')
    require(allow_existing or not p.exists(), f'Output gia esistente: {p}')
    return p


def create_run_dir(path, data_root, custom=None):
    p = Path(path).expanduser().resolve()
    for source in (data_root, custom):
        if source is not None:
            root = Path(source).expanduser().resolve()
            if root.is_file():
                root = root.parent
            if p.is_relative_to(root):
                raise ValueError("Output vietato dentro la directory dei dati.")
    p.mkdir(parents=True, exist_ok=False)
    return p

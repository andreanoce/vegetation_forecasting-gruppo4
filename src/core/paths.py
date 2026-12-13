"""Controlli dei percorsi di output."""
from pathlib import Path
from src.core.validation import require

def paths_overlap(first: Path, second: Path) -> bool:
    """Verifica se due percorsi già risolti coincidono o si contengono."""
    # Vero se `first` è uguale/sottocartella di `second` oppure viceversa (`second` dentro `first`).
    return first.is_relative_to(second) or second.is_relative_to(first)


def output_path(path, data_root, custom=None, *, allow_existing=False):
    # Risolve il percorso di output espandendo '~' e link simbolici per un confronto affidabile.
    p = Path(path).expanduser().resolve()
    # Impedisce qualsiasi sovrapposizione bidirezionale con la directory DATA o un eventuale percorso custom.
    for value in (data_root, custom):
        if value is not None:
            root = Path(value).expanduser().resolve()
            require(not (paths_overlap(p, root)), 'Output sovrapposto a DATA o custom.')
    # Salvo richiesta esplicita (allow_existing=True), vieta di puntare a un percorso già esistente.
    require(allow_existing or not p.exists(), f'Output gia esistente: {p}')
    return p


def create_run_dir(path, data_root, custom=None):
    # Risolve il percorso di destinazione della nuova run
    p = Path(path).expanduser().resolve()
    # Verifica che la directory di output non cada dentro `data_root` né dentro `custom`
    for source in (data_root, custom):
        if source is not None:
            root = Path(source).expanduser().resolve()
            # Se la sorgente è un singolo file (es. archivio o singolo .npz), protegge la sua cartella padre
            if root.is_file():
                root = root.parent
            if p.is_relative_to(root):
                raise ValueError("Output vietato dentro la directory dei dati.")
    # Crea atomicamente la cartella (e gli eventuali genitori), fallendo se la directory finale esiste già
    p.mkdir(parents=True, exist_ok=False)
    return p
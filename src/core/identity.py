"""Identità del codice e delle configurazioni operative."""
import hashlib
import subprocess

def code_identity():
    """Identità comune di codice operativo e configurazioni, anche sul worktree."""
    # Import locale per evitare dipendenze circolari e facilitare eventuali override di PROJECT_ROOT nei test.
    from src.config import PROJECT_ROOT

    # Raccoglie tutti i sorgenti Python in src/ e scripts/, i JSON in configs/ e i tre file principali espliciti.
    patterns = ("src/**/*.py", "scripts/**/*.py", "configs/*.json")
    paths = [path for pattern in patterns for path in PROJECT_ROOT.glob(pattern)]
    paths.extend(PROJECT_ROOT / name for name in (
        "main_interattivo.py", "run_campaign.py", "configs/train_tiles_crop60.txt",
    ))

    # Calcola un hash SHA-256 cumulativo in ordine deterministico indipendente dal sistema operativo.
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(PROJECT_ROOT).as_posix()):
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        # Include il percorso relativo terminato da byte nullo per evitare ambiguità di concatenazione tra nomi file.
        h.update(relative.encode("utf-8") + b"\0")
        # Normalizza i fine riga CRLF -> LF prima di hashare il contenuto, garantendo identicità tra Windows e Linux/Colab.
        h.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())

    def git(*args):
        # Esegue un comando git nella root del progetto; restituisce None se git non è disponibile o manca la cartella .git.
        try:
            return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    # File e cartelle non tracciati non contano: il codice eseguito e' gia' coperto da code_sha256 su src/, scripts/ e configs/.
    status = git("status", "--porcelain", "--untracked-files=no")
    # Restituisce commit HEAD, flag dirty (None se non è un repo git) e impronta complessiva del codice.
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None,
            "code_sha256": h.hexdigest()}
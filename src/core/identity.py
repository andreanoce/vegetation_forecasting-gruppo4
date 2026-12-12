"""Identità del codice e delle configurazioni operative."""
import hashlib
import subprocess

from src.core.artifacts import sha256


def code_identity():
    """Identità comune di codice operativo e configurazioni, anche sul worktree."""
    from src.config import PROJECT_ROOT

    patterns = ("src/**/*.py", "scripts/**/*.py", "configs/*.json")
    paths = [path for pattern in patterns for path in PROJECT_ROOT.glob(pattern)]
    paths.extend(PROJECT_ROOT / name for name in (
        "main_interattivo.py", "run_campaign.py", "configs/train_tiles_crop60.txt",
    ))
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(PROJECT_ROOT).as_posix()):
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        h.update(relative.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())

    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    # File e cartelle non tracciati (es. un clone annidato) non contano: il codice
    # eseguito e' gia' coperto da code_sha256 su src/, scripts/ e configs/.
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None,
            "code_sha256": h.hexdigest()}

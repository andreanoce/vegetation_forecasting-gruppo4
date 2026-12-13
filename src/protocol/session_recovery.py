"""Lock di esecuzione e ricevute immutabili per interruzioni tecniche."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import time
from uuid import uuid4
from src.core.artifacts import sha256

# Elenco chiuso dei file di lock ammessi nel protocollo e versioni degli schemi JSON.
LOCKS = (".campaign.lock", ".selection-order.lock", ".calibration.lock", ".official.lock")
OWNER_SCHEMA = "greenearthnet.lock_owner.v1"
RECOVERY_SCHEMA = "greenearthnet.interruption.v1"


@contextmanager
def exclusive(root, *, lock_name=".campaign.lock"):
    # Verifica che il nome del lock appartenga all'elenco autorizzato.
    if lock_name not in LOCKS:
        raise ValueError(f"Lock sconosciuto: {lock_name}")
    lock = Path(root) / lock_name
    # Prepara il payload identificativo del proprietario (host, PID e token univoco).
    owner = dict(schema=OWNER_SCHEMA, host=socket.gethostname(), pid=os.getpid(), token=uuid4().hex)
    raw = (json.dumps(owner, sort_keys=True) + "\n").encode()
    # Crea il file di lock in modalità esclusiva ("xb") per impedire accessi concorrenti.
    try:
        with lock.open("xb") as stream:
            stream.write(raw)
    except FileExistsError as exc:
        raise ValueError(f"Sessione occupata o interrotta. Verificare il lock {lock}.") from exc
    try:
        yield
    finally:
        # Rimuove il lock all'uscita solo se esiste ancora e contiene esattamente i byte scritti da questo processo.
        if lock.is_file() and lock.read_bytes() == raw:
            lock.unlink()


def process_is_alive(pid):
    # Verifica su POSIX se un processo con il PID indicato è attivo inviando il segnale nullo 0.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Il processo esiste ma appartiene a un altro utente.
        return True
    return True


@contextmanager
def recovery_guard(path):
    """Serializza due recovery concorrenti. Il sistema rilascia il lock al termine del processo."""
    # Impedisce che il file di guardia sia un symlink e acquisisce un flock esclusivo non bloccante.
    if path.is_symlink():
        raise ValueError("Percorso di coordinamento recovery tramite link.")
    import fcntl

    with path.open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def file_digest(path):
    # Restituisce lo SHA-256 del file se esiste su disco, altrimenti None (es. crash prima della creazione dello stato).
    return sha256(path) if path.is_file() else None


def recover_lock(root, lock_name, *, reason, workers_stopped=False, interrupted=(), previous_host_stopped=False):
    """Archivia un lock orfano, anche cross-host previa attestazione esplicita."""
    # Valida i prerequisiti: lock noto, motivazione non vuota, conferma di arresto dei worker e sistema POSIX.
    if lock_name not in LOCKS or not isinstance(reason, str) or not reason.strip() or workers_stopped is not True:
        raise ValueError("Serve un lock valido, una motivazione e la verifica dei processi figli.")
    if os.name != "posix":
        raise ValueError("Il recovery automatico richiede la verifica del PID su POSIX.")
    root = Path(root).resolve(strict=True)
    journal = root / "recovery"
    if journal.is_symlink():
        raise ValueError("Directory recovery tramite link.")
    journal.mkdir(exist_ok=True)
    # Serializza eventuali recovery simultanei tramite il file di guardia `.guard`.
    with recovery_guard(journal / ".guard"):
        lock = root / lock_name
        if not lock.is_file() or lock.is_symlink():
            raise ValueError("Lock assente o tramite link.")
        # Legge e valida il JSON del proprietario registrato nel file di lock.
        raw = lock.read_bytes()
        try:
            owner = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("Lock storico o illeggibile: proprietario non verificabile.") from exc
        if (not isinstance(owner, dict) or owner.get("schema") != OWNER_SCHEMA
                or not isinstance(owner.get("host"), str) or not owner["host"].strip()
                or type(owner.get("pid")) is not int or owner["pid"] < 1):
            raise ValueError("Proprietario del lock non verificabile.")

        # Confronta l'host del lock con l'host corrente per distinguere recovery locale e cross-host.
        recovery_host = socket.gethostname()
        cross_host = owner["host"] != recovery_host

        if cross_host:
            # In modalità cross-host richiede conferma esplicita che la macchina precedente sia spenta.
            if previous_host_stopped is not True:
                raise ValueError(
                    "Host diverso: confermare esplicitamente "
                    "che la VM precedente e tutti i worker sono terminati."
                )
        elif process_is_alive(owner["pid"]):
            # Sullo stesso host vieta il recovery se il processo proprietario risulta ancora vivo.
            raise ValueError("Processo attivo: recovery vietato.")

        # Valida gli eventuali file di stato dei tentativi interrotti e ne registra l'impronta SHA-256 (o None se assenti).
        inputs = {}
        for candidate in interrupted:
            path = Path(candidate).expanduser().absolute()
            parent = path.parent
            expected = (".campaign.lock" if path.name == "attempt.json" and re.fullmatch(r"attempt_[0-9]{3}", parent.name)
                        else ".official.lock" if path.name == "session.json" and re.fullmatch(r"official_attempt_[0-9]{3}", parent.name)
                        else None)
            if (not parent.is_dir() or path.resolve() != path or not path.is_relative_to(root)
                    or expected != lock_name):
                raise ValueError(f"Registro di tentativo non conforme al lock: {path}")
            if path.exists() and json.loads(path.read_bytes()).get("status") != "running":
                raise ValueError(f"Lo stato del tentativo non è running: {path}")
            inputs[str(path)] = file_digest(path)

        # Archivia una copia esatta del lock e scrive la ricevuta immutabile `receipt.json` in una cartella univoca.
        out = journal / f"{time.time_ns()}-{uuid4().hex}"
        out.mkdir()
        (out / lock_name).write_bytes(raw)
        receipt = dict(schema=RECOVERY_SCHEMA, lock_name=lock_name, lock_sha256=hashlib.sha256(raw).hexdigest(),
                       reason=reason.strip(), attempts=inputs,
                       owner_host=owner["host"], owner_pid=owner["pid"],
                       recovery_host=recovery_host,
                       recovery_mode="cross_host" if cross_host else "same_host",
                       previous_host_stopped=bool(cross_host and previous_host_stopped))
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        # Verifica che il lock non sia mutato durante le operazioni di archiviazione prima di rimuoverlo.
        if lock.read_bytes() != raw:
            raise ValueError("Il lock è cambiato durante il recovery.")
        lock.unlink()
        return out / "receipt.json"


def interruption_evidence(root, state_path, lock_name):
    """Accetta soltanto la ricevuta legata ai byte dello stato lasciato dal crash."""
    # Cerca nel journal `recovery/` una ricevuta valida per `lock_name` che copra esattamente `state_path`.
    root, state_path = Path(root).resolve(), Path(state_path).resolve()
    for path in sorted((root / "recovery").glob("*/receipt.json")):
        if path.resolve() != path:
            raise ValueError("Ricevuta recovery tramite link.")
        record = json.loads(path.read_bytes())
        attempts = record.get("attempts", {})
        if record.get("schema") != RECOVERY_SCHEMA or record.get("lock_name") != lock_name or str(state_path) not in attempts:
            continue
        # Controlla che il lock archiviato e lo stato attuale su disco coincidano con gli hash salvati nella ricevuta.
        archive = path.parent / lock_name
        if (archive.resolve() != archive or not archive.is_file() or file_digest(archive) != record.get("lock_sha256")
                or attempts[str(state_path)] != file_digest(state_path)):
            raise ValueError(f"Evidenza recovery alterata: {state_path}")
        return {str(path): file_digest(path), str(archive): file_digest(archive)}
    return {}
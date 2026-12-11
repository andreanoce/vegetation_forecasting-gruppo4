"""Archivia un lock orfano conservando i registri dei tentativi interrotti."""
import argparse
from pathlib import Path

from src.protocol.session_recovery import LOCKS, recover_lock
from src.protocol.campaign import root_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--lock", required=True, choices=LOCKS)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--workers-stopped", action="store_true",
                        help="Conferma di aver verificato che anche i processi figli sono terminati.")
    parser.add_argument("--interrupted", action="append", type=Path, default=[],
                        help="Percorso di attempt.json o session.json interrotto, ripetibile.")
    parser.add_argument(
        "--previous-host-stopped", action="store_true",
        help="Attesta che la VM precedente e tutti i suoi worker sono terminati."
    )
    args = parser.parse_args()
    receipt = recover_lock(root_path(args.root), args.lock, reason=args.reason,
                           workers_stopped=args.workers_stopped, interrupted=args.interrupted,
                           previous_host_stopped=args.previous_host_stopped)
    print("Ricevuta di recovery:", receipt)


if __name__ == "__main__":
    main()

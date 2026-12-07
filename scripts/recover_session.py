"""Ingresso storico. Delega a src.cli.recover_session."""
from importlib import import_module
from runpy import run_module
import sys

if __name__ == "__main__":
    run_module("src.cli.recover_session", run_name="__main__")
else:
    sys.modules[__name__] = import_module("src.cli.recover_session")

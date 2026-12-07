"""Ingresso storico. Delega a src.cli.split_diagnostico."""
from importlib import import_module
from runpy import run_module
import sys

if __name__ == "__main__":
    run_module("src.cli.split_diagnostico", run_name="__main__")
else:
    sys.modules[__name__] = import_module("src.cli.split_diagnostico")

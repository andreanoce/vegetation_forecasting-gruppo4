"""Ingresso storico. Delega a src.cli.run_m5."""
from importlib import import_module
from runpy import run_module
import sys

if __name__ == "__main__":
    run_module("src.cli.run_m5", run_name="__main__")
else:
    sys.modules[__name__] = import_module("src.cli.run_m5")

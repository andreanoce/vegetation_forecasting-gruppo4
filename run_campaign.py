"""Ingresso storico. Delega a src.scripts.campaign."""
from importlib import import_module
from runpy import run_module
import sys

if __name__ == "__main__":
    run_module("src.scripts.campaign", run_name="__main__")
else:
    sys.modules[__name__] = import_module("src.scripts.campaign")

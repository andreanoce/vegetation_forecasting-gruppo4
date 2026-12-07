"""Ingresso storico. Delega a src.cli.verify_experiment_manifest."""
from importlib import import_module
from runpy import run_module
import sys

if __name__ == "__main__":
    run_module("src.cli.verify_experiment_manifest", run_name="__main__")
else:
    sys.modules[__name__] = import_module("src.cli.verify_experiment_manifest")

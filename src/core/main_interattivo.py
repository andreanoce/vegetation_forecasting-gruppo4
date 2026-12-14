from importlib import import_module
from pathlib import Path
from runpy import run_module
import sys

# Permette anche l'avvio diretto (python src/core/main_interattivo.py) oltre a python -m src.core.main_interattivo.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    run_module("src.scripts.interactive", run_name="__main__")
else:
    sys.modules[__name__] = import_module("src.scripts.interactive")

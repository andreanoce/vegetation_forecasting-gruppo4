"""Compatibilità degli import storici con src.cli.pipeline."""
from importlib import import_module
import sys

if __name__ == "__main__":
    import_module("src.cli.pipeline").main()
else:
    sys.modules[__name__] = import_module("src.cli.pipeline")

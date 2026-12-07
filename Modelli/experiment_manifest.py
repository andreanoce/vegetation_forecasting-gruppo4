"""Compatibilità degli import storici con src.protocol.experiment_manifest."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.protocol.experiment_manifest")

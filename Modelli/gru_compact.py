"""Compatibilità degli import storici con src.modeling.models.gru_compact."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.modeling.models.gru_compact")

"""Compatibilità degli import storici con src.modeling.losses."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.modeling.losses")

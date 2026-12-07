"""Compatibilità degli import storici con src.modeling.models.tcn_delay."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.modeling.models.tcn_delay")

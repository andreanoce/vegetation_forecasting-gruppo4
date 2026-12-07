"""Compatibilità degli import storici con src.data.preprocessing."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.data.preprocessing")

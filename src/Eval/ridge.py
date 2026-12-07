"""Compatibilità degli import storici con src.evaluation.ridge."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.evaluation.ridge")

"""Compatibilità degli import storici con src.evaluation.baselines."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.evaluation.baselines")

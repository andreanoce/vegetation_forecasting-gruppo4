"""Compatibilità degli import storici con src.evaluation.report_schema."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.evaluation.report_schema")

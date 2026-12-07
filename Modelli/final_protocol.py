"""Compatibilità degli import storici con src.protocol.final_protocol."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.protocol.final_protocol")

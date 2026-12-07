"""Compatibilità degli import storici con src.protocol.advanced_protocol."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.protocol.advanced_protocol")

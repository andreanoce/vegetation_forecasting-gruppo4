"""Compatibilità degli import storici con src.protocol.session_recovery."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.protocol.session_recovery")

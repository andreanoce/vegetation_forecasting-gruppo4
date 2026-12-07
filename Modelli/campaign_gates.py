"""Compatibilità degli import storici con src.protocol.campaign_gates."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("src.protocol.campaign_gates")

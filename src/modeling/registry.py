"""Famiglie disponibili e insiemi ammessi dai diversi ingressi."""
import importlib


MODEL_MODULES = {
    "cnn_grud": "src.modeling.models.cnn_grud",
    "tft": "src.modeling.models.tft",
    "gru_compact": "src.modeling.models.gru_compact",
    "tsmixer": "src.modeling.models.tsmixer",
    "tcn_delay": "src.modeling.models.tcn_delay",
}

AVAILABLE_MODELS = tuple(MODEL_MODULES)
HISTORICAL_MODELS = ("cnn_grud", "tft")
CAMPAIGN_REFERENCES = {"C": "cnn_grud", "T": "tft", "G": "gru_compact", "M": "tsmixer", "D": "tcn_delay"}
CAMPAIGN_MODELS = tuple(CAMPAIGN_REFERENCES.values())


def load_model_module(name):
    if name not in MODEL_MODULES:
        raise ValueError(f"Modello non riconosciuto: {name}")
    return importlib.import_module(MODEL_MODULES[name])

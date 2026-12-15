from pathlib import Path

from src.core.artifacts import sha256
from src.core.validation import require
from src.modeling.registry import AVAILABLE_MODELS

CHECKPOINT_SCHEMA = "greenearthnet.integration.v1"


def checkpoint_info(path, ck):
    """Informazioni principali di un checkpoint per i report."""
    return {"path": str(Path(path).resolve()), "sha256": sha256(path),
            "epoch": ck["epoch"], "debug": ck["debug"], "code": ck["code"],
            "calibration": ck.get("calibration"), "finetuning": ck["provenance"].get("finetuning"),
            "experiment_manifest": ck["provenance"].get("experiment_manifest")}


def load_fixed_checkpoint(path):
    """Carica un checkpoint e ne verifica schema e manifest."""
    import torch
    from src.protocol.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
    ck = torch.load(Path(path).expanduser().resolve(), map_location='cpu', weights_only=True)
    require(ck.get('schema') == CHECKPOINT_SCHEMA and ck.get('name') in AVAILABLE_MODELS, 'Checkpoint incompatibile.')
    recipe = ck['args']
    require(recipe.get('fixed_manifest') and recipe.get('manifest_sha256') == MANIFEST_SHA256
            and recipe.get('subset_seed') == SUBSET_SEED and ck['provenance'].get('experiment_manifest') ==
            {'sha256': MANIFEST_SHA256, 'subset_seed': SUBSET_SEED}, 'Checkpoint senza manifest fisso.')
    require(ck.get('calibration') is None, 'Checkpoint calibrato non previsto in P.5.2.')
    return ck

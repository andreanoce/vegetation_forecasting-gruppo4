import hashlib
import json

from src.evaluation.evaluator import build_comparison_table

SUMMARY_SCHEMA = "greenearthnet.exploratory_summary.v1"
OUTPUT_OPTIONS = frozenset(("run_dir", "scaler_path", "ckpt", "plots", "data_dir"))


def run_recipe(run_id, parameters, *, fit, selection, scaler_sha256, checkpoint_sha256):
    """Costruisce la ricetta di un run e ne calcola l'hash."""
    recipe = {
        "parameters": {key: value for key, value in parameters.items() if key not in OUTPUT_OPTIONS},
        "fit": fit,
        "selection": selection,
        "scaler_sha256": scaler_sha256,
    }
    raw = json.dumps(recipe, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return dict(run_id=run_id, recipe=recipe, recipe_sha256=hashlib.sha256(raw).hexdigest(),
                checkpoint_sha256=checkpoint_sha256)


def comparison_by_run(reports, runs, *, section, metrics):
    """Tabella di confronto con l'hash della ricetta di ogni run."""
    table = build_comparison_table(reports, section=section, metrics=metrics, include_window_counts=True)
    if not table.empty:
        recipes = {run["run_id"]: run["recipe_sha256"] for run in runs}
        table["recipe_sha256"] = table["run_id"].map(recipes)
    return table


def rank_by_run(table):
    """Ordina le righe per WIS all'interno di ogni split."""
    return table.dropna(subset=["wis"]).sort_values(["split", "wis", "run_id", "model"])

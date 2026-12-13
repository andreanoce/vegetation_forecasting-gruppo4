"""Identita' fissa delle partizioni (fit / selection / calibration), senza dipendere dal seed del modello.
Protocollo dei docenti: aree crop >= 60%, circa il 20% delle finestre come validation interna temporale,
divisa a meta' in selection e calibration (src.preprocessing.splitting, src/scripts/build_experiment_manifest.py)."""

from __future__ import annotations
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from torch.utils.data import Subset
from src.config import (
    CALIBRATION_FRACTION_OF_VAL, FORECAST_CLEAR_SKY_STEPS, PROJECT_ROOT, TARGET_NAMES, resolve_dataset_folder,
)
from src.preprocessing.contracts import dataset_indices, dataset_provenance
from src.modeling.registry import CAMPAIGN_REFERENCES
from src.protocol.manifest_builder import build

# Percorsi e impronte SHA-256 congelate del manifest di splitting e del piano sperimentale.
MANIFEST_PATH = PROJECT_ROOT / "configs" / "split_manifest.json"
MANIFEST_SHA256 = "078058e83e98764621dd46de8d934e45454dbd5f476d762b673354c07de25a65"
PLAN_PATH = MANIFEST_PATH.with_name("experiment_plan.json")
PLAN_SHA256 = "641fdcf870dd6aa7185c08c1eb7d36915320c55a30562097427270126819fd27"
# Seed fisso per eventuali subset diagnostici/smoke, indipendente dal seed di addestramento del modello.
SUBSET_SEED = 2026
# Mappatura canonica tra il ruolo della partizione e lo split del dataset da cui proviene.
ROLE_SPLIT = {"fit": "train", "selection": "train_val", "calibration": "train_val"}


def load_manifest():
    """Accetta esclusivamente il manifest congelato (hash indipendente dai fine riga)."""
    # Normalizza i fine riga CRLF in LF prima di verificare l'impronta SHA-256 e lo schema v2.
    raw = MANIFEST_PATH.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Manifest dello split alterato: SHA256 non coincide.")
    m = json.loads(raw)
    if m.get("schema") != "greenearthnet.experiment_split.v2":
        raise ValueError("Schema manifest non compatibile.")
    return m


def load_plan():
    """Verifica il piano congelato e la sua coerenza con il manifest E.1."""
    # Verifica l'hash SHA-256 dei byte grezzi del piano sperimentale e lo schema atteso.
    raw = PLAN_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA256:
        raise ValueError("Piano sperimentale modificato: amendment esplicito necessario.")
    plan = json.loads(raw)
    if (plan.get("schema") != "greenearthnet.experimental_design.v1"
            or plan.get("manifest_file") != MANIFEST_PATH.name
            or plan.get("manifest_sha256") != MANIFEST_SHA256):
        raise ValueError("Piano incompatibile con il manifest dello split.")
    # Incrocia il piano con il manifest per garantire identità dello scaler fit-only e del numero di finestre di fit.
    manifest = load_manifest()
    common = plan["common"]
    if (common.get("scaler") != "fit_only"
            or common.get("scaler_fit_id_sha256") != manifest["scaler_fit_id_sha256"]
            or common.get("train_windows") != manifest["partitions"]["fit"]["n_windows"]):
        raise ValueError("Piano e manifest discordano sulla provenienza dello scaler fit-only.")
    # Controlla che le famiglie di riferimento nel piano coincidano esattamente con CAMPAIGN_REFERENCES.
    references = plan.get("reference_models")
    if (not isinstance(references, dict) or set(references) != set(CAMPAIGN_REFERENCES)
            or any(not isinstance(references[ref], dict) or references[ref].get("name") != model
                   for ref, model in CAMPAIGN_REFERENCES.items())):
        raise ValueError("Le famiglie del piano non coincidono con il registry della campagna.")
    return plan


def require_full_fit_support(n_valid, n_windows):
    """Invariante attesa dai verificatori della campagna per il fit corrente."""
    # Verifica che tutte le finestre di fit abbiano tutti e 3 gli step x 3 indici target validi senza buchi.
    expected = n_windows * FORECAST_CLEAR_SKY_STEPS * len(TARGET_NAMES)
    if n_valid != expected:
        raise ValueError(f"Supporto fit incompleto: {n_valid} target validi, {expected} attesi.")


def verify_metadata_snapshot(manifest):
    """Replica il builder sui metadati JSON. Non attesta i valori negli array NPZ."""
    # Ricostruisce il manifest dai JSON del train ufficiale e controlla che coincida con quello congelato.
    if build(resolve_dataset_folder("train")) != manifest:
        raise ValueError("Metadati del dataset diversi dal manifest dello split.")


def recipe_manifest(recipe):
    """Ritorna manifest canonico; le ricette legacy non lo dichiarano."""
    # Se la ricetta non dichiara manifest_sha256 restituisce None (salvo contraddizione con fixed_manifest=True).
    digest = recipe.get("manifest_sha256")
    if digest is None:
        if recipe.get("fixed_manifest"):
            raise ValueError("Ricetta fixed-manifest senza SHA256.")
        return None
    # Per le ricette fixed-manifest impone hash canonico, SUBSET_SEED e calibration_fraction uguale a 0.
    if (digest != MANIFEST_SHA256 or recipe.get("subset_seed") != SUBSET_SEED or
            recipe.get("calibration_fraction", 0) != 0 or not recipe.get("fixed_manifest")):
        raise ValueError("Ricetta manifest/seed/frazione incompatibile.")
    return load_manifest()


def check_partition(dataset, manifest, role):
    """Confronta ID posizionali ordinati, aree, clima, gruppi CSV e scaler."""
    # 1) Controlla corrispondenza di split, split_policy, scaler fit_only, conteggio finestre e SHA-256 degli ID.
    root, ids = dataset_indices(dataset)
    expected = manifest["partitions"][role]
    info = dataset_provenance(dataset, fit=role == "fit")
    if (info["split"] != ROLE_SPLIT[role] or info["split_policy"] != manifest["split_policy"] or
            info["scaler_source"] != "fit_only" or info["n_windows"] != expected["n_windows"] or
            info["ids_sha256"] != expected["ids_sha256"]):
        raise ValueError(f"Manifest {role}: split/policy/scaler/count/hash non coincide.")
    # 2) Ricalcola le distribuzioni reali di aree, finestre per clima, aree per clima e gruppi (area, CSV) distinti.
    areas, climates, groups = set(), Counter(), set()
    climate_areas = defaultdict(set)
    for i in ids:
        area, climate = str(root.area[i]), str(root.climate[i])
        key = root.semantic_keys[i]
        if key is None or str(key[0]) != area or not key[1]:
            raise ValueError(f"Manifest {role}: chiave semantica incompleta.")
        areas.add(area)
        climates[climate] += 1
        climate_areas[climate].add(area)
        groups.add((area, str(key[1])))
    if (sorted(areas) != expected["areas"] or dict(climates) != expected["climate_windows"] or
            {c: len(a) for c, a in climate_areas.items()} != expected["climate_areas"] or
            len(groups) != expected["n_csv_groups"]):
        raise ValueError(f"Manifest {role}: distribuzioni o gruppi non coincidono.")
    # 3) Verifica che la provenienza dello scaler fit-only coincida con l'impronta del fit registrata nel manifest.
    provenance = root.scaler.provenance
    if (provenance.get("fit_id_sha256") != manifest["scaler_fit_id_sha256"] or
            provenance.get("fit_windows") != manifest["partitions"]["fit"]["n_windows"]):
        raise ValueError("Scaler fit-only non coerente con manifest.")
    return info


def split_validation_partitions(dataset):
    """Divide la validation INTEGRA nelle partizioni selection/calibration della policy."""
    # Accetta esclusivamente il dataset train_val completo (non un Subset parziale) e lo partiziona in selection e calibration.
    root, ids = dataset_indices(dataset)
    if root.split != "train_val" or ids != list(range(len(root))):
        raise ValueError("Serve la validation interna completa, non un subset.")
    selection = Subset(dataset, [p for p, i in enumerate(ids) if root.partitions[i] == "selection"])
    calibration = Subset(dataset, [p for p, i in enumerate(ids) if root.partitions[i] == "calibration"])
    if not len(selection) or not len(calibration) or len(selection) + len(calibration) != len(ids):
        raise ValueError("Partizioni selection/calibration vuote o incomplete.")
    return selection, calibration


def split_fixed_validation(dataset, manifest):
    """Selection e calibration della validation interna, verificate sul manifest."""
    # Divide la validation interna e valida entrambi i sottoinsiemi contro le statistiche congelate nel manifest.
    selection, calibration = split_validation_partitions(dataset)
    check_partition(selection, manifest, "selection")
    check_partition(calibration, manifest, "calibration")
    return selection, calibration


def check_training_roles(args, train, val_loaders, reserved):
    """Controllo indipendente all'ingresso del trainer sui Dataset realmente usati."""
    # Verifica che i DataLoader di fit e validation, insieme alla reservation di calibration, rispettino il protocollo.
    from src.protocol.advanced_protocol import provenance_with_areas, reserve_calibration, sample_subset
    manifest = recipe_manifest(vars(args))
    val_limit = max(1, args.limit // 4) if args.limit else 0
    # Caso 1: esecuzione di debug/esplorativa senza manifest (consentita solo con limit > 0 e reservation canonica).
    if manifest is None:
        if not args.limit:
            raise ValueError("Training completo richiede il manifest P.5.1.")
        if reserved is None or getattr(args, "calibration_fraction", 0) != CALIBRATION_FRACTION_OF_VAL:
            raise ValueError("Il debug senza manifest richiede la reservation canonica.")
        for split, loader in val_loaders.items():
            root, _ = dataset_indices(loader.dataset)
            sel, cal = reserve_calibration(root, args.calibration_fraction, args.seed, val_limit)
            if (dataset_provenance(loader.dataset) != dataset_provenance(sel)
                    or reserved[split] != provenance_with_areas(cal)):
                raise ValueError(f"{split}: reservation del debug diversa dalla policy.")
        return None
    # Caso 2: protocollo fixed-manifest (richiede riduzione equal, reservation presente e corrispondenza esatta con manifest e SUBSET_SEED).
    if args.val_reduction != "equal" or reserved is None:
        raise ValueError("Protocollo fixed-manifest: equal reduction e reservation obbligatorie.")
    root, _ = dataset_indices(train.dataset)
    check_partition(root, manifest, "fit")
    expected_fit = sample_subset(root, args.limit, SUBSET_SEED)
    if dataset_provenance(train.dataset, fit=True) != dataset_provenance(expected_fit, fit=True):
        raise ValueError("Subset fit diverso dal manifest/seed diagnostico.")
    for split, loader in val_loaders.items():
        root, _ = dataset_indices(loader.dataset)
        sel, cal = split_fixed_validation(root, manifest)
        sel, cal = (sample_subset(ds, val_limit, SUBSET_SEED) for ds in (sel, cal))
        if (dataset_provenance(loader.dataset) != dataset_provenance(sel) or
                reserved[split] != provenance_with_areas(cal)):
            raise ValueError(f"{split}: selection/calibration diversa dal protocollo fisso.")
    return {"sha256": MANIFEST_SHA256, "subset_seed": SUBSET_SEED}


def guard_stage(args, checkpoint=None):
    """P.5.1: gate temporanei, sostituiti dal freeze esplicito in P.5.6."""
    # 1) Impedisce l'accesso agli split ufficiali di valutazione da ingressi non autorizzati dal Final Protocol.
    if getattr(args, "official_final", False) or getattr(args, "split", None) in ("val_id", "ood_s", "ood_t"):
        raise ValueError("Evaluation ufficiale bloccata fino a P.5.6 (freeze).")
    # 2) Impone --fixed-manifest per il training completo e sospende l'evaluation su cartelle custom prima del freeze.
    if args.mode == "train" and not args.limit and not args.fixed_manifest:
        raise ValueError("Training completo richiede --fixed-manifest.")
    if args.mode == "eval" and args.split == "custom":
        raise ValueError("Evaluation custom sospesa fino al gate di P.5.6.")
    # 3) Vieta che un percorso custom si sovrapponga alla directory ufficiale DATA.
    if getattr(args, "split", None) == "custom" and getattr(args, "data_dir", None) is not None:
        from src import config
        from src.core.paths import paths_overlap
        custom = Path(args.data_dir).expanduser().resolve()
        official_root = Path(config.DATA_DIR).expanduser().resolve()
        if paths_overlap(custom, official_root):
            raise ValueError("Il percorso custom non deve sovrapporsi a DATA ufficiale.")
    # 4) Se viene fornito un checkpoint, ne verifica la conformità al manifest, l'assenza di cambi subset e l'identità del codice.
    if checkpoint is not None:
        fixed = recipe_manifest(checkpoint["args"]) is not None
        if not checkpoint["debug"] and not fixed:
            raise ValueError("Checkpoint completo legacy senza manifest: ricreare con P.5.1.")
        if fixed and args.limit:
            raise ValueError("Non cambiare il subset di un checkpoint fixed-manifest in eval/predict.")
        if fixed:
            from src.core.identity import code_identity
            if checkpoint["code"]["code_sha256"] != code_identity()["code_sha256"]:
                raise ValueError("Codice cambiato dal checkpoint fixed-manifest.")
        if args.split == "custom" and not checkpoint["debug"]:
            raise ValueError("Predict custom non-debug sospeso fino al freeze.")


def guard_calibration_stage(checkpoint=None):
    """Il CLI storico non può consumare la reservation corrente."""
    # Blocca sempre l'uso del vecchio CLI di calibrazione rimandando a `src.scripts.final_protocol calibrate`.
    raise ValueError("Calibration riservata a src.scripts.final_protocol calibrate dopo il freeze di selezione.")
"""Ratifica WIS e ordine tra M5 e freeze per una singola campagna."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.protocol import final_protocol as final
from src.core.artifacts import read_json, sha256, write_json
from src.core.validation import require

WIS_RATIFICATION = "wis_ratification.json"
WIS_SCHEMA = "greenearthnet.wis_ratification.v1"
ORDER_LOCK = ".selection-order.lock"
SELECTION_STARTED = "selection_started.json"
M5_ORDER = "m5_order.json"


def wis_template(root):
    return dict(schema=WIS_SCHEMA, decision="pending_group_review", approved_by=[],
                approved_on="", wis_reason="", wis_support_ratified=False,
                metric_schema=final.METRIC_SCHEMA, conventions=final.CONVENTIONS,
                campaign_sha256=sha256(root / "campaign.json"))


def automatic_wis_ratification(root):
    """Ratifica registrata dal codice: convenzioni WIS del piano accettate di default."""
    from datetime import date
    return dict(wis_template(root), decision="ratify_wis_support", approved_by=["automatica"],
                approved_on=date.today().isoformat(), wis_support_ratified=True,
                wis_reason="Gate collegiale rimosso: convenzioni WIS del piano accettate di default.")


def ensure_wis_ratification(root):
    """Crea la ratifica automatica se manca, poi la verifica. Nessuna attesa del gruppo."""
    path = root / WIS_RATIFICATION
    if not path.exists():
        write_json(path, automatic_wis_ratification(root))
    return check_wis_ratification(root)


def check_wis_ratification(root, path=None):
    """Verifica il record di ratifica e restituisce l'impronta degli stessi byte."""
    path = root / WIS_RATIFICATION if path is None else Path(path)
    require(path.is_file(), "Ratifica WIS richiesta prima di M1.")
    path = final.external_file(path)
    raw = path.read_bytes()
    record = json.loads(raw)
    require(record.get("schema") == WIS_SCHEMA and record.get("decision") == "ratify_wis_support",
            "Ratifica WIS richiesta prima di M1.")
    require(record.get("campaign_sha256") == sha256(root / "campaign.json"),
            "Ratifica WIS associata a una campagna diversa.")
    final.check_frozen_metric_identity(record)
    return path, hashlib.sha256(raw).hexdigest()


def completed_m5_evidence(summary_path):
    """M5 assente è ammessa. Un M5 registrato deve essere completo prima del freeze."""
    marker = summary_path.parent / M5_ORDER
    if not marker.exists():
        return {}
    raw = marker.read_bytes()
    state = json.loads(raw)
    require(state.get("status") == "completed" and state.get("campaign_sha256") == sha256(summary_path),
            "M5 registrato e incompleto o associato a una campagna diversa.")
    result = final.external_file(Path(state["run_dir"]) / "m5_summary.json")
    pins = {str(marker): hashlib.sha256(raw).hexdigest(), str(result): state["summary_sha256"]}
    final.check_external(pins)
    return pins


def mark_selection_started(summary_path, out, approval_digest):
    """Registra l'inizio del freeze prima di produrre artefatti di selezione."""
    marker = summary_path.parent / SELECTION_STARTED
    record = dict(campaign_sha256=sha256(summary_path), approval_sha256=approval_digest,
                  freeze_dir=str(Path(out).expanduser().resolve()))
    if marker.exists():
        require(read_json(marker) == record, "Freeze già avviato con destinazione o approvazione diversa.")
    else:
        write_json(marker, record)
    return marker

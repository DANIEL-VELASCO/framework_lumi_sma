from __future__ import annotations
from lumi.planning.nodes import NodeResult


DECISION_LABELS = {
    "APROBADO": "Credito aprobado",
    "APROBADO_CONDICIONAL": "Credito aprobado con condiciones",
    "PENDIENTE_DOCUMENTOS": "Solicitud en espera de documentos",
    "RECHAZADO": "Solicitud rechazada",
    "REVISION_MANUAL": "Caso derivado a revision humana",
}


class Executor:
    """Interprets FBT NodeResult and produces the final credit decision."""

    def execute(self, result: NodeResult, client_id: str) -> dict:
        decision_code = result.output.get("decision", "REVISION_MANUAL")
        label = DECISION_LABELS.get(decision_code, decision_code)

        return {
            "client_id": client_id,
            "decision": decision_code,
            "label": label,
            "confidence": round(result.success, 4),
            "details": result.output,
            "execution_log": result.log,
        }

from __future__ import annotations
from lumi.core.belief import BeliefBase
from lumi.planning.nodes import NodeResult


class Observer:
    """
    Senses execution results and updates the belief base with feedback.
    Simulates environment feedback after the FBT executes.
    """

    def __init__(self, belief_base: BeliefBase):
        self._bb = belief_base

    def observe(self, result: NodeResult, client_data: dict) -> dict:
        feedback = {}

        decision = result.output.get("decision", "")

        if decision == "PENDIENTE_DOCUMENTOS":
            self._bb.set_fact("documentacion_completa", False)
            feedback["documentacion_completa"] = False

        elif decision in ("APROBADO", "APROBADO_CONDICIONAL"):
            self._bb.set_fact("credito_otorgado", True)
            feedback["credito_otorgado"] = True

        elif decision == "RECHAZADO":
            self._bb.set_fact("credito_denegado", True)
            feedback["credito_denegado"] = True

        return feedback

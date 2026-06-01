from __future__ import annotations
from lumi.core.belief import BeliefBase
from lumi.core.desire import DesireSet


class Evaluator:
    """
    Initializes and updates the fuzzy Belief KB from raw client data.
    Also evaluates current utility against the desire set.
    """

    FIELD_MAP = {
        "ingreso_mensual": "Ingreso mensual del cliente en USD",
        "historial_crediticio": "Score de historial crediticio normalizado [0,1]",
        "ratio_deuda_ingreso": "Ratio deuda/ingreso [0,1]",
        "anos_empleo": "Años de empleo continuo",
        "monto_solicitado": "Monto del crédito solicitado en USD",
    }

    def __init__(self, belief_base: BeliefBase, desire_set: DesireSet):
        self._bb = belief_base
        self._ds = desire_set

    def process(self, client_data: dict) -> dict:
        updated = {}
        for field, descriptor in self.FIELD_MAP.items():
            if field in client_data:
                atom = self._bb.update_fuzzy(
                    name=field,
                    value=float(client_data[field]),
                    descriptor=descriptor,
                )
                updated[field] = atom.memberships

        if "documentacion_completa" in client_data:
            self._bb.set_fact("documentacion_completa", bool(client_data["documentacion_completa"]))

        utility = self._ds.utility(self._bb)
        desire_report = self._ds.report(self._bb)

        return {
            "beliefs": updated,
            "utility": utility,
            "desires": desire_report,
            "belief_summary": self._bb.summary(),
        }

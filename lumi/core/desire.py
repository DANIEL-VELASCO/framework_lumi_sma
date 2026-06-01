from __future__ import annotations
from dataclasses import dataclass
from lumi.core.belief import BeliefBase


@dataclass
class Desire:
    id: str
    name: str
    description: str
    weight: float

    def evaluate(self, beliefs: BeliefBase) -> float:
        raise NotImplementedError


class MinimizarRiesgo(Desire):
    def evaluate(self, beliefs: BeliefBase) -> float:
        riesgo_alto = beliefs.membership("ratio_deuda_ingreso", "alto")
        hist_malo = beliefs.membership("historial_crediticio", "malo")
        empleo_inestable = beliefs.membership("anos_empleo", "inestable") * 0.6
        riesgo = max(riesgo_alto, hist_malo, empleo_inestable)
        return round(1.0 - riesgo, 4)


class MaximizarAprobaciones(Desire):
    def evaluate(self, beliefs: BeliefBase) -> float:
        ingreso_ok = max(
            beliefs.membership("ingreso_mensual", "medio"),
            beliefs.membership("ingreso_mensual", "alto"),
        )
        hist_bueno = beliefs.membership("historial_crediticio", "bueno")
        return round(ingreso_ok * hist_bueno, 4)


class CumplirRegulaciones(Desire):
    def evaluate(self, beliefs: BeliefBase) -> float:
        return 1.0 if beliefs.get_fact("documentacion_completa") else 0.0


class DesireSet:
    def __init__(self, desires: list[Desire], threshold: float = 0.55):
        self.desires = desires
        self.threshold = threshold

    def utility(self, beliefs: BeliefBase) -> float:
        total_weight = sum(d.weight for d in self.desires)
        score = sum(d.evaluate(beliefs) * d.weight for d in self.desires)
        return round(score / total_weight, 4) if total_weight > 0 else 0.0

    def is_satisfied(self, beliefs: BeliefBase) -> bool:
        return self.utility(beliefs) >= self.threshold

    def report(self, beliefs: BeliefBase) -> dict:
        return {
            d.name: {"score": d.evaluate(beliefs), "weight": d.weight}
            for d in self.desires
        }

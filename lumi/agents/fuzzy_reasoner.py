from __future__ import annotations
from lumi.core.belief import BeliefBase
from lumi.core.fuzzy import aggregate_rule
import yaml


# Si el Reasoner recomienda pedir documentos pero ya están completos,
# escala automáticamente a esta recomendación según la utilidad del cliente.
_DOCS_UPGRADE = {
    "solicitar_documentos": "aprobar_condicional",
}


class FuzzyReasoner:
    """
    Applies modus-ponens fuzzy rules from config and returns
    firing strengths per recommendation.
    Post-processes the result considering non-fuzzy facts (e.g. documentacion_completa).
    """

    def __init__(self, rules_path: str, tnorm: str = "product"):
        with open(rules_path, "r") as f:
            config = yaml.safe_load(f)
        self._rules = config.get("rules", [])
        self._tnorm = config.get("t_norm", tnorm)

    def reason(self, beliefs: BeliefBase) -> dict:
        fired: dict[str, float] = {}

        for rule in self._rules:
            conditions = rule.get("if", {})
            then = rule.get("then", {})
            recomendacion = then.get("recomendacion", "unknown")

            strength = aggregate_rule(conditions, beliefs._fkb, self._tnorm)

            if strength > 0:
                fired[recomendacion] = max(fired.get(recomendacion, 0.0), strength)

        if not fired:
            base = {"recomendacion": "revisar_manualmente", "strength": 0.0, "all_fired": {}}
        else:
            best = max(fired, key=fired.get)
            base = {"recomendacion": best, "strength": fired[best], "all_fired": fired}

        docs_ok = beliefs.get_fact("documentacion_completa")
        rec = base["recomendacion"]

        # Escalar hacia arriba: docs completas → no hace falta pedirlas
        if docs_ok and rec in _DOCS_UPGRADE:
            upgraded = _DOCS_UPGRADE[rec]
            base["recomendacion"] = upgraded
            base["upgrade_reason"] = (
                f"Documentación ya completa → escalado de '{rec}' a '{upgraded}'"
            )

        # Escalar hacia abajo: aprobar directo pero docs incompletas → pedir primero
        elif not docs_ok and rec == "aprobar":
            base["recomendacion"] = "solicitar_documentos"
            base["upgrade_reason"] = (
                "Perfil elegible para aprobación pero documentación incompleta → solicitar documentos primero"
            )

        return base

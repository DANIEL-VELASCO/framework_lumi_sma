from __future__ import annotations
from dataclasses import dataclass, field
from lumi.core.fuzzy import FuzzyKnowledgeBase


@dataclass
class BeliefAtom:
    name: str
    value: float
    memberships: dict[str, float]
    descriptor: str = ""
    witness: str = ""


class BeliefBase:
    """
    Wraps FuzzyKnowledgeBase exposing named BeliefAtoms.
    Also tracks non-fuzzy boolean facts (e.g. documentacion_completa).
    """

    def __init__(self, fuzzy_kb: FuzzyKnowledgeBase):
        self._fkb = fuzzy_kb
        self._facts: dict[str, bool] = {}

    def update_fuzzy(self, name: str, value: float, descriptor: str = "", witness: str = "") -> BeliefAtom:
        memberships = self._fkb.update(name, value, descriptor)
        return BeliefAtom(name=name, value=value, memberships=memberships,
                          descriptor=descriptor, witness=witness)

    def set_fact(self, name: str, value: bool) -> None:
        self._facts[name] = value

    def get_fact(self, name: str) -> bool:
        return self._facts.get(name, False)

    def membership(self, name: str, label: str) -> float:
        return self._fkb.membership(name, label)

    def snapshot(self) -> dict:
        fuzzy = self._fkb.snapshot()
        return {"fuzzy": fuzzy, "facts": self._facts.copy()}

    def summary(self) -> str:
        lines = []
        for name, atom in self._fkb.snapshot().items():
            top = max(atom["memberships"], key=atom["memberships"].get)
            lines.append(f"  {name}: {atom['value']} → {top} ({atom['memberships']})")
        for k, v in self._facts.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)

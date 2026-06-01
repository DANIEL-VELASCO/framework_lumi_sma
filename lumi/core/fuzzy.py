from __future__ import annotations
import numpy as np
from typing import Callable


def trapezoid(a: float, b: float, c: float, d: float) -> Callable[[float], float]:
    """Trapezoidal membership function defined by [a, b, c, d]."""
    def mf(x: float) -> float:
        if x < a or x > d:
            return 0.0
        if b <= x <= c:
            return 1.0
        if a <= x < b:
            return 1.0 if b == a else (x - a) / (b - a)
        return 1.0 if d == c else (d - x) / (d - c)
    return mf


def triangle(a: float, b: float, c: float) -> Callable[[float], float]:
    return trapezoid(a, b, b, c)


# T-norms
def t_min(a: float, b: float) -> float:
    return min(a, b)


def t_product(a: float, b: float) -> float:
    return a * b


# T-conorms
def s_max(a: float, b: float) -> float:
    return max(a, b)


def s_probabilistic(a: float, b: float) -> float:
    return a + b - a * b


TNORMS = {"min": t_min, "product": t_product}
TCONORMS = {"max": s_max, "probabilistic": s_probabilistic}


class LinguisticVariable:
    """Maps a crisp value to fuzzy membership degrees across linguistic categories."""

    def __init__(self, name: str, categories: dict[str, list[float]]):
        self.name = name
        self._mfs: dict[str, Callable[[float], float]] = {}
        for label, params in categories.items():
            if len(params) == 4:
                self._mfs[label] = trapezoid(*params)
            elif len(params) == 3:
                self._mfs[label] = triangle(*params)
            else:
                raise ValueError(f"Invalid membership params for {label}: {params}")

    def fuzzify(self, value: float) -> dict[str, float]:
        return {label: round(mf(value), 4) for label, mf in self._mfs.items()}

    @property
    def labels(self) -> list[str]:
        return list(self._mfs.keys())


class FuzzyKnowledgeBase:
    """
    Holds all linguistic variables and evaluates fuzzy atoms.
    Each atom: {'value': float, 'memberships': {label: degree}}
    """

    def __init__(self, variables: dict[str, LinguisticVariable]):
        self._variables = variables
        self._state: dict[str, dict] = {}

    def update(self, name: str, value: float, descriptor: str = "") -> dict[str, float]:
        if name not in self._variables:
            raise KeyError(f"Unknown variable '{name}'")
        memberships = self._variables[name].fuzzify(value)
        self._state[name] = {
            "value": value,
            "memberships": memberships,
            "descriptor": descriptor,
        }
        return memberships

    def get(self, name: str) -> dict | None:
        return self._state.get(name)

    def membership(self, name: str, label: str) -> float:
        atom = self._state.get(name)
        if atom is None:
            return 0.0
        return atom["memberships"].get(label, 0.0)

    def snapshot(self) -> dict:
        return {k: v.copy() for k, v in self._state.items()}


def aggregate_rule(
    conditions: dict[str, tuple[str, str]],
    kb: FuzzyKnowledgeBase,
    tnorm: str = "product",
) -> float:
    """
    Evaluate a conjunction of fuzzy conditions using the chosen t-norm.
    conditions: {variable_name: label}
    Returns the firing strength of the rule.
    """
    fn = TNORMS.get(tnorm, t_product)
    degrees = [kb.membership(var, label) for var, label in conditions.items()]
    if not degrees:
        return 0.0
    result = degrees[0]
    for d in degrees[1:]:
        result = fn(result, d)
    return round(result, 4)

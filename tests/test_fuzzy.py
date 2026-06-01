import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from lumi.core.fuzzy import trapezoid, LinguisticVariable, FuzzyKnowledgeBase, aggregate_rule


def test_trapezoid_center():
    mf = trapezoid(0, 10, 20, 30)
    assert mf(15) == 1.0


def test_trapezoid_left_slope():
    mf = trapezoid(0, 10, 20, 30)
    assert mf(5) == pytest.approx(0.5)


def test_trapezoid_outside():
    mf = trapezoid(0, 10, 20, 30)
    assert mf(-5) == 0.0
    assert mf(35) == 0.0


def test_linguistic_variable_fuzzify():
    var = LinguisticVariable("ingreso", {
        "bajo":  [0, 0, 1500, 2500],
        "medio": [1500, 2500, 4000, 5500],
        "alto":  [4000, 5500, 99999, 99999],
    })
    result = var.fuzzify(3000)
    assert "bajo" in result
    assert "medio" in result
    assert result["medio"] > 0


def test_knowledge_base_update():
    var = LinguisticVariable("ingreso", {"bajo": [0, 0, 1500, 2500], "alto": [4000, 5500, 99999, 99999]})
    kb = FuzzyKnowledgeBase({"ingreso": var})
    kb.update("ingreso", 600)
    assert kb.membership("ingreso", "bajo") > 0
    assert kb.membership("ingreso", "alto") == 0.0


def test_aggregate_rule_product():
    var_a = LinguisticVariable("a", {"high": [0.7, 0.85, 1.0, 1.0]})
    var_b = LinguisticVariable("b", {"medium": [0.3, 0.5, 0.7, 0.85]})
    kb = FuzzyKnowledgeBase({"a": var_a, "b": var_b})
    kb.update("a", 0.9)
    kb.update("b", 0.6)
    strength = aggregate_rule({"a": "high", "b": "medium"}, kb, tnorm="product")
    assert 0 < strength <= 1

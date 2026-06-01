import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from lumi.core.fuzzy import LinguisticVariable, FuzzyKnowledgeBase
from lumi.core.belief import BeliefBase
from lumi.core.desire import DesireSet, MinimizarRiesgo, MaximizarAprobaciones, CumplirRegulaciones
from lumi.core.intention import Intention, IntentionStatus
from lumi.agents.oracle_auditor import OracleAuditor
from lumi.agents.crafter import Crafter
from lumi.agents.crafter_auditor import CrafterAuditor


@pytest.fixture
def belief_base():
    variables = {
        "ingreso_mensual": LinguisticVariable("ingreso_mensual", {
            "bajo": [0, 0, 1500, 2500], "medio": [1500, 2500, 4000, 5500], "alto": [4000, 5500, 99999, 99999]
        }),
        "historial_crediticio": LinguisticVariable("historial_crediticio", {
            "malo": [0.0, 0.0, 0.3, 0.5], "regular": [0.3, 0.5, 0.7, 0.85], "bueno": [0.7, 0.85, 1.0, 1.0]
        }),
        "ratio_deuda_ingreso": LinguisticVariable("ratio_deuda_ingreso", {
            "bajo": [0.0, 0.0, 0.2, 0.35], "moderado": [0.2, 0.35, 0.5, 0.65], "alto": [0.5, 0.65, 1.0, 1.0]
        }),
    }
    kb = FuzzyKnowledgeBase(variables)
    bb = BeliefBase(kb)
    bb.update_fuzzy("ingreso_mensual", 4500)
    bb.update_fuzzy("historial_crediticio", 0.9)
    bb.update_fuzzy("ratio_deuda_ingreso", 0.1)
    bb.set_fact("documentacion_completa", True)
    return bb


def test_desire_utility(belief_base):
    desires = [
        MinimizarRiesgo(id="D1", name="d1", description="", weight=0.5),
        MaximizarAprobaciones(id="D2", name="d2", description="", weight=0.35),
        CumplirRegulaciones(id="D3", name="d3", description="", weight=0.15),
    ]
    ds = DesireSet(desires, threshold=0.55)
    utility = ds.utility(belief_base)
    assert utility > 0.5


def test_oracle_auditor_valid():
    auditor = OracleAuditor()
    intention = Intention(
        id="I1", name="aprobar",
        rationale="El cliente tiene excelente perfil crediticio",
        steps=["verificar_historial", "calcular_monto", "generar_contrato"],
        expected_outcome="Crédito aprobado con monto completo",
    )
    valid, errors = auditor.validate(intention)
    assert valid
    assert errors == []


def test_oracle_auditor_invalid_intention():
    auditor = OracleAuditor()
    intention = Intention(
        id="I1", name="inventado",
        rationale="algo",
        steps=["paso1", "paso2"],
        expected_outcome="algo",
    )
    valid, errors = auditor.validate(intention)
    assert not valid
    assert any("Invalid intention" in e for e in errors)


def test_crafter_and_auditor(belief_base):
    intention = Intention(
        id="I1", name="aprobar",
        rationale="buen perfil",
        steps=["verificar", "aprobar"],
        expected_outcome="aprobado",
    )
    crafter = Crafter()
    fbt = crafter.build(intention, belief_base)

    auditor = CrafterAuditor()
    valid, errors = auditor.validate(fbt)
    assert valid, errors

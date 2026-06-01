"""
Demo paso a paso del framework LUMI para un cliente.
Cada agente se activa de forma visible con pausa entre pasos.
"""
from __future__ import annotations
import sys
import json
import yaml
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, str(Path(__file__).parent.parent))

from lumi.core.fuzzy import LinguisticVariable, FuzzyKnowledgeBase
from lumi.core.belief import BeliefBase
from lumi.core.desire import DesireSet, MinimizarRiesgo, MaximizarAprobaciones, CumplirRegulaciones
from lumi.agents.evaluator import Evaluator
from lumi.agents.fuzzy_reasoner import FuzzyReasoner
from lumi.agents.oracle import Oracle
from lumi.agents.oracle_auditor import OracleAuditor
from lumi.agents.crafter import Crafter
from lumi.agents.crafter_auditor import CrafterAuditor
from lumi.agents.sentinel import Sentinel
from lumi.agents.executor import Executor
from lumi.agents.observer import Observer
from tools.credit_scorer import compute_credit_score
from tools.risk_calculator import compute_debt_ratio
from tools.document_checker import check_documentation

CONFIG_DIR = Path(__file__).parent.parent / "config"

SEP  = "=" * 65
SEP2 = "-" * 65

PERFILES = {
    "1": {
        "nombre": "Maria García — Perfil excelente",
        "data": {
            "credit_amount": 5500, "duration": 24, "credit_history": 1.0,
            "employment": 7, "installment_commitment": 2, "savings": 2000,
            "id_verificado": True, "comprobante_ingresos": True, "referencias": True,
        }
    },
    "2": {
        "nombre": "Carlos López — Perfil medio, docs incompletos",
        "data": {
            "credit_amount": 2800, "duration": 12, "credit_history": 0.6,
            "employment": 3, "installment_commitment": 4, "savings": 500,
            "id_verificado": True, "comprobante_ingresos": True, "referencias": False,
        }
    },
    "3": {
        "nombre": "Pedro Ruiz — Alto riesgo",
        "data": {
            "credit_amount": 1200, "duration": 36, "credit_history": 0.1,
            "employment": 0, "installment_commitment": 5, "savings": 100,
            "id_verificado": True, "comprobante_ingresos": False, "referencias": False,
        }
    },
}


def pausa(msg: str = ""):
    txt = f"  [ {msg} — presiona ENTER para continuar ]" if msg else "  [ Presiona ENTER para continuar ]"
    input(f"\n{txt}\n")


def titulo(texto: str, nivel: int = 1):
    sep = SEP if nivel == 1 else SEP2
    print(f"\n{sep}")
    print(f"  {texto}")
    print(sep)


def seleccionar_cliente() -> dict:
    print(f"\n{SEP}")
    print("  LUMI Credit Agent — Demo Paso a Paso")
    print(SEP)
    print("\n  Selecciona un perfil de cliente:\n")
    for k, v in PERFILES.items():
        print(f"    [{k}] {v['nombre']}")
    print()
    while True:
        opcion = input("  Tu elección (1/2/3): ").strip()
        if opcion in PERFILES:
            return PERFILES[opcion]
        print("  Opción inválida, intenta de nuevo.")


def preparar_cliente(raw: dict) -> dict:
    income = float(raw.get("credit_amount", 1000))
    credit_score = compute_credit_score(raw)
    debt_ratio = compute_debt_ratio(income, income * float(raw.get("installment_commitment", 3)) / 100.0)
    return {
        "ingreso_mensual": income,
        "historial_crediticio": credit_score,
        "ratio_deuda_ingreso": debt_ratio,
        "anos_empleo": float(raw.get("employment", 1)),
        "monto_solicitado": income,
        "documentacion_completa": check_documentation(raw),
    }


def run():
    perfil = seleccionar_cliente()
    nombre = perfil["nombre"]
    raw = perfil["data"]

    # ── PASO 0: Presentación del cliente ──────────────────────────────
    titulo(f"PASO 0 — Cliente seleccionado")
    print(f"\n  Nombre  : {nombre}")
    print(f"  Datos raw del dataset:")
    for k, v in raw.items():
        print(f"    {k:30}: {v}")
    pausa("PASO 1 — Inicializar sistema")

    # ── Setup ──────────────────────────────────────────────────────────
    with open(CONFIG_DIR / "fuzzy_rules.yaml") as f:
        config = yaml.safe_load(f)
    variables = {n: LinguisticVariable(n, cats) for n, cats in config["membership_functions"].items()}
    fkb = FuzzyKnowledgeBase(variables)
    belief_base = BeliefBase(fkb)
    desires = [
        MinimizarRiesgo(id="D1", name="minimizar_riesgo", description="", weight=0.5),
        MaximizarAprobaciones(id="D2", name="maximizar_aprobaciones", description="", weight=0.35),
        CumplirRegulaciones(id="D3", name="cumplir_regulaciones", description="", weight=0.15),
    ]
    desire_set = DesireSet(desires, threshold=0.55)

    # ── PASO 1: Evaluator ──────────────────────────────────────────────
    titulo("PASO 1 — EVALUATOR: Fuzzificación de creencias")
    print("\n  El Evaluator toma los datos crudos y los convierte en")
    print("  grados de membresía difusa por variable.\n")

    client = preparar_cliente(raw)
    evaluator = Evaluator(belief_base, desire_set)
    eval_result = evaluator.process(client)

    print(f"  {'Variable':<30} {'Valor':>8}   Membresías difusas")
    print(f"  {SEP2}")
    for var, memberships in eval_result["beliefs"].items():
        valor = client[var]
        top = max(memberships, key=memberships.get)
        mem_str = "  ".join([f"{k}={v:.2f}" for k, v in memberships.items()])
        print(f"  {var:<30} {valor:>8.2f}   {mem_str}  → [{top}]")

    print(f"\n  Documentación completa: {client['documentacion_completa']}")
    print(f"\n  Utilidad actual vs deseos: {eval_result['utility']:.3f}  (umbral: 0.55)")
    print(f"\n  Desglose de deseos:")
    for d, info in eval_result["desires"].items():
        barra = "█" * int(info['score'] * 20)
        print(f"    {d:<35} {info['score']:.3f}  |{barra:<20}|")

    pausa("PASO 2 — Fuzzy Reasoner")

    # ── PASO 2: Fuzzy Reasoner ─────────────────────────────────────────
    titulo("PASO 2 — FUZZY REASONER: Disparo de reglas difusas")
    print("\n  El Fuzzy Reasoner evalúa las reglas del knowledge base.")
    print("  Cada regla se activa con una fuerza según la t-norma (producto).\n")

    reasoner = FuzzyReasoner(str(CONFIG_DIR / "fuzzy_rules.yaml"))

    # Mostrar reglas manualmente
    rules = config.get("rules", [])
    from lumi.core.fuzzy import aggregate_rule
    print(f"  {'Regla':<6} {'Condiciones':<45} {'Recomendación':<25} {'Fuerza':>6}")
    print(f"  {SEP2}")
    for rule in rules:
        conds = rule.get("if", {})
        then = rule.get("then", {})
        strength = aggregate_rule(conds, belief_base._fkb, "product")
        cond_str = ", ".join([f"{k}={v}" for k, v in conds.items()])
        if len(cond_str) > 42:
            cond_str = cond_str[:39] + "..."
        fired = "*** ACTIVADA ***" if strength > 0 else ""
        print(f"  {rule['id']:<6} {cond_str:<45} {then.get('recomendacion',''):<25} {strength:>6.3f}  {fired}")

    fuzzy_result = reasoner.reason(belief_base)
    print(f"\n  Recomendación ganadora : {fuzzy_result['recomendacion']}")
    print(f"  Fuerza de activación   : {fuzzy_result['strength']:.3f}")

    pausa("PASO 3 — Oracle LLM")

    # ── PASO 3: Oracle ─────────────────────────────────────────────────
    titulo("PASO 3 — ORACLE (LLM Llama 3): Generación de intención")
    print("\n  El Oracle recibe el estado difuso y la recomendación del")
    print("  Fuzzy Reasoner, y genera un plan de alto nivel usando el LLM.\n")
    print("  Enviando al LLM... (Groq / Llama 3)\n")

    oracle = Oracle()
    intention = oracle.generate_plan(
        belief_summary=eval_result["belief_summary"],
        fuzzy_result=fuzzy_result,
        utility=eval_result["utility"],
    )

    print(f"  Intención generada : {intention.name}")
    print(f"  Justificación      : {intention.rationale}")
    print(f"\n  Pasos del plan:")
    for i, step in enumerate(intention.steps, 1):
        print(f"    {i}. {step}")
    print(f"\n  Resultado esperado : {intention.expected_outcome}")

    pausa("PASO 4 — Oracle Auditor")

    # ── PASO 4: Oracle Auditor ─────────────────────────────────────────
    titulo("PASO 4 — ORACLE AUDITOR: Validación del plan")
    print("\n  El Auditor verifica que la intención cumpla con las")
    print("  restricciones del sistema (nombre válido, pasos mínimos, etc.)\n")

    auditor = OracleAuditor()
    valid, errors = auditor.validate(intention)

    if valid:
        print("  ✓ Plan APROBADO por el Auditor")
    else:
        print("  ✗ Plan RECHAZADO:")
        for e in errors:
            print(f"    - {e}")

    pausa("PASO 5 — Crafter: Fuzzy Behavior Tree")

    # ── PASO 5: Crafter ────────────────────────────────────────────────
    titulo("PASO 5 — CRAFTER: Construcción del Fuzzy Behavior Tree")
    print("\n  El Crafter convierte la intención en un árbol de ejecución")
    print("  (FBT) con nodos difusos: Sequence, Selector, Condition, Action.\n")

    crafter = Crafter()
    fbt = crafter.build(intention, belief_base)

    def print_tree(node, prefix="  ", is_last=True):
        connector = "└─" if is_last else "├─"
        tipo = type(node).__name__.replace("Node", "")
        print(f"  {prefix}{connector} [{tipo}] {node.name}")
        children = node.children
        for i, child in enumerate(children):
            extension = "   " if is_last else "│  "
            print_tree(child, prefix + extension, i == len(children) - 1)

    print_tree(fbt.root)

    crafter_auditor = CrafterAuditor()
    fbt_valid, fbt_errors = crafter_auditor.validate(fbt)
    print(f"\n  ✓ FBT validado por Crafter Auditor" if fbt_valid else f"\n  ✗ FBT inválido: {fbt_errors}")

    pausa("PASO 6 — Ejecución del FBT")

    # ── PASO 6: Sentinel + Executor ────────────────────────────────────
    titulo("PASO 6 — SENTINEL + EXECUTOR: Ejecución del FBT")
    print("\n  El Sentinel recorre el árbol nodo a nodo y agrega los")
    print("  resultados difusos. El Executor interpreta la decisión final.\n")

    sentinel = Sentinel(success_threshold=0.4)
    exec_result, needs_replan = sentinel.run(fbt, client.copy())

    print(f"  Log de ejecución:")
    print(f"    {exec_result.log}")
    print(f"\n  Éxito difuso del árbol : {exec_result.success:.3f}")
    print(f"  Necesita replanificar  : {needs_replan}")

    executor = Executor()
    decision = executor.execute(exec_result, "CLIENTE_DEMO")

    pausa("PASO 7 — Observer y decisión final")

    # ── PASO 7: Observer + Resultado ───────────────────────────────────
    titulo("PASO 7 — OBSERVER: Actualización de creencias + Resultado Final")
    print("\n  El Observer actualiza el Knowledge Base con el feedback")
    print("  de la ejecución (hechos booleanos).\n")

    observer = Observer(belief_base)
    feedback = observer.observe(exec_result, client)
    if feedback:
        for k, v in feedback.items():
            print(f"  KB actualizado → {k} = {v}")
    else:
        print("  Sin cambios adicionales en el KB.")

    titulo("RESULTADO FINAL DEL CICLO LUMI", nivel=1)
    print()
    decision_icons = {
        "APROBADO": "✓",
        "APROBADO_CONDICIONAL": "~",
        "PENDIENTE_DOCUMENTOS": "?",
        "RECHAZADO": "✗",
        "REVISION_MANUAL": "!",
    }
    icon = decision_icons.get(decision["decision"], "·")
    print(f"  [{icon}] DECISIÓN    : {decision['decision']}")
    print(f"      Descripción : {decision['label']}")
    print(f"      Confianza   : {decision['confidence']:.3f}")
    print(f"      Intención   : {intention.name}")
    print(f"      Utilidad    : {eval_result['utility']:.3f}")
    if decision["details"]:
        for k, v in decision["details"].items():
            if k != "decision":
                print(f"      {k:<15}: {v}")
    print(f"\n{SEP}\n")


if __name__ == "__main__":
    run()

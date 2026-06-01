from __future__ import annotations
import yaml
from pathlib import Path

from lumi.core.fuzzy import LinguisticVariable, FuzzyKnowledgeBase
from lumi.core.belief import BeliefBase
from lumi.core.desire import DesireSet, MinimizarRiesgo, MaximizarAprobaciones, CumplirRegulaciones
from lumi.core.intention import Intention, IntentionStatus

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


CONFIG_DIR = Path(__file__).parent.parent.parent / "config"


class Orchestrator:
    """
    Central coordinator of the LUMI reasoning cycle.
    Implements the full pipeline: Evaluate → Reason → Plan → Audit → Craft → Execute → Observe
    """

    def __init__(self, max_replan: int = 3):
        self._max_replan = max_replan
        self._setup()

    def _setup(self):
        rules_path = CONFIG_DIR / "fuzzy_rules.yaml"
        with open(rules_path) as f:
            config = yaml.safe_load(f)

        variables = {}
        for var_name, categories in config["membership_functions"].items():
            variables[var_name] = LinguisticVariable(var_name, categories)

        fkb = FuzzyKnowledgeBase(variables)
        self._belief_base = BeliefBase(fkb)

        desires = [
            MinimizarRiesgo(id="D1", name="minimizar_riesgo_crediticio",
                            description="Minimizar riesgo", weight=0.5),
            MaximizarAprobaciones(id="D2", name="maximizar_aprobaciones_validas",
                                  description="Maximizar aprobaciones", weight=0.35),
            CumplirRegulaciones(id="D3", name="cumplir_regulaciones",
                                description="Regulaciones", weight=0.15),
        ]
        self._desire_set = DesireSet(desires, threshold=0.55)

        agent_cfg = yaml.safe_load((CONFIG_DIR / "agent_config.yaml").read_text())
        llm_cfg = agent_cfg.get("llm", {})

        self._evaluator = Evaluator(self._belief_base, self._desire_set)
        self._reasoner = FuzzyReasoner(str(rules_path))
        self._oracle = Oracle(
            model=llm_cfg.get("model", "claude-haiku-4-5-20251001"),
            max_tokens=llm_cfg.get("max_tokens", 1024),
        )
        self._oracle_auditor = OracleAuditor()
        self._crafter = Crafter()
        self._crafter_auditor = CrafterAuditor()
        self._sentinel = Sentinel(success_threshold=0.4)
        self._executor = Executor()
        self._observer = Observer(self._belief_base)

    def _prepare_client(self, raw: dict) -> dict:
        """Normalize raw German Credit Dataset row into LUMI belief variables."""
        # credit_amount es el monto solicitado, NO el ingreso
        loan_amount = float(raw.get("credit_amount", 1000))
        # Ingreso estimado: monto / duración * factor de capacidad de pago
        duration = max(float(raw.get("duration", 12)), 1)
        installment_pct = float(raw.get("installment_commitment", 3))
        estimated_income = (loan_amount / duration) * (100.0 / max(installment_pct, 1))

        credit_score = compute_credit_score(raw)
        debt_ratio = compute_debt_ratio(
            monthly_income=estimated_income,
            existing_debt_monthly=estimated_income * installment_pct / 100.0,
        )
        years_employed = float(raw.get("employment", 1))
        docs_complete = check_documentation(raw)

        return {
            "ingreso_mensual": round(estimated_income, 2),
            "historial_crediticio": credit_score,
            "ratio_deuda_ingreso": debt_ratio,
            "anos_empleo": years_employed,
            "monto_solicitado": loan_amount,
            "documentacion_completa": docs_complete,
        }

    def run(self, raw_client_data: dict, client_id: str = "CLIENT_001") -> dict:
        logs = []

        # 1. Prepare beliefs
        client = self._prepare_client(raw_client_data)

        # 2. Evaluator
        eval_result = self._evaluator.process(client)
        logs.append(f"[EVALUATOR] utility={eval_result['utility']}")
        logs.append(f"[EVALUATOR] beliefs:\n{eval_result['belief_summary']}")

        # 3. Fuzzy Reasoner
        fuzzy_result = self._reasoner.reason(self._belief_base)
        logs.append(f"[FUZZY_REASONER] recommendation={fuzzy_result['recomendacion']} strength={fuzzy_result['strength']}")

        # 4-5. Oracle + Auditor (with replanning)
        intention = None
        for attempt in range(1, self._max_replan + 1):
            intention = self._oracle.generate_plan(
                belief_summary=eval_result["belief_summary"],
                fuzzy_result=fuzzy_result,
                utility=eval_result["utility"],
            )
            valid, errors = self._oracle_auditor.validate(intention)
            logs.append(f"[ORACLE attempt={attempt}] intention={intention.name} valid={valid}")
            if valid:
                break
            logs.append(f"[ORACLE_AUDITOR] errors: {errors}")

        intention.status = IntentionStatus.IN_PROGRESS

        # 6-7. Crafter + Auditor
        fbt = self._crafter.build(intention, self._belief_base)
        fbt_valid, fbt_errors = self._crafter_auditor.validate(fbt)
        logs.append(f"[CRAFTER_AUDITOR] fbt_valid={fbt_valid}")
        if not fbt_valid:
            logs.append(f"[CRAFTER_AUDITOR] errors: {fbt_errors}")

        # 8. Sentinel + Execute
        context = client.copy()
        exec_result, needs_replan = self._sentinel.run(fbt, context)
        logs.append(f"[SENTINEL] success={exec_result.success:.3f} needs_replan={needs_replan}")

        # 9. Executor
        final_decision = self._executor.execute(exec_result, client_id)

        # 10. Observer updates beliefs
        feedback = self._observer.observe(exec_result, client)
        logs.append(f"[OBSERVER] feedback={feedback}")

        intention.status = IntentionStatus.SUCCEEDED if exec_result.success >= 0.4 else IntentionStatus.FAILED
        intention.result = final_decision

        return {
            "client_id": client_id,
            "decision": final_decision["decision"],
            "label": final_decision["label"],
            "confidence": final_decision["confidence"],
            "details": final_decision["details"],
            "intention": intention.name,
            "utility": eval_result["utility"],
            "fuzzy_recommendation": fuzzy_result["recomendacion"],
            "logs": logs,
        }

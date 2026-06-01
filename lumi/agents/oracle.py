from __future__ import annotations
import json
from groq import Groq
from lumi.core.intention import Intention


SYSTEM_PROMPT = """Eres el agente Oracle dentro del framework LUMI (Logical Uncertainty Modeling for Intelligent Agents) aplicado a evaluación crediticia bancaria.

Tu rol es analizar el estado difuso de creencias de un cliente y generar un plan de evaluación crediticia detallado y accionable.

IMPORTANTE: Responde SIEMPRE en español. Todos los textos del JSON deben estar en español.

Debes responder ÚNICAMENTE con un objeto JSON válido con esta estructura exacta:
{
  "id": "I1",
  "intention": "<una de las intenciones disponibles>",
  "rationale": "<explicación de 2-3 oraciones referenciando los valores difusos y sus categorías lingüísticas>",
  "steps": ["<paso 1>", "<paso 2>", "<paso 3>", "<paso 4>"],
  "risk_assessment": "<descripción del nivel de riesgo: bajo/moderado/alto con justificación>",
  "conditions": ["<condición 1 si aplica>", "<condición 2 si aplica>"],
  "expected_outcome": "<resultado esperado específico con detalles>"
}

Intenciones disponibles:
- aprobar: Aprobar el monto completo — usar cuando utilidad > 0.7 e ingresos altos + buen historial
- aprobar_condicional: Aprobar con condiciones — usar cuando utilidad 0.45-0.7 o riesgo moderado
- solicitar_documentos: Solicitar documentación adicional — usar cuando docs incompletas o alta incertidumbre
- rechazar: Rechazar la solicitud — usar cuando utilidad < 0.3 o riesgo alto (mal historial + deuda alta)
- revisar_manualmente: Escalar a analista humano — usar cuando hay señales contradictorias

REGLAS IMPORTANTES:
- Genera siempre entre 3 y 5 pasos concretos y específicos. Nunca menos de 3.
- Los pasos deben ser procedimientos bancarios accionables en español (ej: "Verificar documentos de ingresos", "Consultar buró de crédito")
- Referencia valores difusos específicos en la justificación (ej: "ingreso clasificado como ALTO con grado 0.85")
- La lista de condiciones puede ser [] si no aplican condiciones
- El risk_assessment debe mencionar las variables específicas que determinan el nivel de riesgo"""


class Oracle:
    """LLM-assisted high-level planner usando Groq (Llama 3.3). Genera una Intention por cliente."""

    def __init__(self, model: str = "llama-3.3-70b-versatile", max_tokens: int = 1024):
        self._client = Groq()
        self._model = model
        self._max_tokens = max_tokens

    def generate_plan(self, belief_summary: str, fuzzy_result: dict, utility: float) -> Intention:
        user_content = f"""
## Client Fuzzy Belief State (fuzzified variables with membership degrees):
{belief_summary}

## Fuzzy Reasoner Output:
- Top recommendation: {fuzzy_result['recomendacion']} (activation strength: {fuzzy_result['strength']:.3f})
- All fired rules with strengths: {json.dumps(fuzzy_result['all_fired'], indent=2)}

## Utility Score: {utility:.3f} (satisfaction threshold: 0.55)
- Score ABOVE threshold means desires are sufficiently satisfied
- Score BELOW threshold means the agent's goals are not met

Analyze the fuzzy belief state carefully and generate a detailed credit evaluation plan.
Pay attention to the linguistic categories (bajo/medio/alto, malo/regular/bueno) and their membership degrees.
"""
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=0.3,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

        raw = response.choices[0].message.content.strip()

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        data = json.loads(raw)
        return Intention.from_dict(data)

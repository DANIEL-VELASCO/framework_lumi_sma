"""
LUMI Credit Agent — Streamlit App para presentación en clase.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import yaml
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from lumi.core.fuzzy import LinguisticVariable, FuzzyKnowledgeBase, aggregate_rule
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

DECISION_COLOR = {
    "APROBADO": "success",
    "APROBADO_CONDICIONAL": "warning",
    "PENDIENTE_DOCUMENTOS": "warning",
    "RECHAZADO": "error",
    "REVISION_MANUAL": "warning",
}
DECISION_ICON = {
    "APROBADO": "✅",
    "APROBADO_CONDICIONAL": "⚠️",
    "PENDIENTE_DOCUMENTOS": "📋",
    "RECHAZADO": "❌",
    "REVISION_MANUAL": "👤",
}


# ── Cache solo el YAML (no el BeliefBase — es stateful) ───────────────────────
@st.cache_data
def load_config():
    with open(CONFIG_DIR / "fuzzy_rules.yaml") as f:
        return yaml.safe_load(f)


def build_system():
    # BeliefBase es stateful → siempre fresco por run
    config = load_config()
    variables = {n: LinguisticVariable(n, cats) for n, cats in config["membership_functions"].items()}
    fkb = FuzzyKnowledgeBase(variables)
    belief_base = BeliefBase(fkb)
    desires = [
        MinimizarRiesgo(id="D1", name="minimizar_riesgo", description="", weight=0.5),
        MaximizarAprobaciones(id="D2", name="maximizar_aprobaciones", description="", weight=0.35),
        CumplirRegulaciones(id="D3", name="cumplir_regulaciones", description="", weight=0.15),
    ]
    desire_set = DesireSet(desires, threshold=0.55)
    return belief_base, desire_set, config


# ── Gráfico de funciones de membresía ─────────────────────────────────────────
def plot_membership(var_name: str, value: float, var: LinguisticVariable):
    COLORS = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
    x_ranges = {
        "ingreso_mensual":       (0, 8000),
        "historial_crediticio":  (0, 1),
        "ratio_deuda_ingreso":   (0, 1),
        "anos_empleo":           (0, 15),
        "monto_solicitado":      (0, 15000),
    }
    x_min, x_max = x_ranges.get(var_name, (0, 1))
    xs = np.linspace(x_min, x_max, 500)

    fig, ax = plt.subplots(figsize=(6, 2.5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    patches = []
    for i, (label, mf) in enumerate(var._mfs.items()):
        ys = [mf(x) for x in xs]
        color = COLORS[i % len(COLORS)]
        ax.plot(xs, ys, color=color, linewidth=2)
        ax.fill_between(xs, ys, alpha=0.15, color=color)
        patches.append(mpatches.Patch(color=color, label=label))

    ax.axvline(x=value, color="white", linewidth=2, linestyle="--", alpha=0.9, label=f"valor={value:.2f}")
    ax.set_ylim(0, 1.1)
    ax.set_xlim(x_min, x_max)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.legend(handles=patches + [plt.Line2D([0], [0], color="white", linestyle="--", label=f"valor={value:.2f}")],
              facecolor="#1a1a2e", labelcolor="white", fontsize=8, loc="upper right")
    ax.set_title(var_name, color="white", fontsize=10)
    plt.tight_layout()
    return fig


# ── App principal ──────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="LUMI Credit Agent",
        page_icon="🏦",
        layout="wide",
    )

    st.title("🏦 LUMI Credit Agent")
    st.caption("Fuzzy BDI Framework para Evaluación Crediticia — Sistemas Multiagentes")

    # ── Sidebar: perfil del cliente ────────────────────────────────────────────
    with st.sidebar:
        st.header("👤 Perfil del Cliente")
        if st.button("🔄 Limpiar caché", help="Recarga reglas y config desde archivo"):
            st.cache_data.clear()
            st.rerun()

        perfil = st.selectbox("Cargar perfil predefinido", [
            "Personalizado",
            "Maria García — Excelente",
            "Carlos López — Medio",
            "Pedro Ruiz — Alto riesgo",
        ])

        defaults = {
            "Maria García — Excelente":   (5500, 0.95, 0.05, 7.0, True),
            "Carlos López — Medio":        (2800, 0.55, 0.12, 3.0, False),
            "Pedro Ruiz — Alto riesgo":    (1200, 0.10, 0.20, 0.0, False),
            "Personalizado":               (3500, 0.60, 0.10, 4.0, True),
        }
        ing, hist, dti, emp, docs = defaults[perfil]

        st.divider()
        ingreso    = st.slider("Ingreso mensual (USD)",  500, 10000, int(ing), 100)
        historial  = st.slider("Historial crediticio",  0.0, 1.0,   hist, 0.01)
        deuda      = st.slider("Ratio deuda/ingreso",   0.0, 1.0,   dti,  0.01)
        empleo     = st.slider("Años de empleo",        0.0, 15.0,  emp,  0.5)
        monto      = st.slider("Monto solicitado (USD)", 500, 15000, int(ing), 500)
        docs_ok    = st.checkbox("Documentación completa", value=docs)

        st.divider()
        correr = st.button("▶ Evaluar cliente", type="primary", use_container_width=True)

    # ── Main: tabs ─────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Paso a Paso", "🔵 Funciones de Membresía", "📋 Reglas Difusas", "ℹ️ Arquitectura LUMI"
    ])

    if not correr:
        with tab1:
            st.info("Configura el perfil del cliente en el panel izquierdo y presiona **▶ Evaluar cliente**.")
        with tab2:
            st.info("Presiona **▶ Evaluar cliente** para ver las funciones de membresía.")
        with tab3:
            st.info("Presiona **▶ Evaluar cliente** para ver las reglas disparadas.")
        with tab4:
            st.image("https://i.imgur.com/placeholder.png", use_column_width=True) if False else None
            st.markdown("""
            ### Arquitectura LUMI
            LUMI (Logical Uncertainty Modeling for Intelligent Agents) integra:
            - **BDI clásico** — Beliefs, Desires, Intentions
            - **Lógica Difusa** — para manejar incertidumbre
            - **LLM (Llama 3)** — para planificación flexible
            - **Fuzzy Behavior Trees** — para ejecución adaptativa

            **Flujo del ciclo:**
            ```
            Orchestrator
            ├── 1. Evaluator      → fuzzifica variables del cliente
            ├── 2. Fuzzy Reasoner → dispara reglas difusas
            ├── 3. Oracle (LLM)   → genera intención de alto nivel
            ├── 4. Oracle Auditor → valida la intención
            ├── 5. Crafter        → construye Fuzzy Behavior Tree
            ├── 6. Crafter Auditor→ valida el FBT
            ├── 7. Sentinel       → ejecuta el FBT
            ├── 8. Executor       → produce decisión final
            └── 9. Observer       → actualiza beliefs con feedback
            ```
            """)
        return

    # ── Ejecutar pipeline ──────────────────────────────────────────────────────
    client_data = {
        "ingreso_mensual":      ingreso,
        "historial_crediticio": historial,
        "ratio_deuda_ingreso":  deuda,
        "anos_empleo":          empleo,
        "monto_solicitado":     monto,
        "documentacion_completa": docs_ok,
    }

    belief_base, desire_set, config = build_system()
    variables_map = {n: LinguisticVariable(n, cats) for n, cats in config["membership_functions"].items()}

    with tab1:
        # ── PASO 1: Evaluator ──────────────────────────────────────────────────
        with st.expander("🔵 PASO 1 — EVALUATOR: Fuzzificación de creencias", expanded=True):
            evaluator = Evaluator(belief_base, desire_set)
            eval_result = evaluator.process(client_data)

            cols = st.columns(len(eval_result["beliefs"]))
            var_names = list(eval_result["beliefs"].keys())
            for i, (var, mems) in enumerate(eval_result["beliefs"].items()):
                with cols[i]:
                    valor = client_data.get(var, 0)
                    top = max(mems, key=mems.get)
                    st.metric(label=var.replace("_", " ").title(), value=f"{valor:.2f}", delta=f"→ {top}")
                    for label, deg in mems.items():
                        st.progress(deg, text=f"{label}: {deg:.3f}")

            st.divider()
            c1, c2, c3 = st.columns(3)
            util = eval_result["utility"]
            with c1:
                st.metric("Utilidad actual", f"{util:.3f}", delta="umbral: 0.55")
            with c2:
                st.metric("Docs completa", "✓ Sí" if docs_ok else "✗ No")
            with c3:
                color = "normal" if util >= 0.55 else "inverse"
                st.progress(util, text=f"Utilidad: {util:.3f}")

            st.markdown("**Desglose de deseos:**")
            for d, info in eval_result["desires"].items():
                st.progress(info["score"], text=f"{d}: {info['score']:.3f} (peso {info['weight']})")

        # ── PASO 2: Fuzzy Reasoner ─────────────────────────────────────────────
        with st.expander("🟡 PASO 2 — FUZZY REASONER: Disparo de reglas difusas", expanded=True):
            reasoner = FuzzyReasoner(str(CONFIG_DIR / "fuzzy_rules.yaml"))
            fuzzy_result = reasoner.reason(belief_base)

            rules = config.get("rules", [])
            st.markdown("**Reglas evaluadas:**")
            for rule in rules:
                conds = rule.get("if", {})
                then = rule.get("then", {})
                strength = aggregate_rule(conds, belief_base._fkb, "product")
                rec = then.get("recomendacion", "")
                cond_str = " ∧ ".join([f"`{k}` is **{v}**" for k, v in conds.items()])
                if strength > 0:
                    st.success(f"**{rule['id']}** {cond_str} → `{rec}` — fuerza: **{strength:.3f}** 🔥")
                else:
                    st.caption(f"**{rule['id']}** {cond_str} → `{rec}` — fuerza: {strength:.3f}")

            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Recomendación ganadora", fuzzy_result["recomendacion"])
            with col2:
                st.metric("Fuerza de activación", f"{fuzzy_result['strength']:.3f}")
            if "upgrade_reason" in fuzzy_result:
                st.info(f"🔁 **Post-proceso:** {fuzzy_result['upgrade_reason']}")

        # ── PASO 3 + 4: Oracle LLM + Auditor con reintento ────────────────────
        with st.expander("🟠 PASO 3 — ORACLE (LLM Llama 3): Generación de intención", expanded=True):
            oracle = Oracle()
            auditor = OracleAuditor()
            intention = None
            max_attempts = 3

            for attempt in range(1, max_attempts + 1):
                with st.spinner(f"Consultando LLM — intento {attempt}/{max_attempts}..."):
                    intention = oracle.generate_plan(
                        belief_summary=eval_result["belief_summary"],
                        fuzzy_result=fuzzy_result,
                        utility=eval_result["utility"],
                    )
                valid, errors = auditor.validate(intention)
                if valid:
                    if attempt > 1:
                        st.info(f"Plan aprobado en el intento {attempt}")
                    break
                else:
                    st.warning(f"Intento {attempt}: plan rechazado — {errors}. Reintentando...")

            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric("Intención generada", intention.name)
            with col2:
                st.info(f"**Justificación:** {intention.rationale}")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Pasos del plan:**")
                for i, step in enumerate(intention.steps, 1):
                    st.markdown(f"{i}. ✦ {step}")
            with col2:
                risk = intention.result.get("risk_assessment", "")
                conditions = intention.result.get("conditions", [])
                if risk:
                    st.markdown("**Evaluación de riesgo:**")
                    st.warning(risk)
                if conditions:
                    st.markdown("**Condiciones:**")
                    for c in conditions:
                        if c:
                            st.markdown(f"- {c}")
            st.info(f"**Resultado esperado:** {intention.expected_outcome}")

        # ── PASO 4: Auditors ───────────────────────────────────────────────────
        with st.expander("🔍 PASO 4 — AUDITORS: Validación de plan y FBT", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Oracle Auditor**")
                if valid:
                    st.success("✓ Plan aprobado por Oracle Auditor")
                else:
                    st.error(f"✗ Plan rechazado tras {max_attempts} intentos: {errors}")

            with col2:
                st.markdown("**Crafter Auditor**")
                crafter = Crafter()
                fbt = crafter.build(intention, belief_base)
                crafter_auditor = CrafterAuditor()
                fbt_valid, fbt_errors = crafter_auditor.validate(fbt)
                if fbt_valid:
                    st.success("✓ FBT aprobado por Crafter Auditor")
                else:
                    st.error(f"✗ FBT inválido: {fbt_errors}")

        # ── PASO 5: FBT ────────────────────────────────────────────────────────
        with st.expander("🌳 PASO 5 — FUZZY BEHAVIOR TREE: Estructura de ejecución", expanded=True):
            def render_tree(node, level=0):
                indent = "&nbsp;" * (level * 6)
                tipo = type(node).__name__.replace("Node", "")
                icons = {"Sequence": "→", "Selector": "?", "Condition": "◆", "Action": "⚡"}
                icon = icons.get(tipo, "·")
                st.markdown(f"{indent}{icon} **[{tipo}]** `{node.name}`", unsafe_allow_html=True)
                for child in node.children:
                    render_tree(child, level + 1)
            render_tree(fbt.root)

        # ── PASO 6: Ejecución ──────────────────────────────────────────────────
        with st.expander("⚙️ PASO 6 — SENTINEL + EXECUTOR: Ejecución del FBT", expanded=True):
            sentinel = Sentinel(success_threshold=0.4)
            exec_result, needs_replan = sentinel.run(fbt, client_data.copy())

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Éxito difuso del árbol", f"{exec_result.success:.3f}")
            with col2:
                st.metric("Necesita replanificar", "Sí ⚠️" if needs_replan else "No ✓")
            with col3:
                st.progress(exec_result.success, text=f"Confianza: {exec_result.success:.3f}")
            st.caption(f"Log: `{exec_result.log}`")

        # ── PASO 7: Observer ───────────────────────────────────────────────────
        with st.expander("👁️ PASO 7 — OBSERVER: Actualización de creencias", expanded=True):
            observer = Observer(belief_base)
            feedback = observer.observe(exec_result, client_data)
            if feedback:
                for k, v in feedback.items():
                    st.info(f"KB actualizado → `{k}` = `{v}`")
            else:
                st.caption("Sin cambios adicionales en el Knowledge Base.")

        # ── RESULTADO FINAL ────────────────────────────────────────────────────
        st.divider()
        executor = Executor()
        decision = executor.execute(exec_result, "CLIENTE_DEMO")
        dec = decision["decision"]
        icon = DECISION_ICON.get(dec, "·")
        kind = DECISION_COLOR.get(dec, "info")

        st.subheader(f"{icon} Decisión Final del Sistema LUMI")
        if kind == "success":
            st.success(f"**{dec}** — {decision['label']}")
        elif kind == "error":
            st.error(f"**{dec}** — {decision['label']}")
        else:
            st.warning(f"**{dec}** — {decision['label']}")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Confianza", f"{decision['confidence']:.3f}")
        with col2:
            st.metric("Intención ejecutada", intention.name)
        with col3:
            st.metric("Utilidad del agente", f"{eval_result['utility']:.3f}")

        if decision["details"]:
            with st.expander("Detalles adicionales"):
                for k, v in decision["details"].items():
                    if k != "decision":
                        st.write(f"**{k}:** {v}")

    # ── Tab 2: Funciones de membresía ──────────────────────────────────────────
    with tab2:
        st.subheader("Funciones de Membresía Difusa")
        st.caption("La línea blanca punteada muestra el valor actual del cliente.")
        cols = st.columns(2)
        var_items = list(variables_map.items())
        for i, (vname, vobj) in enumerate(var_items):
            val = client_data.get(vname, 0)
            with cols[i % 2]:
                fig = plot_membership(vname, val, vobj)
                st.pyplot(fig)
                plt.close(fig)

    # ── Tab 3: Reglas disparadas ───────────────────────────────────────────────
    with tab3:
        st.subheader("Evaluación de Reglas Difusas")
        rules = config.get("rules", [])
        for rule in rules:
            conds = rule.get("if", {})
            then = rule.get("then", {})
            strength = aggregate_rule(conds, belief_base._fkb, "product")
            rec = then.get("recomendacion", "")
            riesgo = then.get("riesgo", "")
            col1, col2, col3 = st.columns([1, 3, 1])
            with col1:
                st.markdown(f"**{rule['id']}**")
            with col2:
                cond_str = " ∧ ".join([f"{k} es {v}" for k, v in conds.items()])
                st.markdown(f"SI {cond_str}")
                st.caption(f"ENTONCES: riesgo={riesgo}, recomendar={rec}")
            with col3:
                color = "green" if strength > 0.3 else ("orange" if strength > 0 else "gray")
                st.markdown(f":{color}[**{strength:.3f}**]")
            st.progress(strength)

    # ── Tab 4: Arquitectura ────────────────────────────────────────────────────
    with tab4:
        st.markdown("## 🧠 Arquitectura LUMI")
        st.markdown("### *Logical Uncertainty Modeling for Intelligent Agents*")
        st.info("📄 **Fuente:** Asaf et al., ECAI 2025 — 2nd Workshop on Green-Aware Artificial Intelligence, Bologna, Italy.")

        st.divider()

        # ── Qué es LUMI ───────────────────────────────────────────────────────
        st.markdown("### ¿Qué es LUMI?")
        st.markdown("""
        LUMI es un framework de agentes inteligentes que combina **tres paradigmas** en un único pipeline de toma de decisiones:
        resuelve las limitaciones de cada uno aprovechando sus fortalezas.
        """)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.error("**❌ Problema con BDI clásico**\n\nUsa lógica binaria y planes predefinidos. No maneja incertidumbre ni ambigüedad en entornos reales.")
        with c2:
            st.error("**❌ Problema con LLMs puros**\n\nFlexibles pero sin estructura simbólica. Decisiones opacas, inconsistentes, difíciles de auditar.")
        with c3:
            st.error("**❌ Problema con Behavior Trees**\n\nEficientes para ejecución reactiva pero desconectados del razonamiento de alto nivel.")

        st.success("**✅ LUMI los integra:** BDI para estructura cognitiva + Fuzzy Logic para incertidumbre + LLM para planificación + FBTs para ejecución adaptativa.")

        st.divider()

        # ── Los 3 paradigmas ──────────────────────────────────────────────────
        st.markdown("### 🔩 Los 3 paradigmas integrados")

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("""
| Paradigma | Componente | Rol |
|---|---|---|
| 🧩 BDI Clásico | Beliefs, Desires, Intentions | Estructura cognitiva del agente |
| 🌫️ Lógica Difusa | Fuzzy sets, t-normas, reglas | Razonamiento bajo incertidumbre |
| 🤖 LLM | Oracle (Llama 3 / Groq) | Planificación flexible en lenguaje natural |
| 🌳 FBT (novel) | Fuzzy Behavior Trees | Ejecución adaptativa con valores continuos |
""")
        with col2:
            st.markdown("""
**¿Por qué Lógica Difusa?**
Las variables del mundo real (ingresos, riesgo, calidad crediticia) no son binarias.
Un ingreso de $3,200 no es simplemente "bajo" o "medio" — puede pertenecer a ambas categorías con distintos grados.
La lógica difusa captura esa ambigüedad con funciones de membresía y t-normas.

**¿Por qué el LLM?**
Los BDI clásicos requieren planes predefinidos para cada situación.
El Oracle (Llama 3) genera planes en lenguaje natural adaptados al contexto específico de cada cliente,
guiado y validado por la estructura simbólica difusa — no opera libremente.

**¿Por qué Fuzzy Behavior Trees?**
Los Behavior Trees clásicos retornan SUCCESS/FAILURE (binario).
Los FBTs retornan valores continuos [0,1] usando t-normas en Sequence y t-conormas en Selector,
permitiendo ejecución gradual y comparación de estrategias alternativas.
""")

        st.divider()

        # ── Arquitectura de agentes ───────────────────────────────────────────
        st.markdown("### 👥 Roles de los Agentes")

        agentes = [
            ("🎯", "Orchestrator", "Alto nivel", "Coordina todo el ciclo de razonamiento. Maneja el flujo entre agentes, controla reintentos y mantiene el estado de ejecución."),
            ("📊", "Evaluator", "Alto nivel", "Recibe los datos crudos del cliente y los fuzzifica — convierte valores numéricos en grados de membresía difusa por variable. Actualiza el Knowledge Base."),
            ("🌫️", "Fuzzy Reasoner", "Alto nivel", "Aplica las reglas difusas tipo modus-ponens del YAML usando t-normas. Calcula la fuerza de activación de cada regla y determina la recomendación dominante. También aplica post-procesos (ej: si docs completas → escalar decisión)."),
            ("🤖", "Oracle", "Alto nivel", "Agente LLM (Llama 3 via Groq). Recibe el estado difuso completo y genera un plan de intención de alto nivel: nombre de intención, justificación, pasos, evaluación de riesgo y condiciones."),
            ("🔍", "Oracle Auditor", "Alto nivel", "Valida la intención generada por el Oracle. Verifica nombre válido, mínimo de pasos, justificación presente y resultado esperado. Si falla → el Oracle reintenta hasta 3 veces."),
            ("🌳", "Crafter", "Bajo nivel", "Construye el Fuzzy Behavior Tree (FBT) correspondiente a la intención seleccionada. Cada intención tiene su propio árbol con nodos Sequence, Selector, Condition y Action."),
            ("🔍", "Crafter Auditor", "Bajo nivel", "Valida la estructura del FBT generado: profundidad máxima, mínimo de nodos hoja, presencia de al menos un ActionNode que produzca una decisión."),
            ("⚡", "Sentinel", "Bajo nivel", "Ejecuta el FBT nodo a nodo. Agrega los valores difusos de cada nodo con t-normas/t-conormas. Si el éxito difuso cae bajo el umbral (0.4) → señala necesidad de replanificación."),
            ("🏦", "Executor", "Bajo nivel", "Interpreta el resultado del FBT y produce la decisión final estructurada: código de decisión, etiqueta, confianza y detalles específicos (monto, tasa, condiciones)."),
            ("👁️", "Observer", "Bajo nivel", "Monitorea el resultado de la ejecución y actualiza el Knowledge Base con hechos booleanos de feedback (credito_otorgado, documentacion_completa, credito_denegado), cerrando el ciclo de razonamiento."),
        ]

        for icon, nombre, nivel, descripcion in agentes:
            color = "🔵" if nivel == "Alto nivel" else "🟢"
            with st.expander(f"{icon} **{nombre}** — {color} {nivel}"):
                st.markdown(descripcion)

        st.divider()

        # ── Ciclo de razonamiento ─────────────────────────────────────────────
        st.markdown("### 🔄 Ciclo Completo de Razonamiento")

        st.markdown("""
```
┌─────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR                        │
│                                                         │
│  ALTO NIVEL                                             │
│  ① Evaluator      → fuzzifica variables del cliente     │
│  ② Fuzzy Reasoner → dispara reglas → recomendación      │
│  ③ Oracle (LLM)   → genera intención en lenguaje natural│
│  ④ Oracle Auditor → valida plan (reintenta si falla)    │
│                                                         │
│  BAJO NIVEL                                             │
│  ⑤ Crafter        → construye Fuzzy Behavior Tree       │
│  ⑥ Crafter Auditor→ valida estructura del FBT           │
│  ⑦ Sentinel       → ejecuta FBT nodo a nodo             │
│  ⑧ Executor       → produce decisión final              │
│  ⑨ Observer       → actualiza beliefs con feedback      │
└─────────────────────────────────────────────────────────┘
```
        """)

        st.divider()

        # ── Fuzzy Behavior Trees ──────────────────────────────────────────────
        st.markdown("### 🌳 Fuzzy Behavior Trees (FBTs) — Concepto Novel")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
**BT Clásico** (binario):
- Nodo Sequence: SUCCESS solo si TODOS los hijos retornan SUCCESS
- Nodo Selector: SUCCESS si CUALQUIER hijo retorna SUCCESS
- Resultados: solo SUCCESS o FAILURE

**FBT en LUMI** (continuo):
- Nodo Sequence: agrega hijos con **t-norma** (producto) → valor en [0,1]
- Nodo Selector: agrega hijos con **t-conorma** (máximo) → elige mejor estrategia
- Resultados: grado de éxito continuo → permite comparar alternativas
""")
        with col2:
            st.markdown("""
**Ejemplo real del demo:**

```
? [Selector] estrategia_condicional
  → [Sequence] reduccion_de_monto
      ◆ ingreso_al_menos_medio  → 0.90
      ⚡ calcular_monto_ajustado → 0.80
      ⚡ solicitar_aceptacion   → 0.90
      Resultado: 0.90 × 0.80 × 0.90 = 0.648

  → [Sequence] aprobacion_con_aval
      ◆ historial_al_menos_regular → 1.00
      ⚡ solicitar_aval_garantia    → 0.75
      Resultado: 1.00 × 0.75 = 0.750 ← GANA
```
El Selector elige **aprobación con aval** porque 0.750 > 0.648
""")

        st.divider()

        # ── Por qué Green-Aware ───────────────────────────────────────────────
        st.markdown("### 🌱 Agentes Green-Aware")
        st.markdown("""
LUMI fue presentado en el **Workshop on Green-Aware AI** de ECAI 2025.
Un agente *green-aware* razona sobre el **impacto a largo plazo** de sus decisiones, no solo la rentabilidad inmediata.

En el contexto bancario esto se traduce en:
- **Reglas de regulación** codificadas como restricciones difusas (no solo maximizar aprobaciones)
- **Pesos en los deseos** que equilibran rentabilidad vs. riesgo vs. cumplimiento normativo
- **Alternativas al rechazo** (microcrédito, programas de mejora crediticia) en lugar de simplemente denegar
- **Transparencia total** de cada decisión — cualquier resolución puede ser auditada paso a paso
        """)


if __name__ == "__main__":
    main()

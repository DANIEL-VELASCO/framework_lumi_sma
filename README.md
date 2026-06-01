# LUMI Credit Agent

Implementación del framework **LUMI** (*Logical Uncertainty Modeling for Intelligent Agents*) aplicado a evaluación crediticia bancaria, usando el **German Credit Dataset** (UCI Machine Learning Repository).

> **Referencia:** Asaf, M., Guarasci, P., Laurito, D., Longo, D.M., Mendicelli, A., Scarcello, F.  
> *"LUMI Agents: A Fuzzy BDI Framework for Intelligent Agents"*  
> 2nd Workshop on Green-Aware AI, ECAI 2025, Bologna, Italy.

---

## Tabla de Contenidos

1. [¿Qué es LUMI?](#qué-es-lumi)
2. [Arquitectura general](#arquitectura-general)
3. [Variables difusas y funciones de membresía](#variables-difusas-y-funciones-de-membresía)
4. [Reglas difusas](#reglas-difusas)
5. [Deseos y utilidad del agente](#deseos-y-utilidad-del-agente)
6. [Intenciones disponibles](#intenciones-disponibles)
7. [Fuzzy Behavior Trees](#fuzzy-behavior-trees)
8. [Roles de los agentes](#roles-de-los-agentes)
9. [Ciclo de razonamiento](#ciclo-de-razonamiento)
10. [Requisitos e instalación](#requisitos-e-instalación)
11. [Configuración](#configuración)
12. [Cómo correr el proyecto](#cómo-correr-el-proyecto)
13. [Estructura del repositorio](#estructura-del-repositorio)

---

## ¿Qué es LUMI?

LUMI es un framework de agentes inteligentes que resuelve una limitación fundamental: ninguno de los paradigmas de agentes existentes es suficiente por sí solo.

| Paradigma | Fortaleza | Debilidad |
|---|---|---|
| BDI clásico | Estructura cognitiva, transparencia | Lógica binaria, planes predefinidos, no maneja incertidumbre |
| LLMs (AutoGPT, ReAct) | Planificación flexible y abierta | Sin estructura simbólica, opaco, inconsistente a largo plazo |
| Behavior Trees | Ejecución modular y eficiente | Desconectado del razonamiento de alto nivel |

**LUMI los integra en un único pipeline:**

```
Lógica Difusa  →  manejo de incertidumbre en las creencias
BDI            →  estructura cognitiva (Beliefs, Desires, Intentions)
LLM            →  planificación flexible guiada por el estado difuso
FBT            →  ejecución adaptativa con valores continuos [0,1]
```

Un concepto clave del paper es el de **agente green-aware**: un agente que no solo optimiza rentabilidad, sino que razona sobre el impacto a largo plazo de sus decisiones, considerando restricciones éticas, regulatorias y de sostenibilidad.

---

## Arquitectura general

```
┌──────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR                          │
│                                                              │
│  ── PLANIFICACIÓN DE ALTO NIVEL ──────────────────────────  │
│  ① Evaluator        fuzzifica variables del cliente          │
│  ② Fuzzy Reasoner   dispara reglas → recomendación          │
│  ③ Oracle (LLM)     genera intención en lenguaje natural     │
│  ④ Oracle Auditor   valida el plan (reintenta si falla)      │
│                                                              │
│  ── PLANIFICACIÓN DE BAJO NIVEL ──────────────────────────  │
│  ⑤ Crafter          construye Fuzzy Behavior Tree            │
│  ⑥ Crafter Auditor  valida estructura del FBT                │
│  ⑦ Sentinel         ejecuta el FBT nodo a nodo               │
│  ⑧ Executor         produce la decisión final                │
│  ⑨ Observer         actualiza beliefs con feedback           │
└──────────────────────────────────────────────────────────────┘
```

---

## Variables difusas y funciones de membresía

Cada variable del cliente se fuzzifica usando **funciones de membresía trapezoidales** definidas en `config/fuzzy_rules.yaml`. El resultado es un vector de grados de pertenencia a categorías lingüísticas.

### Formato trapezoidal

Una función trapezoidal `[a, b, c, d]` retorna:
- `0` si `x < a` o `x > d`
- `1` si `b ≤ x ≤ c` (zona plana)
- Interpolación lineal en las pendientes `[a,b]` y `[c,d]`

### Variables definidas

#### `ingreso_mensual` (USD)
| Categoría | a | b | c | d |
|---|---|---|---|---|
| bajo | 0 | 0 | 1500 | 3000 |
| medio | 1500 | 3000 | 5000 | 7000 |
| alto | 5000 | 7000 | ∞ | ∞ |

#### `historial_crediticio` (score normalizado 0-1)
| Categoría | a | b | c | d |
|---|---|---|---|---|
| malo | 0.0 | 0.0 | 0.35 | 0.55 |
| regular | 0.35 | 0.55 | 0.72 | 0.85 |
| bueno | 0.72 | 0.85 | 1.0 | 1.0 |

#### `ratio_deuda_ingreso` (proporción 0-1)
| Categoría | a | b | c | d |
|---|---|---|---|---|
| bajo | 0.0 | 0.0 | 0.25 | 0.40 |
| moderado | 0.25 | 0.40 | 0.58 | 0.70 |
| alto | 0.58 | 0.70 | 1.0 | 1.0 |

#### `anos_empleo` (años)
| Categoría | a | b | c | d |
|---|---|---|---|---|
| inestable | 0 | 0 | 1 | 2 |
| estable | 1 | 2 | 5 | 8 |
| solido | 5 | 8 | ∞ | ∞ |

#### `monto_solicitado` (USD)
| Categoría | a | b | c | d |
|---|---|---|---|---|
| pequeno | 0 | 0 | 5000 | 12000 |
| medio | 5000 | 12000 | 30000 | 45000 |
| grande | 30000 | 45000 | ∞ | ∞ |

### Ejemplo de fuzzificación

Para un cliente con `ingreso_mensual = 3500`:

```
bajo:    trapezoid(0, 0, 1500, 3000)(3500)  = 0.000
medio:   trapezoid(1500, 3000, 5000, 7000)(3500) = 1.000
alto:    trapezoid(5000, 7000, ∞, ∞)(3500)  = 0.000
```

Un valor puede pertenecer a **múltiples categorías simultáneamente** con distintos grados — esa es la propiedad central de la lógica difusa.

---

## Reglas difusas

Las reglas siguen el estilo **modus-ponens difuso**: `SI condiciones ENTONCES recomendación`.

La fuerza de activación de cada regla se calcula con la **t-norma producto**:

```
fuerza(R) = μ(var1, cat1) × μ(var2, cat2) × ... × μ(varN, catN)
```

| ID | Condiciones | Recomendación | Riesgo |
|---|---|---|---|
| R1 | ingreso=alto ∧ historial=bueno ∧ ratio=bajo | aprobar | muy_bajo |
| R2 | ingreso=medio ∧ historial=bueno ∧ ratio=bajo | aprobar | bajo |
| R3 | ingreso=medio ∧ historial=bueno ∧ ratio=moderado | aprobar_condicional | bajo_moderado |
| R4 | ingreso=medio ∧ historial=regular ∧ ratio=bajo | solicitar_documentos | moderado |
| R5 | ingreso=medio ∧ historial=regular ∧ ratio=moderado | solicitar_documentos | moderado |
| R6 | ingreso=alto ∧ historial=regular ∧ empleo=solido | aprobar_condicional | bajo |
| R7 | ingreso=alto ∧ historial=regular ∧ ratio=moderado | aprobar_condicional | moderado |
| R8 | ingreso=bajo ∧ historial=regular ∧ ratio=moderado | rechazar | alto |
| R9 | ingreso=bajo ∧ historial=regular ∧ ratio=alto | rechazar | muy_alto |
| R10 | historial=malo ∧ ratio=alto | rechazar | muy_alto |
| R11 | historial=malo ∧ ratio=moderado | revisar_manualmente | alto |
| R12 | ingreso=alto ∧ historial=bueno ∧ ratio=moderado | aprobar | bajo |
| R13 | empleo=inestable ∧ ratio=alto | rechazar | muy_alto |
| R14 | empleo=inestable ∧ historial=regular | solicitar_documentos | alto |
| R15 | historial=malo ∧ ingreso=bajo | rechazar | muy_alto |
| R16 | historial=malo ∧ empleo=inestable | rechazar | muy_alto |
| R17 | ingreso=bajo ∧ empleo=inestable ∧ ratio=moderado | rechazar | alto |

### Post-procesamiento del FuzzyReasoner

Después de evaluar las reglas, el sistema aplica lógica adicional basada en hechos booleanos:

- Si la recomendación es `solicitar_documentos` **y** `documentacion_completa = True` → escala a `aprobar_condicional`
- Si la recomendación es `aprobar` **y** `documentacion_completa = False` → baja a `solicitar_documentos`

---

## Deseos y utilidad del agente

Los deseos representan los **objetivos del banco** como agente. Se evalúan como funciones sobre las creencias y se combinan en una **utilidad ponderada**:

```
Utilidad = (D1 × 0.50) + (D2 × 0.35) + (D3 × 0.15)
```

### D1 — Minimizar Riesgo (peso: 0.50)

```python
riesgo = max(
    μ(ratio_deuda_ingreso, "alto"),
    μ(historial_crediticio, "malo"),
    μ(anos_empleo, "inestable") × 0.6
)
D1 = 1.0 - riesgo
```

### D2 — Maximizar Aprobaciones Válidas (peso: 0.35)

```python
ingreso_ok = max(μ(ingreso_mensual, "medio"), μ(ingreso_mensual, "alto"))
D2 = ingreso_ok × μ(historial_crediticio, "bueno")
```

### D3 — Cumplir Regulaciones (peso: 0.15)

```python
D3 = 1.0  si documentacion_completa == True
D3 = 0.0  si documentacion_completa == False
```

### Umbral de satisfacción

Si `Utilidad ≥ 0.55` → los deseos del agente están suficientemente satisfechos.

### Ejemplo

| Cliente | D1 | D2 | D3 | Utilidad |
|---|---|---|---|---|
| María (excelente) | 1.00 | 0.95 | 1.00 | **0.980** |
| Carlos (medio) | 1.00 | 0.00 | 0.00 | **0.500** |
| Pedro (alto riesgo) | 0.00 | 0.00 | 0.00 | **0.000** |

---

## Intenciones disponibles

El Oracle genera una de las siguientes intenciones basándose en el estado difuso:

| Intención | Cuándo | Decisión final |
|---|---|---|
| `aprobar` | Utilidad > 0.7, ingresos altos/medios, historial bueno | `APROBADO` |
| `aprobar_condicional` | Utilidad 0.45–0.7, señales de riesgo moderado | `APROBADO_CONDICIONAL` |
| `solicitar_documentos` | Documentación incompleta o alta incertidumbre | `PENDIENTE_DOCUMENTOS` |
| `rechazar` | Utilidad < 0.3, historial malo o deuda muy alta | `RECHAZADO` |
| `revisar_manualmente` | Señales contradictorias o utilidad en zona gris | `REVISION_MANUAL` |

---

## Fuzzy Behavior Trees

Los FBTs son una **contribución novel del paper**. Extienden los Behavior Trees clásicos (que retornan SUCCESS/FAILURE binario) con **valores continuos [0,1]**:

### Tipos de nodos

| Nodo | Símbolo | Operación difusa |
|---|---|---|
| Sequence | `→` | T-norma (producto): `a × b × c` — AND difuso |
| Selector | `?` | T-conorma (máximo): `max(a, b, c)` — OR difuso, elige la mejor alternativa |
| Condition | `◆` | Retorna grado de membresía de una creencia |
| Action | `⚡` | Ejecuta acción y retorna éxito difuso |

### FBT por intención

#### `aprobar`
```
→ [Sequence] evaluacion_aprobacion
    → [Sequence] verificar_elegibilidad
        ◆ historial_bueno
        ◆ ingresos_suficientes
        ◆ deuda_controlada
    → [Sequence] proceso_aprobacion
        ⚡ verificar_buro_credito
        ⚡ calcular_capacidad_pago
        ⚡ generar_oferta_credito  → APROBADO, tasa 8.5%
        ⚡ notificar_aprobacion
```

#### `aprobar_condicional`
```
? [Selector] estrategia_condicional
    → [Sequence] reduccion_de_monto
        ◆ ingreso_al_menos_medio
        ⚡ calcular_monto_ajustado  → monto al 70%, tasa 10.2%
        ⚡ solicitar_aceptacion_cliente
    → [Sequence] aprobacion_con_aval
        ◆ historial_al_menos_regular
        ⚡ solicitar_aval_o_garantia  → aval solidario, tasa 11.5%
```
El Selector elige la estrategia con mayor éxito difuso.

#### `solicitar_documentos`
```
→ [Sequence] proceso_documentacion
    ⚡ analizar_documentos_faltantes
    ? [Selector] verificar_existentes
        ◆ docs_completos
        ⚡ solicitud_documentos_pendientes  → PENDIENTE_DOCUMENTOS
    ⚡ agendar_seguimiento
```

#### `rechazar`
```
→ [Sequence] proceso_rechazo
    → [Sequence] diagnostico_riesgo
        ◆ riesgo_alto_confirmado
        ⚡ documentar_motivos_rechazo  (dinámico según creencias)
    ⚡ emitir_resolucion_rechazo  → RECHAZADO
    ⚡ ofrecer_alternativas  (microcrédito, etc.)
    ⚡ notificar_rechazo_formal
```

#### `revisar_manualmente`
```
→ [Sequence] escalamiento_manual
    ⚡ preparar_expediente
    ⚡ identificar_analista
    ⚡ escalar_con_contexto  → REVISION_MANUAL, analista_senior
    ⚡ notificar_tiempo_respuesta
```

---

## Roles de los agentes

| ID | Agente | Nivel | Función |
|---|---|---|---|
| 1 | Orchestrator | Coordinación | Gestiona el ciclo completo, controla reintentos y mantiene estado |
| 2 | Evaluator | Alto | Fuzzifica variables del cliente y actualiza el Knowledge Base |
| 3 | Fuzzy Reasoner | Alto | Evalúa reglas difusas con t-norma producto, aplica post-proceso |
| 4 | Oracle | Alto | LLM (Llama 3.3 70B via Groq) que genera el plan de intención |
| 5 | Oracle Auditor | Alto | Valida nombre, pasos mínimos, justificación y resultado esperado |
| 6 | Crafter | Bajo | Construye el FBT correspondiente a la intención seleccionada |
| 7 | Crafter Auditor | Bajo | Valida profundidad máxima del FBT y presencia de ActionNodes |
| 8 | Sentinel | Bajo | Ejecuta el FBT y detecta si el éxito difuso cae bajo el umbral (0.4) |
| 9 | Executor | Bajo | Interpreta el resultado del FBT y produce la decisión estructurada |
| 10 | Observer | Bajo | Actualiza el KB con hechos booleanos de feedback (credito_otorgado, etc.) |

---

## Ciclo de razonamiento

```
Datos del cliente
       ↓
① EVALUATOR: fuzzifica → ingreso=medio(1.0), historial=regular(1.0), ratio=bajo(1.0)
       ↓
② FUZZY REASONER: evalúa 17 reglas con t-norma producto
   R4 dispara: medio ∧ regular ∧ bajo = 1.0 × 1.0 × 1.0 = 1.000
   Post-proceso: si docs completas → escala a aprobar_condicional
       ↓
③ ORACLE (LLM): recibe estado difuso + recomendación → genera JSON con intención,
   pasos, evaluación de riesgo y condiciones
       ↓
④ ORACLE AUDITOR: valida estructura del plan (reintenta hasta 3 veces si falla)
       ↓
⑤ CRAFTER: construye FBT específico para la intención
       ↓
⑥ CRAFTER AUDITOR: valida profundidad y presencia de ActionNodes
       ↓
⑦ SENTINEL: ejecuta el FBT nodo a nodo, agrega valores con t-normas
       ↓
⑧ EXECUTOR: interpreta resultado → {decision, confianza, detalles}
       ↓
⑨ OBSERVER: actualiza KB → credito_otorgado=True / documentacion_completa=False
       ↓
DECISIÓN FINAL
```

---

## Requisitos e instalación

### Requisitos del sistema

- Python 3.10 o superior
- Cuenta gratuita en [Groq](https://console.groq.com) para obtener una API key

### Dependencias Python

```
groq>=0.9.0
pandas>=2.0.0
numpy>=1.24.0
scikit-fuzzy>=0.4.2
networkx>=3.0
pyyaml>=6.0
pytest>=7.0.0
python-dotenv>=1.0.0
streamlit>=1.35.0
matplotlib>=3.8.0
```

### Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/lumi-credit-agent.git
cd lumi-credit-agent

# 2. (Opcional) Crear entorno virtual
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Instalar dependencias
pip install -r requirements.txt
```

### Configurar la API key de Groq

**Windows (cmd):**
```cmd
setx GROQ_API_KEY "gsk_tu_key_aqui"
```
Cierra y vuelve a abrir la terminal para que tome efecto.

**Windows (PowerShell):**
```powershell
[System.Environment]::SetEnvironmentVariable("GROQ_API_KEY", "gsk_tu_key_aqui", "User")
```

**Linux/macOS:**
```bash
echo 'export GROQ_API_KEY="gsk_tu_key_aqui"' >> ~/.bashrc
source ~/.bashrc
```

---

## Configuración

### `config/fuzzy_rules.yaml`

Define las funciones de membresía y las 17 reglas difusas. Puedes agregar reglas o ajustar los rangos sin tocar código Python.

### `config/desires.yaml`

Define los deseos del agente y su umbral de utilidad.

### `config/agent_config.yaml`

Configura el modelo LLM, máximo de reintentos y parámetros de los Auditors.

```yaml
llm:
  provider: groq
  model: llama-3.3-70b-versatile
  max_tokens: 1024
  temperature: 0.3
```

---

## Cómo correr el proyecto

### Opción 1 — Doble click (Windows)

Ejecuta `run.bat` y elige una opción:

```
[1] Demo completo     (5 clientes automático)
[2] Paso a paso       (1 cliente interactivo)
[3] App web Streamlit (para clase)
```

### Opción 2 — Terminal

**Demo completo (5 clientes):**
```bash
set PYTHONUTF8=1          # Windows cmd
python demo/run_demo.py
```

**Demo paso a paso (interactivo):**
```bash
set PYTHONUTF8=1
python demo/run_step_by_step.py
```
Seleccionas un perfil de cliente y el sistema muestra cada agente activándose con pausa entre pasos.

**App web Streamlit:**
```bash
set PYTHONUTF8=1
python -m streamlit run demo/app.py
```
Se abre automáticamente en `http://localhost:8501`.  
La app incluye: evaluación paso a paso, gráficos de funciones de membresía, tabla de reglas disparadas y pestaña de arquitectura LUMI.

### Opción 3 — Tests

```bash
pytest tests/ -v
```

---

## Estructura del repositorio

```
lumi-credit-agent/
│
├── run.bat                        # Lanzador interactivo para Windows
├── requirements.txt
├── README.md
│
├── config/
│   ├── fuzzy_rules.yaml           # Variables difusas y 17 reglas
│   ├── desires.yaml               # Deseos del agente y pesos
│   └── agent_config.yaml          # Configuración LLM y parámetros
│
├── data/
│   ├── german_credit.csv          # Dataset original UCI
│   └── preprocess.py              # Preprocesamiento del dataset
│
├── lumi/
│   ├── core/
│   │   ├── fuzzy.py               # Funciones de membresía, t-normas, FuzzyKB
│   │   ├── belief.py              # BeliefBase con soporte fuzzy y hechos booleanos
│   │   ├── desire.py              # DesireSet y clases de deseos
│   │   └── intention.py           # Representación de intenciones BDI
│   │
│   ├── agents/
│   │   ├── orchestrator.py        # Coordinador del ciclo completo
│   │   ├── evaluator.py           # Fuzzificación de variables del cliente
│   │   ├── fuzzy_reasoner.py      # Motor de reglas + post-proceso
│   │   ├── oracle.py              # LLM planner (Groq / Llama 3.3)
│   │   ├── oracle_auditor.py      # Validación del plan de alto nivel
│   │   ├── crafter.py             # Constructor de FBTs
│   │   ├── crafter_auditor.py     # Validación estructural del FBT
│   │   ├── sentinel.py            # Ejecutor y monitor del FBT
│   │   ├── executor.py            # Productor de la decisión final
│   │   └── observer.py            # Actualización del KB con feedback
│   │
│   └── planning/
│       ├── fbt.py                 # FBTs por intención + helpers dinámicos
│       └── nodes.py               # Nodos: Sequence, Selector, Condition, Action
│
├── tools/
│   ├── credit_scorer.py           # Cálculo de score crediticio normalizado
│   ├── risk_calculator.py         # Ratio deuda/ingreso
│   └── document_checker.py        # Verificación de documentación
│
├── demo/
│   ├── run_demo.py                # Demo automático (5 perfiles)
│   ├── run_step_by_step.py        # Demo interactivo paso a paso
│   └── app.py                     # App Streamlit para presentación
│
└── tests/
    ├── test_fuzzy.py              # Tests de funciones de membresía y KB
    ├── test_agents.py             # Tests de Evaluator, Auditors y Crafter
    └── test_fbt.py                # Tests de nodos FBT y ejecución
```

---

## Notas importantes

- **No hay Machine Learning:** LUMI usa lógica difusa simbólica + LLM generativo. No se entrena ningún modelo con datos históricos.
- **El LLM está anclado:** El Oracle (Llama 3.3) no decide libremente — recibe el estado difuso exacto y sus decisiones son validadas por el Auditor antes de ejecutarse.
- **Transparencia total:** Cada decisión puede trazarse paso a paso: qué reglas dispararon, con qué fuerza, qué generó el LLM, qué estrategia del FBT ganó.
- **Green-Aware:** Los pesos de los deseos equilibran rentabilidad (D2=0.35) contra riesgo (D1=0.50) y regulación (D3=0.15), priorizando decisiones responsables sobre maximizar aprobaciones.

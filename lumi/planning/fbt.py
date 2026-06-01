from __future__ import annotations
from lumi.planning.nodes import FBTNode, NodeResult, SequenceNode, SelectorNode, ConditionNode, ActionNode
from lumi.core.belief import BeliefBase
from lumi.core.intention import Intention


def _top_category(beliefs: BeliefBase, variable: str) -> str:
    atom = beliefs._fkb.get(variable)
    if not atom:
        return "desconocida"
    return max(atom["memberships"], key=atom["memberships"].get)


def _motivos_rechazo(beliefs: BeliefBase) -> list[str]:
    motivos = []
    hist_cat = _top_category(beliefs, "historial_crediticio")
    ratio_cat = _top_category(beliefs, "ratio_deuda_ingreso")
    emp_cat = _top_category(beliefs, "anos_empleo")
    ing_cat = _top_category(beliefs, "ingreso_mensual")

    hist_val = (beliefs._fkb.get("historial_crediticio") or {}).get("value", 0)
    ratio_val = (beliefs._fkb.get("ratio_deuda_ingreso") or {}).get("value", 0)

    if hist_cat == "malo":
        motivos.append(f"Historial crediticio deficiente: {hist_val:.2f} (categoría: {hist_cat})")
    if ratio_cat == "alto":
        motivos.append(f"Ratio deuda/ingreso elevado: {ratio_val:.2f} (categoría: {ratio_cat})")
    if emp_cat == "inestable":
        motivos.append("Situación laboral inestable: menos de 1 año de empleo continuo")
    if ing_cat == "bajo":
        motivos.append("Capacidad de pago insuficiente: ingreso clasificado como bajo")
    if not motivos:
        motivos.append("Combinación de factores de riesgo detectados por el sistema")
    return motivos


def build_fbt_for_intention(intention: Intention, beliefs: BeliefBase) -> FBTNode:
    name = intention.name
    if name == "aprobar":
        return _fbt_aprobar(beliefs)
    elif name == "aprobar_condicional":
        return _fbt_aprobar_condicional(beliefs)
    elif name == "solicitar_documentos":
        return _fbt_solicitar_documentos(beliefs)
    elif name == "rechazar":
        return _fbt_rechazar(beliefs)
    else:
        return _fbt_revisar_manualmente(beliefs)


def _fbt_aprobar(beliefs: BeliefBase) -> FBTNode:
    root = SequenceNode("evaluacion_aprobacion")

    # Bloque 1: verificación de elegibilidad
    elegibilidad = SequenceNode("verificar_elegibilidad")
    elegibilidad.add_child(ConditionNode(
        "historial_bueno",
        lambda ctx: beliefs.membership("historial_crediticio", "bueno")
    ))
    elegibilidad.add_child(ConditionNode(
        "ingresos_suficientes",
        lambda ctx: max(
            beliefs.membership("ingreso_mensual", "medio"),
            beliefs.membership("ingreso_mensual", "alto")
        )
    ))
    elegibilidad.add_child(ConditionNode(
        "deuda_controlada",
        lambda ctx: max(
            beliefs.membership("ratio_deuda_ingreso", "bajo"),
            beliefs.membership("ratio_deuda_ingreso", "moderado") * 0.5
        )
    ))

    # Bloque 2: proceso de aprobación
    aprobacion = SequenceNode("proceso_aprobacion")
    aprobacion.add_child(ActionNode(
        "verificar_buro_credito",
        lambda ctx: NodeResult(
            success=beliefs.membership("historial_crediticio", "bueno"),
            output={"buro": "verificado"},
            log="Buró de crédito verificado"
        )
    ))
    aprobacion.add_child(ActionNode(
        "calcular_capacidad_pago",
        lambda ctx: NodeResult(
            success=1.0 - beliefs.membership("ratio_deuda_ingreso", "alto"),
            output={"capacidad_pago": f"{(1 - (beliefs._fkb.get('ratio_deuda_ingreso') or {}).get('value', 0)) * 100:.0f}%"},
            log="Capacidad de pago calculada"
        )
    ))
    aprobacion.add_child(ActionNode(
        "generar_oferta_credito",
        lambda ctx: NodeResult(
            success=0.95,
            output={
                "decision": "APROBADO",
                "monto": ctx.get("monto_solicitado", 0),
                "tasa_interes": "8.5% anual",
                "plazo_meses": 24,
            },
            log="Oferta de crédito generada"
        )
    ))
    aprobacion.add_child(ActionNode(
        "notificar_aprobacion",
        lambda ctx: NodeResult(success=1.0, output={"notificacion": "enviada_por_email"}, log="Cliente notificado")
    ))

    root.add_child(elegibilidad)
    root.add_child(aprobacion)
    return root


def _fbt_aprobar_condicional(beliefs: BeliefBase) -> FBTNode:
    root = SelectorNode("estrategia_condicional")

    # Estrategia A: reducir monto
    reducir_monto = SequenceNode("reduccion_de_monto")
    reducir_monto.add_child(ConditionNode(
        "ingreso_al_menos_medio",
        lambda ctx: max(
            beliefs.membership("ingreso_mensual", "medio"),
            beliefs.membership("ingreso_mensual", "alto")
        )
    ))
    reducir_monto.add_child(ActionNode(
        "calcular_monto_ajustado",
        lambda ctx: NodeResult(
            success=0.80,
            output={
                "decision": "APROBADO_CONDICIONAL",
                "condicion": "monto_reducido_al_70%",
                "monto_aprobado": ctx.get("monto_solicitado", 0) * 0.7,
                "tasa_interes": "10.2% anual",
            },
            log="Monto reducido al 70% por perfil moderado"
        )
    ))
    reducir_monto.add_child(ActionNode(
        "solicitar_aceptacion_cliente",
        lambda ctx: NodeResult(success=0.9, output={"estado": "pendiente_aceptacion"}, log="Propuesta enviada al cliente")
    ))

    # Estrategia B: requerir aval
    con_aval = SequenceNode("aprobacion_con_aval")
    con_aval.add_child(ConditionNode(
        "historial_al_menos_regular",
        lambda ctx: max(
            beliefs.membership("historial_crediticio", "regular"),
            beliefs.membership("historial_crediticio", "bueno")
        )
    ))
    con_aval.add_child(ActionNode(
        "solicitar_aval_o_garantia",
        lambda ctx: NodeResult(
            success=0.75,
            output={
                "decision": "APROBADO_CONDICIONAL",
                "condicion": "requiere_aval_solidario",
                "monto_aprobado": ctx.get("monto_solicitado", 0),
                "tasa_interes": "11.5% anual",
            },
            log="Aprobado con aval requerido"
        )
    ))

    root.add_child(reducir_monto)
    root.add_child(con_aval)
    return root


def _fbt_solicitar_documentos(beliefs: BeliefBase) -> FBTNode:
    root = SequenceNode("proceso_documentacion")

    root.add_child(ActionNode(
        "analizar_documentos_faltantes",
        lambda ctx: NodeResult(
            success=0.9,
            output={"documentos_requeridos": [
                "Comprobante de ingresos (últimos 3 meses)",
                "Estados de cuenta bancarios",
                "Declaración de impuestos",
                "Referencias personales y comerciales",
            ]},
            log="Documentos faltantes identificados"
        )
    ))

    verificar = SelectorNode("verificar_existentes")
    verificar.add_child(ConditionNode(
        "docs_completos",
        lambda ctx: 1.0 if ctx.get("documentacion_completa") else 0.0
    ))
    verificar.add_child(ActionNode(
        "solicitud_documentos_pendientes",
        lambda ctx: NodeResult(
            success=0.85,
            output={"decision": "PENDIENTE_DOCUMENTOS", "plazo_dias": 15, "canal": "email_y_sms"},
            log="Notificación de documentos pendientes enviada"
        )
    ))

    root.add_child(verificar)
    root.add_child(ActionNode(
        "agendar_seguimiento",
        lambda ctx: NodeResult(
            success=1.0,
            output={"seguimiento": "programado_en_7_dias"},
            log="Seguimiento agendado"
        )
    ))
    return root


def _fbt_rechazar(beliefs: BeliefBase) -> FBTNode:
    root = SequenceNode("proceso_rechazo")

    diagnostico = SequenceNode("diagnostico_riesgo")
    diagnostico.add_child(ConditionNode(
        "riesgo_alto_confirmado",
        lambda ctx: max(
            beliefs.membership("historial_crediticio", "malo"),
            beliefs.membership("ratio_deuda_ingreso", "alto"),
            beliefs.membership("anos_empleo", "inestable") * 0.7
        )
    ))
    diagnostico.add_child(ActionNode(
        "documentar_motivos_rechazo",
        lambda ctx: NodeResult(
            success=1.0,
            output={
                "motivos": _motivos_rechazo(beliefs),
            },
            log="Motivos documentados"
        )
    ))

    root.add_child(diagnostico)
    root.add_child(ActionNode(
        "emitir_resolucion_rechazo",
        lambda ctx: NodeResult(
            success=1.0,
            output={"decision": "RECHAZADO", "motivo": "riesgo_crediticio_alto", "recurso": "disponible_en_30_dias"},
            log="Resolución de rechazo emitida"
        )
    ))
    root.add_child(ActionNode(
        "ofrecer_alternativas",
        lambda ctx: NodeResult(
            success=0.9,
            output={"alternativas": ["microcredito", "credito_garantizado", "programa_mejora_crediticia"]},
            log="Alternativas sugeridas al cliente"
        )
    ))
    root.add_child(ActionNode(
        "notificar_rechazo_formal",
        lambda ctx: NodeResult(success=1.0, output={"carta_rechazo": "generada"}, log="Carta formal enviada")
    ))
    return root


def _fbt_revisar_manualmente(beliefs: BeliefBase) -> FBTNode:
    root = SequenceNode("escalamiento_manual")

    root.add_child(ActionNode(
        "preparar_expediente",
        lambda ctx: NodeResult(
            success=0.95,
            output={"expediente": "compilado", "paginas": 12},
            log="Expediente del cliente preparado"
        )
    ))
    root.add_child(ActionNode(
        "identificar_analista",
        lambda ctx: NodeResult(
            success=0.9,
            output={"analista_asignado": "analista_senior_credito", "sla_horas": 48},
            log="Analista senior asignado"
        )
    ))
    root.add_child(ActionNode(
        "escalar_con_contexto",
        lambda ctx: NodeResult(
            success=0.85,
            output={
                "decision": "REVISION_MANUAL",
                "prioridad": "media",
                "notas": "Señales mixtas en perfil crediticio — requiere criterio humano",
                "asignado_a": "analista_senior",
            },
            log="Caso escalado con contexto completo"
        )
    ))
    root.add_child(ActionNode(
        "notificar_tiempo_respuesta",
        lambda ctx: NodeResult(
            success=1.0,
            output={"tiempo_respuesta": "48 horas hábiles"},
            log="Cliente notificado del tiempo de respuesta"
        )
    ))
    return root


class FBT:
    """Fuzzy Behavior Tree container — wraps root node and executes it."""

    def __init__(self, root: FBTNode, intention: Intention):
        self.root = root
        self.intention = intention

    def execute(self, context: dict) -> NodeResult:
        return self.root.tick(context)

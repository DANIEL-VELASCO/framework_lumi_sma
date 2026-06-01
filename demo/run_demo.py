"""
Demo end-to-end de LUMI Credit Agent.
Evalúa 5 perfiles de clientes del German Credit Dataset y muestra resultados.
"""
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from lumi.agents.orchestrator import Orchestrator


DEMO_CLIENTS = [
    {
        "id": "CLIENT_001",
        "profile": "Perfil excelente",
        "data": {
            "credit_amount": 5500,
            "duration": 24,
            "credit_history": 1.0,
            "employment": 7,
            "installment_commitment": 2,
            "savings": 2000,
            "id_verificado": True,
            "comprobante_ingresos": True,
            "referencias": True,
        },
    },
    {
        "id": "CLIENT_002",
        "profile": "Perfil medio con deuda moderada",
        "data": {
            "credit_amount": 2800,
            "duration": 12,
            "credit_history": 0.6,
            "employment": 3,
            "installment_commitment": 4,
            "savings": 500,
            "id_verificado": True,
            "comprobante_ingresos": True,
            "referencias": False,
        },
    },
    {
        "id": "CLIENT_003",
        "profile": "Perfil de alto riesgo",
        "data": {
            "credit_amount": 1200,
            "duration": 36,
            "credit_history": 0.1,
            "employment": 0,
            "installment_commitment": 5,
            "savings": 100,
            "id_verificado": True,
            "comprobante_ingresos": False,
            "referencias": False,
        },
    },
    {
        "id": "CLIENT_004",
        "profile": "Perfil bueno con docs incompletos",
        "data": {
            "credit_amount": 4200,
            "duration": 18,
            "credit_history": 0.8,
            "employment": 5,
            "installment_commitment": 3,
            "savings": 1000,
            "id_verificado": True,
            "comprobante_ingresos": False,
            "referencias": True,
        },
    },
    {
        "id": "CLIENT_005",
        "profile": "Perfil con ingresos altos pero historial regular",
        "data": {
            "credit_amount": 8000,
            "duration": 48,
            "credit_history": 0.5,
            "employment": 8,
            "installment_commitment": 3,
            "savings": 3000,
            "id_verificado": True,
            "comprobante_ingresos": True,
            "referencias": True,
        },
    },
]

SEPARATOR = "=" * 65


def run_demo():
    print(f"\n{SEPARATOR}")
    print("  LUMI Credit Agent — Demo de Evaluación Crediticia")
    print(f"{SEPARATOR}\n")

    orchestrator = Orchestrator()

    for client in DEMO_CLIENTS:
        print(f"\n{SEPARATOR}")
        print(f"  {client['id']} | {client['profile']}")
        print(SEPARATOR)

        result = orchestrator.run(
            raw_client_data=client["data"],
            client_id=client["id"],
        )

        print(f"  Decision    : {result['decision']} — {result['label']}")
        print(f"  Confianza   : {result['confidence']:.3f}")
        print(f"  Intencion   : {result['intention']}")
        print(f"  Utilidad    : {result['utility']:.3f}")
        print(f"  Fuzzy rec.  : {result['fuzzy_recommendation']}")
        if result["details"]:
            for k, v in result["details"].items():
                if k != "decision":
                    print(f"  {k:15}: {v}")
        print("\n  -- Logs del ciclo LUMI --")
        for log in result["logs"]:
            print(f"  {log}")

    print(f"\n{SEPARATOR}")
    print("  Demo completado.")
    print(SEPARATOR)


if __name__ == "__main__":
    run_demo()

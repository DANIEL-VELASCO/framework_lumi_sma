"""
Descarga y preprocesa el German Credit Dataset (UCI).
Genera data/german_credit_processed.csv listo para el demo.
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path

RAW_PATH = Path(__file__).parent / "german_credit.csv"
OUT_PATH = Path(__file__).parent / "german_credit_processed.csv"

# Columnas del dataset UCI (formato original sin header)
COLUMNS = [
    "checking_account", "duration", "credit_history", "purpose",
    "credit_amount", "savings", "employment", "installment_commitment",
    "personal_status", "other_parties", "residence_since", "property_magnitude",
    "age", "other_payment_plans", "housing", "existing_credits",
    "job", "num_dependents", "own_telephone", "foreign_worker", "class"
]

CREDIT_HISTORY_MAP = {"A30": 1.0, "A31": 0.8, "A32": 0.6, "A33": 0.3, "A34": 0.1}
EMPLOYMENT_MAP = {"A71": 0, "A72": 1, "A73": 3, "A74": 6, "A75": 10}
SAVINGS_MAP = {"A61": 100, "A62": 500, "A63": 1000, "A64": 2000, "A65": 5000}


def preprocess(raw_path: Path = RAW_PATH, out_path: Path = OUT_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path, sep=" ", header=None, names=COLUMNS)

    df["credit_history"] = df["credit_history"].map(CREDIT_HISTORY_MAP).fillna(0.5)
    df["employment"] = df["employment"].map(EMPLOYMENT_MAP).fillna(2)
    df["savings"] = df["savings"].map(SAVINGS_MAP).fillna(0)
    df["class"] = df["class"].map({1: "good", 2: "bad"})

    # Documentacion simulada: buena historia + empleo estable = docs completos
    df["id_verificado"] = True
    df["comprobante_ingresos"] = df["employment"] >= 1
    df["referencias"] = df["credit_history"] >= 0.5

    df.to_csv(out_path, index=False)
    print(f"Procesado: {len(df)} registros → {out_path}")
    return df


if __name__ == "__main__":
    preprocess()

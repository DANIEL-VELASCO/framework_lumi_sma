from __future__ import annotations


def compute_debt_ratio(monthly_income: float, existing_debt_monthly: float) -> float:
    """Returns ratio deuda/ingreso clamped to [0, 1]."""
    if monthly_income <= 0:
        return 1.0
    return round(min(existing_debt_monthly / monthly_income, 1.0), 4)


def normalize_income(raw_income: float) -> float:
    """Pass-through — income is used directly in USD."""
    return float(raw_income)

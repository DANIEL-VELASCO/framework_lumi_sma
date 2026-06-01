from __future__ import annotations


def compute_credit_score(client_data: dict) -> float:
    """
    Computes a normalized credit score [0, 1] from raw client data.
    Used by the Evaluator to set historial_crediticio belief.
    """
    score = 0.0
    weights = 0.0

    if "credit_history" in client_data:
        score += client_data["credit_history"] * 0.4
        weights += 0.4

    if "num_credits" in client_data:
        nc = min(client_data["num_credits"] / 5.0, 1.0)
        score += nc * 0.2
        weights += 0.2

    if "savings" in client_data:
        sv = min(client_data["savings"] / 5000.0, 1.0)
        score += sv * 0.2
        weights += 0.2

    if "employment_duration" in client_data:
        ed = min(client_data["employment_duration"] / 10.0, 1.0)
        score += ed * 0.2
        weights += 0.2

    return round(score / weights, 4) if weights > 0 else 0.5

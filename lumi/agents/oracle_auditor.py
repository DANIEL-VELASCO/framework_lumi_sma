from __future__ import annotations
from lumi.core.intention import Intention

VALID_INTENTIONS = {"aprobar", "aprobar_condicional", "solicitar_documentos", "rechazar", "revisar_manualmente"}
REQUIRED_FIELDS = ["id", "name", "rationale", "steps", "expected_outcome"]
MIN_STEPS = 2
MAX_STEPS = 8


class OracleAuditor:
    """Validates the high-level plan produced by the Oracle."""

    def validate(self, intention: Intention) -> tuple[bool, list[str]]:
        errors = []

        if not intention.name or intention.name not in VALID_INTENTIONS:
            errors.append(f"Invalid intention name: '{intention.name}'. Must be one of {VALID_INTENTIONS}")

        if not intention.rationale or len(intention.rationale.strip()) < 10:
            errors.append("Rationale is missing or too short.")

        if not intention.steps:
            errors.append("Plan has no steps.")
        elif len(intention.steps) < MIN_STEPS:
            errors.append(f"Plan needs at least {MIN_STEPS} steps, got {len(intention.steps)}.")
        elif len(intention.steps) > MAX_STEPS:
            errors.append(f"Plan exceeds max {MAX_STEPS} steps.")

        if not intention.expected_outcome:
            errors.append("Expected outcome is missing.")

        return len(errors) == 0, errors

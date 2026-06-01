from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum


class IntentionStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass
class Intention:
    id: str
    name: str
    rationale: str
    steps: list[str]
    expected_outcome: str
    status: IntentionStatus = IntentionStatus.PENDING
    result: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "rationale": self.rationale,
            "steps": self.steps,
            "expected_outcome": self.expected_outcome,
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Intention":
        extra = {
            k: v for k, v in data.items()
            if k not in ("id", "intention", "name", "rationale", "steps", "expected_outcome", "status")
        }
        obj = cls(
            id=data.get("id", "I1"),
            name=data.get("intention", data.get("name", "unnamed")),
            rationale=data.get("rationale", ""),
            steps=data.get("steps", []),
            expected_outcome=data.get("expected_outcome", ""),
        )
        obj.result = extra
        return obj

from __future__ import annotations
from lumi.planning.fbt import FBT
from lumi.planning.nodes import NodeResult


class Sentinel:
    """
    Manages execution flow of an FBT.
    Monitors progress and triggers replanning if success falls below threshold.
    """

    def __init__(self, success_threshold: float = 0.4):
        self.threshold = success_threshold
        self.execution_log: list[str] = []

    def run(self, fbt: FBT, context: dict) -> tuple[NodeResult, bool]:
        result = fbt.execute(context)
        self.execution_log.append(result.log)
        needs_replan = result.success < self.threshold
        return result, needs_replan

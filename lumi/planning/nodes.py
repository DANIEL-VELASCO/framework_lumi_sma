from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class NodeResult:
    success: float       # fuzzy degree [0, 1]
    output: dict = field(default_factory=dict)
    log: str = ""


class FBTNode(ABC):
    def __init__(self, name: str):
        self.name = name
        self.children: list[FBTNode] = []

    def add_child(self, node: FBTNode) -> "FBTNode":
        self.children.append(node)
        return self

    @abstractmethod
    def tick(self, context: dict) -> NodeResult:
        ...


class SequenceNode(FBTNode):
    """AND-like: aggregates children with t-norm (product). Stops on first failure (< threshold)."""

    def __init__(self, name: str, threshold: float = 0.3, tnorm: Callable = lambda a, b: a * b):
        super().__init__(name)
        self.threshold = threshold
        self._tnorm = tnorm

    def tick(self, context: dict) -> NodeResult:
        result = 1.0
        logs = []
        combined_output = {}
        for child in self.children:
            r = child.tick(context)
            logs.append(f"{child.name}: {r.success:.3f}")
            combined_output.update(r.output)
            result = self._tnorm(result, r.success)
            if result < self.threshold:
                return NodeResult(success=result, output=combined_output,
                                  log=f"[SEQ:{self.name}] STOPPED early → " + ", ".join(logs))
        return NodeResult(success=result, output=combined_output,
                          log=f"[SEQ:{self.name}] " + ", ".join(logs))


class SelectorNode(FBTNode):
    """OR-like: aggregates children with t-conorm (max). Returns highest success."""

    def tick(self, context: dict) -> NodeResult:
        best = NodeResult(success=0.0, output={"decision": "REVISION_MANUAL"}, log="")
        logs = []
        for child in self.children:
            r = child.tick(context)
            logs.append(f"{child.name}: {r.success:.3f}")
            if r.success > best.success:
                best = r
        best.log = f"[SEL:{self.name}] " + ", ".join(logs)
        return best


class ConditionNode(FBTNode):
    """Evaluates a fuzzy condition from context. Returns its membership degree."""

    def __init__(self, name: str, eval_fn: Callable[[dict], float]):
        super().__init__(name)
        self._eval = eval_fn

    def tick(self, context: dict) -> NodeResult:
        degree = round(self._eval(context), 4)
        return NodeResult(success=degree, log=f"[COND:{self.name}]={degree:.3f}")


class ActionNode(FBTNode):
    """Executes an action and returns a fuzzy outcome."""

    def __init__(self, name: str, action_fn: Callable[[dict], NodeResult]):
        super().__init__(name)
        self._action = action_fn

    def tick(self, context: dict) -> NodeResult:
        result = self._action(context)
        result.log = f"[ACT:{self.name}] " + result.log
        return result

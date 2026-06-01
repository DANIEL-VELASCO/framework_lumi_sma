from __future__ import annotations
from lumi.planning.fbt import FBT
from lumi.planning.nodes import SequenceNode, SelectorNode, ConditionNode, ActionNode


MAX_DEPTH = 5
MIN_LEAVES = 1


def _count_depth(node, current=0) -> int:
    if not node.children:
        return current
    return max(_count_depth(c, current + 1) for c in node.children)


def _count_leaves(node) -> int:
    if not node.children:
        return 1
    return sum(_count_leaves(c) for c in node.children)


class CrafterAuditor:
    """Validates structural consistency of the generated FBT."""

    def validate(self, fbt: FBT) -> tuple[bool, list[str]]:
        errors = []

        depth = _count_depth(fbt.root)
        if depth > MAX_DEPTH:
            errors.append(f"FBT depth {depth} exceeds max {MAX_DEPTH}.")

        leaves = _count_leaves(fbt.root)
        if leaves < MIN_LEAVES:
            errors.append(f"FBT has only {leaves} leaf node(s), need at least {MIN_LEAVES}.")

        has_action = self._has_node_type(fbt.root, ActionNode)
        if not has_action:
            errors.append("FBT has no ActionNode — cannot produce a decision.")

        return len(errors) == 0, errors

    def _has_node_type(self, node, node_type) -> bool:
        if isinstance(node, node_type):
            return True
        return any(self._has_node_type(c, node_type) for c in node.children)

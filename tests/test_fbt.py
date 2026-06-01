import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from lumi.planning.nodes import SequenceNode, SelectorNode, ConditionNode, ActionNode, NodeResult


def always_success(_ctx):
    return NodeResult(success=1.0, log="ok")


def always_fail(_ctx):
    return NodeResult(success=0.0, log="fail")


def partial(_ctx):
    return NodeResult(success=0.6, log="partial")


def test_sequence_all_success():
    root = SequenceNode("root")
    root.add_child(ActionNode("a1", always_success))
    root.add_child(ActionNode("a2", always_success))
    result = root.tick({})
    assert result.success == pytest.approx(1.0)


def test_sequence_stops_on_fail():
    root = SequenceNode("root", threshold=0.3)
    root.add_child(ActionNode("a1", always_success))
    root.add_child(ActionNode("a2", always_fail))
    root.add_child(ActionNode("a3", always_success))
    result = root.tick({})
    assert result.success == pytest.approx(0.0)


def test_selector_picks_best():
    root = SelectorNode("root")
    root.add_child(ActionNode("low", always_fail))
    root.add_child(ActionNode("high", always_success))
    result = root.tick({})
    assert result.success == pytest.approx(1.0)


def test_condition_node():
    node = ConditionNode("check", lambda ctx: ctx.get("score", 0.0))
    result = node.tick({"score": 0.75})
    assert result.success == pytest.approx(0.75)


def test_sequence_product_tnorm():
    root = SequenceNode("root")
    root.add_child(ConditionNode("c1", lambda ctx: 0.8))
    root.add_child(ConditionNode("c2", lambda ctx: 0.5))
    result = root.tick({})
    assert result.success == pytest.approx(0.8 * 0.5, abs=1e-4)

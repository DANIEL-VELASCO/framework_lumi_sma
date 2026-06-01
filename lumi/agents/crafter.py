from __future__ import annotations
from lumi.core.belief import BeliefBase
from lumi.core.intention import Intention
from lumi.planning.fbt import FBT, build_fbt_for_intention


class Crafter:
    """Constructs a Fuzzy Behavior Tree for the selected intention."""

    def build(self, intention: Intention, beliefs: BeliefBase) -> FBT:
        root = build_fbt_for_intention(intention, beliefs)
        return FBT(root=root, intention=intention)

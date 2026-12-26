from gymnasium import spaces

from thoth.core.graph_spec import GraphSpec
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS
from toychase.cell_feature import CellFeature
from toychase.runner_view import RunnerView
from toychase.toy_board import NODES
from toychase.toy_cells import cellsSpace, pieces
from toychase.toy_graph import actorGraph
from toychase.toy_side import ToySide


@ACTOR_REPRESENTATIONS.register(ToySide.runner, DEFAULT_REPRESENTATION)
class RunnerRepresentation:
    """The runner's own observation (toy_cells.py), its home marked; a move per
    node, in the game's numbering."""

    reads: frozenset[str] = frozenset()

    def observationSpace(self) -> spaces.Dict:
        return cellsSpace()

    def actionCount(self) -> int:
        return NODES

    def observation(self, view: RunnerView) -> dict:
        cells = pieces(view.own, view.other)
        cells[view.home, CellFeature.home] = 1
        return {"cells": cells, "globals": view.clock}

    def actions(self, view: RunnerView, legal: list[int]) -> dict[int, int]:
        return {action: action for action in legal}

    def graph(self) -> GraphSpec:
        return actorGraph()

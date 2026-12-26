from gymnasium import spaces

from thoth.core.graph_spec import GraphSpec
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS
from toychase.cell_feature import CellFeature
from toychase.chaser_view import ChaserView
from toychase.toy_board import NODES
from toychase.toy_cells import cellsSpace, pieces
from toychase.toy_env import TRAIL, TRAIL_LENGTH
from toychase.toy_graph import actorGraph
from toychase.toy_side import ToySide


@ACTOR_REPRESENTATIONS.register(ToySide.chaser, DEFAULT_REPRESENTATION)
class ChaserRepresentation:
    """The chaser's own observation (toy_cells.py), the runner's trail fading
    with age; a move per node, in the game's numbering. It reads the trail,
    so the env keeps it."""

    reads: frozenset[str] = frozenset({TRAIL})

    def observationSpace(self) -> spaces.Dict:
        return cellsSpace()

    def actionCount(self) -> int:
        return NODES

    def observation(self, view: ChaserView) -> dict:
        cells = pieces(view.own, view.other)
        for age, node in enumerate(view.trail):
            cells[node, CellFeature.trail] = 1 - age / TRAIL_LENGTH
        return {"cells": cells, "globals": view.clock}

    def actions(self, view: ChaserView, legal: list[int]) -> dict[int, int]:
        return {action: action for action in legal}

    def graph(self) -> GraphSpec:
        return actorGraph()

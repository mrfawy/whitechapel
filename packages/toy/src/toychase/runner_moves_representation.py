import numpy as np
from gymnasium import spaces

from thoth.core.representation_registry import ACTOR_REPRESENTATIONS
from toychase.runner_view import RunnerView
from toychase.toy_board import DISTANCES, LONGEST, NODES, neighbours
from toychase.toy_cells import CLOCK
from toychase.toy_side import ToySide

MOVES = "moves"  # the observation's part: a row per move
STAY_AND_LINKS = 1 + max(len(neighbours(node)) for node in range(NODES))  # the most moves a runner has
MOVE_FEATURES = 3  # whether the move is legal, and where it leads: its distance to the chaser, to home


@ACTOR_REPRESENTATIONS.register(ToySide.runner, "moves")
class RunnerMovesRepresentation:
    """The runner as its moves, not the board: a choice per move from where it
    stands (staying, then its links in order), each described by where it leads
    (its distances to the chaser and to home, over the longest path). A flat
    observation, with no graph, whose choices are numbered unlike the game's
    actions: the toy's other way of modelling the runner."""

    reads: frozenset[str] = frozenset()

    def observationSpace(self) -> spaces.Dict:
        return spaces.Dict(
            {
                MOVES: spaces.Box(0, 1, (STAY_AND_LINKS, MOVE_FEATURES), np.float32),
                "globals": spaces.Box(0, 1, (CLOCK,), np.float32),
            }
        )

    def actionCount(self) -> int:
        return STAY_AND_LINKS

    def observation(self, view: RunnerView) -> dict:
        moves = np.zeros((STAY_AND_LINKS, MOVE_FEATURES), np.float32)
        for choice, node in enumerate(_destinations(view)):
            moves[choice] = (1, DISTANCES[node][view.other] / LONGEST, DISTANCES[node][view.home] / LONGEST)
        return {MOVES: moves, "globals": view.clock}

    def actions(self, view: RunnerView, legal: list[int]) -> dict[int, int]:
        return {choice: node for choice, node in enumerate(_destinations(view)) if node in legal}


def _destinations(view: RunnerView) -> tuple[int, ...]:
    """Where each of the runner's moves leads: staying, then its links."""
    return (view.own, *neighbours(view.own))

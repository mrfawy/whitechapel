from gymnasium import spaces

from thoth.core.graph_spec import GraphSpec
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS
from whitechapel.env.rl.board_encoding import encoding
from whitechapel.env.rl.graph import actorGraph
from whitechapel.env.rl.observations.jack_observation import JackObservation
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.views.jack_view import JackView


@ACTOR_REPRESENTATIONS.register(Side.jack, DEFAULT_REPRESENTATION)
class JackRepresentation:
    """Jack's own observation (observations/jack_observation.py: what a Jack
    player sees, per spot and crossing), his actions in the game's numbering
    (env/rl/encoding.py), and the board's graph."""

    reads: frozenset[str] = frozenset()

    def __init__(self):
        self.observations = JackObservation(encoding().board)

    def observationSpace(self) -> spaces.Dict:
        return self.observations.space()

    def actionCount(self) -> int:
        return encoding().jack.size

    def observation(self, view: JackView) -> dict:
        return self.observations.observe(view)

    def actions(self, view: JackView, legal: list[int]) -> dict[int, int]:
        return {action: action for action in legal}

    def graph(self) -> GraphSpec:
        return actorGraph(Side.jack)

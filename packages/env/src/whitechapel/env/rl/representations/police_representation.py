from gymnasium import spaces

from thoth.core.graph_spec import GraphSpec
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS
from whitechapel.env.rl.board_encoding import encoding
from whitechapel.env.rl.graph import actorGraph
from whitechapel.env.rl.observations.police_observation import PoliceObservation
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.views.police_view import PoliceView


@ACTOR_REPRESENTATIONS.register(Side.police, DEFAULT_REPRESENTATION)
class PoliceRepresentation:
    """The police's own observation (observations/police_observation.py: the
    public record and their belief, per spot and crossing), their actions in the
    game's numbering (env/rl/encoding.py), and the board's graph. It reads the
    belief, so the env runs it."""

    reads: frozenset[str] = frozenset({BELIEF})

    def __init__(self):
        self.observations = PoliceObservation(encoding().board)

    def observationSpace(self) -> spaces.Dict:
        return self.observations.space()

    def actionCount(self) -> int:
        return encoding().police.size

    def observation(self, view: PoliceView) -> dict:
        return self.observations.observe(view)

    def actions(self, view: PoliceView, legal: list[int]) -> dict[int, int]:
        return {action: action for action in legal}

    def graph(self) -> GraphSpec:
        return actorGraph(Side.police)

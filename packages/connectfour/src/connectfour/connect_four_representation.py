from functools import cache

from gymnasium import spaces
from pettingzoo.classic.connect_four.connect_four import raw_env

from connectfour.connect_four_env import BOARD, PETTINGZOO_BOARD, SEATS
from connectfour.connect_four_view import ConnectFourView
from thoth.core.actor_observation_critic import ActorObservationCritic
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS, CRITIC_REPRESENTATIONS

COLUMNS = 7


@ACTOR_REPRESENTATIONS.register(SEATS[0], DEFAULT_REPRESENTATION)
@ACTOR_REPRESENTATIONS.register(SEATS[1], DEFAULT_REPRESENTATION)
class ConnectFourRepresentation:
    """Connect Four's own observation, PettingZoo's: {"board": (6, 7, 2)} from the
    seat's point of view, so either seat sees the board alike; a column to drop
    a piece in, in the game's numbering. Its critic reads the same
    (core/actor_observation_critic.py): the game has nothing hidden."""

    reads: frozenset[str] = frozenset()

    def observationSpace(self) -> spaces.Dict:
        return spaces.Dict({BOARD: boardSpace()})

    def actionCount(self) -> int:
        return COLUMNS

    def observation(self, view: ConnectFourView) -> dict:
        return {BOARD: view.board}

    def actions(self, view: ConnectFourView, legal: list[int]) -> dict[int, int]:
        return {action: action for action in legal}


@cache
def boardSpace() -> spaces.Space:
    """PettingZoo's space of the board."""
    pettingZoo = raw_env()
    played = pettingZoo.observation_space(pettingZoo.possible_agents[0])
    if not isinstance(played, spaces.Dict):
        raise TypeError("PettingZoo's Connect Four was expected to have dict observations")
    return played[PETTINGZOO_BOARD]


for seat in SEATS:
    CRITIC_REPRESENTATIONS.register(seat, DEFAULT_REPRESENTATION)(ActorObservationCritic)

from whitechapel.core.game_registry import GAMES
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.core.warm_up import WarmUp
from whitechapel.toy.connect_four.connect_four_env import SEATS, ConnectFourEnv
from whitechapel.toy.connect_four.connect_four_graph import graphSpec
from whitechapel.toy.connect_four.connect_four_rewards import ConnectFourRewards
from whitechapel.toy.connect_four.connect_four_seat import ConnectFourSeat

GAME_EPISODE = "game"  # the one episode: a whole game
WARM_UP = WarmUp(decisions=400)


@GAMES.register
class ConnectFourGame:
    """Connect Four as the trainer sees it (core.game.Game): symmetric, so one
    population plays both seats; one episode, the whole game; learners measured
    by their win rate, a draw counting half."""

    name = "connect_four"
    sides: tuple[ConnectFourSeat, ConnectFourSeat] = SEATS
    symmetric = True
    episodes: tuple[str, ...] = (GAME_EPISODE,)
    metrics: tuple[str, ...] = (WIN,)

    def side(self, name: str) -> ConnectFourSeat:
        return ConnectFourSeat(name)

    def warmUp(self, side: Side) -> WarmUp:
        return WARM_UP

    def observationReads(self, side: Side) -> frozenset[str]:
        return frozenset()

    def graph(self, side: Side) -> GraphSpec:
        return graphSpec()

    def defaultRewards(self) -> ConnectFourRewards:
        return ConnectFourRewards()

    def actionKind(self, env: TurnBasedEnv, side: Side, action: int) -> str:
        """Every move drops a disc."""
        return "drop"

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> ConnectFourEnv:
        if rewards is not None and not isinstance(rewards, ConnectFourRewards):
            raise TypeError(f"Connect Four's rewards are ConnectFourRewards, not {type(rewards).__name__}")
        if episode != GAME_EPISODE:
            raise ValueError(f"no episode {episode!r}; Connect Four has only {GAME_EPISODE!r}")
        return ConnectFourEnv(rewards)

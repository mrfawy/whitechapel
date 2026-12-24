from collections.abc import Callable, Mapping
from typing import Any

from pettingzoo.utils.wrappers import BaseWrapper

from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.telemetry.decision_row import DecisionRow
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.open_game import OpenGame
from whitechapel.telemetry.trace import Trace


class Recorder(BaseWrapper):
    """A game's environment (a TurnBasedEnv) that records its games as they
    pass, into `trace` (doc/telemetry.md): what a replay can't rebuild, and
    no more. At a reset the game's seed (`TurnBasedEnv.gameSeed()`), at every
    step the side to move and its action, and once the game is over the
    winner and each side's player, which `players` names when the game ends
    (a mix draws its player once the game has started).

    It only reads, and only those: the game, its random numbers and its state
    are the env's alone, so a game plays the same with a recorder or without.
    Every other name is the env's (PettingZoo's wrapper passes it on); players
    act on the env itself (`recorded`). A game a reset cuts short leaves no
    rows: a trace holds finished games only."""

    def __init__(self, env: TurnBasedEnv, game: Game, episode: str, players: Callable[[], Mapping[str, str]]):
        super().__init__(env)
        self.recorded = env
        self.trace = Trace.of("", game)
        # private: the wrapper passes every other name on to the env, which may have an `episode` of its own
        self._episode, self._players = episode, players
        self._playing: OpenGame | None = None

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> None:
        self.recorded.reset(seed=seed, options=options)
        self._playing = OpenGame(self.recorded.gameSeed())

    def step(self, action: Any) -> None:
        env, playing = self.recorded, self._playing
        side = env.agent_selection
        if playing is None or env.terminations[side] or env.truncations[side]:
            env.step(action)  # a game it didn't see start, or PettingZoo's step of a side that is done
            return
        env.step(action)  # first: an illegal action raises, and isn't recorded
        playing.moves.append((side.value, int(action)))
        if all(env.terminations.values()):
            self._finish(playing)

    def _finish(self, playing: OpenGame) -> None:
        """The game just ended: its rows into the trace."""
        env, number = self.recorded, self.trace.nextGame
        end = env.infos[env.possible_agents[0]][EPISODE_END]
        row = GameRow(self.trace.name, number, playing.seed, self._episode, dict(self._players()), end.winner.value)
        moves = [DecisionRow(number, step, side, action) for step, (side, action) in enumerate(playing.moves)]
        self.trace.add(row, moves)
        self._playing = None

import random
from typing import Any

import numpy as np

from whitechapel.core.side import Side
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.trace import Trace

RECORDED = "recorded"  # its name: the moves are the trace's, whoever played them


class RecordedPolicy:
    """One side of a traced game played again as it was (a core Policy): the
    side's recorded moves, in their order, one per decision it is asked for.

    It plays in whatever drives the game (the game's env, a play session's
    view): all it reads is the side to move and the legal actions
    (`sideToMove()`, `legalActions()`), so it knows no game. Before each move
    it checks that the game is where the trace was: its side to move, and the
    recorded move legal there. Where it isn't, the code plays another game
    than the one recorded (a rule or a draw changed without `Game.version`),
    and it raises ValueError naming the game and the step."""

    def __init__(self, side: Side, trace: Trace, game: GameRow):
        self._side, self.trace, self.game = side, trace.name, game.game
        self.spec = game.players.get(side.value, "")  # who played the side when it was recorded
        self.moves = [decision for decision in trace.decisionsOf(game) if decision.side == side.value]
        self.played = 0  # the moves played so far this game

    @property
    def side(self) -> Side:
        return self._side

    @property
    def reads(self) -> frozenset[str]:
        """Nothing: the moves are recorded."""
        return frozenset()

    @property
    def name(self) -> str:
        return RECORDED

    @property
    def label(self) -> str:
        return f"{self.spec}, as recorded in game {self.game} of {self.trace}"

    def startEpisode(self, rng: random.Random) -> None:
        """The game played again from its first move."""
        self.played = 0

    def act(self, env: Any, rng: random.Random) -> int:
        """The side's next recorded move, checked; the one after it next time."""
        action = self._next(env)
        self.played += 1
        return action

    def topActions(self, env: Any, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """The next recorded move, the one move it would play, with no probability."""
        return [(self._next(env), None)]

    def auxiliary(self, env: Any) -> dict[str, np.ndarray]:
        """Nothing: the moves are recorded, not predicted."""
        return {}

    def _next(self, env: Any) -> int:
        """The next recorded move, if the game is where the trace was when it was played."""
        if self.played >= len(self.moves):
            raise ValueError(
                f"trace {self.trace} doesn't replay on this code: game {self.game} goes on "
                f"after the {len(self.moves)} moves recorded for {self.side.value}"
            )
        move = self.moves[self.played]
        if env.sideToMove().value != self.side.value:
            raise self._diverged(move.step, f"{env.sideToMove().value} is to move, not {self.side.value}")
        if move.action not in env.legalActions():
            raise self._diverged(move.step, f"{self.side.value}'s recorded move {move.action} isn't legal there")
        return move.action

    def _diverged(self, step: int, why: str) -> ValueError:
        return ValueError(f"trace {self.trace} doesn't replay on this code: game {self.game}, step {step}: {why}")

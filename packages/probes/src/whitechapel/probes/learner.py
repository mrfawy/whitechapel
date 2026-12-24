from dataclasses import dataclass

from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.telemetry.trace import Trace


@dataclass(frozen=True)
class Learner:
    """The side a trace's probes measure, and its player: the side whose one
    player played every game of the trace (a run's evaluation: the run's
    network, against its eval opponents in turn). When both sides kept one
    player throughout (an evaluation against one opponent), it is the side
    whose player is a checkpoint, if only one is."""

    side: Side
    spec: str

    @classmethod
    def of(cls, trace: Trace, game: Game) -> "Learner":
        """The trace's learner; ValueError for a trace that has none."""
        steady = [cls(side, spec) for side in game.sides if (spec := _onePlayer(trace, side))]
        if not steady:
            raise ValueError(f"trace {trace.name} has no learner: no side has one player in every game")
        if len(steady) == 1:
            return steady[0]
        checkpoints = [learner for learner in steady if isCheckpoint(learner.spec)]
        if len(checkpoints) == 1:
            return checkpoints[0]
        raise ValueError(
            f"trace {trace.name} has no learner: both sides have one player in every game, "
            "and both or neither are checkpoints"
        )


def _onePlayer(trace: Trace, side: Side) -> str:
    """The side's player if one played every game of the trace, else ""."""
    specs = {game.players.get(side.value, "") for game in trace.games}
    return specs.pop() if len(specs) == 1 else ""

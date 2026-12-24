from collections.abc import Sequence
from dataclasses import dataclass

from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.telemetry.evaluation_names import playedEvaluation
from whitechapel.telemetry.trace import Trace


@dataclass(frozen=True)
class Learner:
    """The side a trace's probes measure, and its player: the side whose one
    player played every game of the trace (a run's evaluation: the run's
    network, against its eval opponents in turn). When both sides kept one
    player throughout (an evaluation against one opponent), it is the side
    whose player is a checkpoint, if only one is, or else the side whose
    checkpoint is the network of the evaluation the trace is
    (telemetry/evaluation_names.py: a main exploiter's evaluation against the
    other side's main, two networks)."""

    side: Side
    spec: str

    @classmethod
    def of(cls, trace: Trace, game: Game) -> "Learner":
        """The trace's learner; ValueError for a trace that has none."""
        steady = [cls(side, spec) for side in game.sides if (spec := _onePlayer(trace, side))]
        if not steady:
            raise ValueError(f"trace {trace.name} has no learner: no side has one player in every game")
        for narrowed in _narrowed(steady, trace.name):
            if len(narrowed) == 1:
                return narrowed[0]
        raise ValueError(
            f"trace {trace.name} has no learner: both sides have one player in every game, "
            "both or neither are checkpoints, and neither is the trace's evaluation's network"
        )


def _narrowed(steady: Sequence[Learner], trace: str) -> tuple[Sequence[Learner], ...]:
    """The sides that kept one player, then those of them whose player is a
    checkpoint, then those whose checkpoint is the evaluation's network."""
    checkpoints = [learner for learner in steady if isCheckpoint(learner.spec)]
    return steady, checkpoints, [learner for learner in checkpoints if playedEvaluation(learner.spec, trace)]


def _onePlayer(trace: Trace, side: Side) -> str:
    """The side's player if one played every game of the trace, else ""."""
    specs = {game.players.get(side.value, "") for game in trace.games}
    return specs.pop() if len(specs) == 1 else ""

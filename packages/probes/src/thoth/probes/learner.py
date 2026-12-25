from collections.abc import Sequence
from dataclasses import dataclass, field

from thoth.agents.spec import isCheckpoint
from thoth.core.game import Game
from thoth.core.side import Side
from thoth.telemetry.evaluation_names import playedEvaluation
from thoth.telemetry.game_row import GameRow
from thoth.telemetry.trace import Trace


@dataclass(frozen=True)
class Learner:
    """The player a trace's probes measure, and its side: the side whose one
    player played every game of the trace (a run's evaluation: the run's
    network, against its eval opponents in turn). When both sides kept one
    player throughout (an evaluation against one opponent), it is the side
    whose player is a checkpoint, if only one is, or else the side whose
    checkpoint is the network of the evaluation the trace is
    (telemetry/evaluation_names.py: a main exploiter's evaluation against the
    other side's main, two networks).

    In a symmetric game it is the player (its spec) that played every game,
    in whichever seat (a run's evaluation takes both), narrowed the same way;
    `side` is then the game's first seat, and `seats` its seat in each game,
    by the game's number (`seatIn`)."""

    side: Side
    spec: str
    seats: dict[int, Side] = field(default_factory=dict)

    def seatIn(self, game: GameRow) -> Side:
        """The seat the learner played in the traced game: its side, unless the game's seats changed."""
        return self.seats.get(game.game, self.side)

    @classmethod
    def of(cls, trace: Trace, game: Game) -> "Learner":
        """The trace's learner; ValueError for a trace that has none."""
        if game.symmetric:
            return cls._seated(trace, game)
        steady = [cls(side, spec) for side in game.sides if (spec := _onePlayer(trace, side))]
        if not steady:
            raise ValueError(f"trace {trace.name} has no learner: no side has one player in every game")
        return _narrowedToOne(steady, trace.name)

    @classmethod
    def _seated(cls, trace: Trace, game: Game) -> "Learner":
        """A symmetric game's learner: the one spec in every game, in either seat."""
        everywhere = set.intersection(*(set(row.players.values()) for row in trace.games)) if trace.games else set()
        if not everywhere:
            raise ValueError(f"trace {trace.name} has no learner: no player played every game")
        spec = _narrowedToOne([cls(game.sides[0], spec) for spec in sorted(everywhere)], trace.name).spec
        return cls(game.sides[0], spec, {row.game: _seatOf(row, spec, game, trace.name) for row in trace.games})


def _narrowedToOne(steady: Sequence[Learner], trace: str) -> Learner:
    """The one learner left by narrowing (`_narrowed`); ValueError when none is."""
    for narrowed in _narrowed(steady, trace):
        if len(narrowed) == 1:
            return narrowed[0]
    raise ValueError(
        f"trace {trace} has no learner: both sides have one player in every game, "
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


def _seatOf(row: GameRow, spec: str, game: Game, trace: str) -> Side:
    """The one seat `spec` played in the game; ValueError when it played both (no learner to tell apart)."""
    seats = [seat for seat in game.sides if row.players.get(seat.value) == spec]
    if len(seats) != 1:
        raise ValueError(f"trace {trace} has no learner: {spec} played both seats of game {row.game}")
    return seats[0]

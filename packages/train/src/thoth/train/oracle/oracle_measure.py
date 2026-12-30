from thoth.agents import makePolicy
from thoth.core.game import Game
from thoth.core.oracle_registry import ORACLES
from thoth.core.policy import Policy
from thoth.core.seats import seatsOf
from thoth.core.side import Side
from thoth.train.benchmark.benchmark_ruler import seedOf
from thoth.train.matches.matches import play
from thoth.train.oracle.oracle_settings import OracleSettings
from thoth.train.oracle.seat_measurement import SeatMeasurement
from thoth.train.tally import Tally

AGENT, CEILING = "agent", "perfect play"  # what a match's seeds are drawn from, besides its seat


def measureSeats(game: Game, spec: str, side: Side, settings: OracleSettings) -> tuple[SeatMeasurement, ...]:
    """Every seat a player of `side` plays (core/seats.py), measured against
    the other seat's oracle; ValueError when no seat it plays has an oracle
    against it, so there is nothing to measure."""
    seats = seatsOf(game, side)
    if all(ORACLES.oracle(seat.opponent) is None for seat in seats):
        rivals = " or ".join(seat.opponent.value for seat in seats)
        raise ValueError(f"{game.name} has no {rivals} oracle: nothing to measure {side.value} against")
    return tuple(measuredSeat(game, spec, seat, settings) for seat in seats)


def measuredSeat(game: Game, spec: str, seat: Side, settings: OracleSettings) -> SeatMeasurement:
    """The agent in `seat` against the other seat's oracle, and the seat's own oracle against it."""
    rival = ORACLES.oracle(seat.opponent)
    if rival is None:
        return SeatMeasurement(seat, None, None, None)
    agent = _played(game, makePolicy(game, seat, spec), rival, settings.games, seedOf(game.name, seat.value, AGENT))
    own = ORACLES.oracle(seat)
    ceiling = None if own is None else _played(game, own, rival, settings.games, seedOf(game.name, seat.value, CEILING))
    return SeatMeasurement(seat, ORACLES.nameFor(seat.opponent), agent, ceiling)


def _played(game: Game, player: Policy, rival: Policy, games: int, seed: int) -> Tally:
    """`games` games of `player` in its seat against `rival` in the other, in the game's order of seats."""
    first, second = (player, rival) if player.side == game.sides[0] else (rival, player)
    return play(game, first, second, games, seed)

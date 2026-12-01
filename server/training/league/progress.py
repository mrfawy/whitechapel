"""The data behind the league's progress plots (doc/rl-review.md R6.4), from the registry.

- The Nash mix over time: per side, one row per generation (the mix it ended
  with) over every player id the side has had.
- Ratings by role: per side, every snapshot's rating now and its win rate
  against the other side's sensible bot.
The sensible bots are the reference: the evasive Jack and the heuristic police.
"""

from rl.side import Side
from training.league.models import PlayerKind
from training.league.rating_point import RatingPoint
from training.league.registry import Registry

SENSIBLE_BOT = {Side.jack: "evasive", Side.police: "heuristic"}


def nashRows(registry: Registry, side: Side) -> tuple[list[int], list[tuple[int, list[float]]]]:
    """The side's player ids (every one it has had, by id) and, per generation,
    its Nash mix over them: generation 0 is the mix the league started with
    (after the bootstrap), generation g the mix it ended with."""
    ids = [p.id for p in registry.players(side, activeOnly=False)]
    finished = [g.id for g in registry.generations(finishedOnly=True)]
    current = {p.id: p.weight for p in registry.players(side)}
    rows = []
    for g in [0, *finished]:
        mix = registry.startMix(g + 1) or (current if g == (finished[-1] if finished else 0) else {})
        if mix:
            rows.append((g, [mix.get(playerId, 0.0) for playerId in ids]))
    return ids, rows


def ratingPoints(registry: Registry, side: Side) -> list[RatingPoint]:
    """Every snapshot of the side, by when it joined."""
    bot = sensibleBot(registry, side.opponent)
    points = []
    for p in registry.players(side, activeOnly=False):
        if p.role is None or p.generation is None:
            continue
        points.append(RatingPoint(p.id, p.generation, p.role, p.rating, p.active, winRate(registry, p.id, bot)))
    return points


def sensibleBot(registry: Registry, side: Side) -> int | None:
    """The side's sensible bot's player id (None: it isn't in this league)."""
    return next(
        (p.id for p in registry.players(side) if p.kind == PlayerKind.bot and p.name == SENSIBLE_BOT[side]), None
    )


def botReference(registry: Registry, side: Side) -> tuple[float | None, float | None]:
    """The reference lines for the side: its sensible bot's rating, and its win
    rate against the other side's sensible bot."""
    bot = sensibleBot(registry, side)
    if bot is None:
        return None, None
    return registry.player(bot).rating, winRate(registry, bot, sensibleBot(registry, side.opponent))


def winRate(registry: Registry, playerId: int, opponentId: int | None) -> float | None:
    """`playerId`'s share of the games won against `opponentId` over all their matches (None: they never met)."""
    if opponentId is None:
        return None
    player = registry.player(playerId)
    jack, police = (playerId, opponentId) if player.side == Side.jack else (opponentId, playerId)
    games = won = 0
    for m in registry.matches():
        if (m.jackId, m.policeId) == (jack, police):
            games, won = games + m.games, won + m.jackWins
    if games == 0:
        return None
    return won / games if player.side == Side.jack else 1.0 - won / games

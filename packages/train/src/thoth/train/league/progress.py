"""The data behind the league's progress plots, from
the registry's records alone: does the league still learn, or has it stalled?

- Strength: each snapshot's win rate against a fixed pool, its rivals' pool
  (its config's: the other side's, or in a symmetric game its own
  population's), which never changes, so the yardstick never moves.
- Ratings: each snapshot's rating (the framework's one rating, fitted from
  every game the league has played), between the best of its own pool and
  its benchmark.
- The payoff table of the population.
"""

from thoth.core.game import Game
from thoth.core.seats import populations, rivalOf
from thoth.core.side import Side
from thoth.train.estimate import Estimate
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Player, PlayerKind, Role
from thoth.train.league.rating_point import RatingPoint
from thoth.train.league.registry import Registry
from thoth.train.league.strength_point import StrengthPoint
from thoth.train.win_record import WinRecord

SUMMARY_WINDOW = 3  # generations the verdict looks back over


def category(player: Player) -> str:
    """The pool's bots or checkpoints, or the snapshot's role."""
    if player.kind == PlayerKind.bot:
        return "bots"
    return player.role.value if player.role is not None else "checkpoints"


def pool(game: Game, registry: Registry, side: Side) -> list[Player]:
    """The fixed pool `side`'s players are measured against: its rivals' pool
    (bots, by name, and checkpoints, its config's when the league started)."""
    return [p for p in registry.population.players(rivalOf(game, side)) if category(p) in ("bots", "checkpoints")]


def strength(game: Game, registry: Registry, totals: MatchTotals, player: Player) -> StrengthPoint:
    """`player`'s results against its fixed pool."""
    record = sum(
        (totals.record(player.id, o.id) for o in pool(game, registry, game.side(player.side))), WinRecord(0, 0)
    )
    role = player.role or Role.main
    return StrengthPoint(player.id, player.generation or 0, role, record.wins, record.games)


def strengthPoints(game: Game, registry: Registry, side: Side) -> list[StrengthPoint]:
    """Every snapshot of the side against its fixed pool, oldest first."""
    totals = MatchTotals(registry.matches.all())
    return [
        strength(game, registry, totals, p)
        for p in registry.population.players(side)
        if p.role is not None and p.generation is not None
    ]


def ratingPoints(game: Game, registry: Registry, side: Side) -> list[RatingPoint]:
    """Every snapshot of the side by its rating (league_ratings.py), oldest first."""
    ratings = LeagueRatings.of(registry, populations(game)[0])
    points = []
    for p in registry.population.players(side):
        rating = ratings.rating(p)
        if p.role is not None and p.generation is not None and rating is not None:
            points.append(RatingPoint(p.id, p.generation, p.role, rating))
    return points


def poolBest(game: Game, registry: Registry, side: Side) -> tuple[Player, Estimate] | None:
    """The side's own pool player rated highest, with its rating (the ratings
    plot's lower line: what its scripted players and imports reach); None
    without a rated one."""
    ratings = LeagueRatings.of(registry, populations(game)[0])
    rated = [(p, r) for p in pool(game, registry, rivalOf(game, side)) if (r := ratings.rating(p)) is not None]
    return max(rated, key=lambda item: item[1].value, default=None)


def benchmarkRating(game: Game, registry: Registry, side: Side) -> tuple[str, Estimate] | None:
    """The side's benchmark (the one that played last) and its rating, fitted
    with the players' (the ratings plot's upper line); None without one."""
    name = registry.benchmarks.latest(side)
    if name is None:
        return None
    rating = LeagueRatings.of(registry, populations(game)[0]).benchmark(side, name)
    return (name, rating) if rating is not None else None


def newestLead(game: Game, registry: Registry, side: Side, generations: int) -> tuple[Estimate, Estimate, bool] | None:
    """The side's best rating among its snapshots of the last `generations`
    generations, the best among its older players (earlier snapshots, its
    pool), and whether the first is ahead beyond noise; None without both.
    The side has got stronger only when its newest players rate above its
    older ones."""
    split = _newestAndOlder(registry, side, generations)
    if split is None:
        return None
    ratings = LeagueRatings.of(registry, populations(game)[0])
    newest, older = (_bestRating(ratings, players) for players in split)
    if newest is None or older is None:
        return None
    return newest, older, newest.clearlyAbove(older)


def _bestRating(ratings: LeagueRatings, players: list[Player]) -> Estimate | None:
    """The highest rating among these players; None if none has played."""
    rated = [r for p in players if (r := ratings.rating(p)) is not None]
    return max(rated, key=lambda rating: rating.value, default=None)


def _newestAndOlder(registry: Registry, side: Side, generations: int) -> tuple[list[Player], list[Player]] | None:
    """The side's players of the last `generations` finished generations, and
    the others (earlier snapshots, its pool); None without a finished generation or without both."""
    finished = registry.generations.all(finishedOnly=True)
    if not finished:
        return None
    since = finished[-1].id - generations
    players = registry.population.players(side)
    newest = [p for p in players if p.generation is not None and p.generation > since]
    older = [p for p in players if p.generation is None or p.generation <= since]
    return (newest, older) if newest and older else None


def summary(game: Game, registry: Registry, window: int = SUMMARY_WINDOW) -> str:
    """Is the league still learning? Per side, the latest main against its fixed
    pool now and `window` generations earlier, whether its snapshots of the
    last `window` generations rate above its older players, and its
    benchmark's rating; then a verdict (`verdict`)."""
    lines, improving, ahead = _sideSummaries(game, registry, window)
    finished = len(registry.generations.all(finishedOnly=True))
    return "\n".join([*lines, f"verdict: {verdict(finished, window, improving, ahead)}"])


def stalling(game: Game, registry: Registry, window: int = SUMMARY_WINDOW) -> bool:
    """Whether the league's verdict is that it stalls (`verdict`): when a league stops."""
    _, improving, ahead = _sideSummaries(game, registry, window)
    return isStalling(len(registry.generations.all(finishedOnly=True)), window, improving, ahead)


def _sideSummaries(game: Game, registry: Registry, window: int) -> tuple[list[str], list[bool], list[bool]]:
    """Each side's summary line, whether each side's main rose beyond noise, and
    whether each side's newest players lead its older ones (the sides that can tell)."""
    lines, improving, ahead = [], [], []
    for side in populations(game):
        line, rose, leads = _sideSummary(game, registry, side, window)
        lines.append(line)
        improving += [rose] if rose is not None else []
        ahead += [leads] if leads is not None else []
    return lines, improving, ahead


def _sideSummary(game: Game, registry: Registry, side: Side, window: int) -> tuple[str, bool | None, bool | None]:
    """The side's summary line, whether its main rose beyond noise and whether its
    newest players lead its older ones (None: no main yet, or no lead to tell)."""
    mains = [p for p in strengthPoints(game, registry, side) if p.role == Role.main]
    if not mains:
        return f"{side.value}: no main yet", None, None
    now = mains[-1]
    then = next((p for p in reversed(mains) if p.generation <= now.generation - window), mains[0])
    rose = now.record.estimate().clearlyAbove(then.record.estimate())
    lead = newestLead(game, registry, side, window)
    line = (
        mainCell(side, now, then, rose=rose)
        + newestCell(window, lead)
        + benchmarkCell(side, benchmarkRating(game, registry, side))
    )
    return line, rose, lead[2] if lead is not None else None


def verdict(finished: int, window: int, improving: list[bool], ahead: list[bool]) -> str:
    """The stop rule in words: still learning while a main rises beyond
    noise or a side's newest players rate above its older ones."""
    if tooEarly(finished, window, improving):
        return f"too early to tell (fewer than {window + 1} generations)"
    if not isStalling(finished, window, improving, ahead):
        return "still learning"
    return f"stalling: no main rose beyond noise, and no side's last {window} generations rate above its older players"


def isStalling(finished: int, window: int, improving: list[bool], ahead: list[bool]) -> bool:
    """The stop rule: past the first `window` generations, no main rose beyond
    noise and no side's newest players rate above its older ones."""
    if tooEarly(finished, window, improving):
        return False
    return not any(improving) and not any(ahead)


def tooEarly(finished: int, window: int, improving: list[bool]) -> bool:
    """Whether the league is too young for a verdict: no more generations than its window, or no main yet."""
    return finished <= window or not improving


def mainCell(side: Side, now: StrengthPoint, then: StrengthPoint, *, rose: bool) -> str:
    """The summary's words on the side's latest main against its fixed pool, now and `window` generations earlier."""
    low, high = now.interval
    return (
        f"{side.value}: main against its fixed pool {now.rate:.0%} [{low:.0%}, {high:.0%}] in generation "
        f"{now.generation}, {then.rate:.0%} in generation {then.generation}"
        + (" (risen beyond noise)" if rose else " (no rise beyond noise)")
    )


def benchmarkCell(side: Side, benchmark: tuple[str, Estimate] | None) -> str:
    """The summary's words on the side's benchmark: the ceiling its players are measured against."""
    if benchmark is None:
        return ""
    name, rating = benchmark
    return f"; the {name} bot, which knows what {side.value} can't, rated {ratingText(rating)}"


def newestCell(window: int, lead: tuple[Estimate, Estimate, bool] | None) -> str:
    """The summary's words on the side's newest players against its older ones (newestLead), by rating."""
    if lead is None:
        return ""
    new, old, leads = lead
    return f"; best of the last {window} generations rated {ratingText(new)}, best older player {ratingText(old)}" + (
        " (ahead beyond noise)" if leads else " (level with it)"
    )

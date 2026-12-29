"""The data behind the league's progress plots, from
the registry's records alone: does the league still learn, or has it stalled?

- Strength: each snapshot's win rate against a fixed pool, its rivals' pool
  (its config's: the other side's, or in a symmetric game its own
  population's), which never changes, so the yardstick never moves. A weak
  pool is soon beaten every time, so it is plotted and never decides.
- Ratings: each snapshot's rating (the framework's one rating, fitted from
  every game the league has played), between the best of its own pool and
  its benchmark.
- The payoff table of the population.
- The verdict, by AlphaStar's measures of its main agents (Vinyals et al.
  2019): a main still learns while it rates above its older selves against
  everything it meets, or while its main exploiters win less against it. The
  league stops once neither holds: absolute strength is for a ruler held out
  of training (a study's benchmark), not for the league.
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
from thoth.train.league.side_progress import SideProgress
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


def mainLead(game: Game, registry: Registry, side: Side, generations: int) -> tuple[Estimate, Estimate, bool] | None:
    """The side's best main rating among the last `generations` generations',
    the best among its older mains, and whether the first is ahead beyond
    noise; None without both. A rating is fitted from every game the main
    played, its exploiters' among them, so a main that beats what it meets
    better than before rates above its older selves."""
    split = _newestAndOlderMains(registry, side, generations)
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


def _newestAndOlderMains(registry: Registry, side: Side, generations: int) -> tuple[list[Player], list[Player]] | None:
    """The side's mains of the last `generations` finished generations, and
    its older mains; None without a finished generation or without both."""
    finished = registry.generations.all(finishedOnly=True)
    if not finished:
        return None
    since = finished[-1].id - generations
    mains = _mainsByGeneration(registry, side)
    newest = [main for generation, main in mains if generation > since]
    older = [main for generation, main in mains if generation <= since]
    return (newest, older) if newest and older else None


def _mainsByGeneration(registry: Registry, side: Side) -> list[tuple[int, Player]]:
    """The side's mains, each with the generation that made it."""
    mains = [p for p in registry.population.players(side) if p.role == Role.main]
    return [(main.generation, main) for main in mains if main.generation is not None]


def exploitersFall(
    game: Game, registry: Registry, side: Side, generations: int
) -> tuple[WinRecord, WinRecord, bool] | None:
    """The main exploiters' wins against the side's main in their checks of the
    last `generations` generations, in the `generations` before, and whether
    they fell beyond noise; None before both have checks. A main exploiter
    resets and trains again, so its wins are taken over a window: a main
    that learns what its exploiters find leaves them less to win."""
    finished = registry.generations.all(finishedOnly=True)
    if len(finished) < 2 * generations:
        return None
    since = finished[-1].id - generations
    checks = exploiterChecks(game, registry, side)
    recent = sum((record for generation, record in checks if generation > since), WinRecord(0, 0))
    start = since - generations
    before = sum((record for generation, record in checks if start < generation <= since), WinRecord(0, 0))
    if not recent.games or not before.games:
        return None
    return recent, before, before.estimate().clearlyAbove(recent.estimate())


def exploiterChecks(game: Game, registry: Registry, side: Side) -> list[tuple[int, WinRecord]]:
    """Each generation's main exploiter check against the side's main (its
    run's last evaluation's games against it), by generation, oldest first."""
    mains = dict(_mainsByGeneration(registry, side))
    checks = []
    for run in registry.generations.responses(rivalOf(game, side), Role.exploiter):
        main = mains.get(run.generationId)
        if main is not None and run.path is not None:
            checks.append((run.generationId, registry.generations.runRecord(run.id, main.id)))
    return checks


def latestExploited(game: Game, registry: Registry, side: Side) -> bool:
    """Whether the latest main exploiter to check the side's main exploited it."""
    runs = registry.generations.responses(rivalOf(game, side), Role.exploiter)
    verdicts = [verdict for run in runs if (verdict := registry.generations.verdict(run.id)) is not None]
    judged = [verdict for verdict in verdicts if verdict.exploited is not None]
    return bool(judged and judged[-1].exploited)


def summary(game: Game, registry: Registry, window: int = SUMMARY_WINDOW) -> str:
    """Is the league still learning? Per side, its newest mains' rating against
    its older mains', its main exploiters' wins against its main now and
    before, and its benchmark's rating; then a verdict (`verdict`)."""
    progress = [sideProgress(game, registry, side, window) for side in populations(game)]
    finished = len(registry.generations.all(finishedOnly=True))
    return "\n".join([*(p.line for p in progress), f"verdict: {verdict(finished, window, progress)}"])


def stalling(game: Game, registry: Registry, window: int = SUMMARY_WINDOW) -> bool:
    """Whether the league's verdict is that it stalls (`verdict`): when a league stops."""
    progress = [sideProgress(game, registry, side, window) for side in populations(game)]
    return isStalling(len(registry.generations.all(finishedOnly=True)), window, progress)


def sideProgress(game: Game, registry: Registry, side: Side, window: int) -> SideProgress:
    """The side's part of the verdict: its mains' rise, its main exploiters' fall, and its line."""
    lead = mainLead(game, registry, side, window)
    fall = exploitersFall(game, registry, side, window)
    exploited = latestExploited(game, registry, side)
    line = (
        f"{side.value}: "
        + leadCell(window, lead)
        + fallCell(window, fall, exploited=exploited)
        + benchmarkCell(side, benchmarkRating(game, registry, side))
    )
    return SideProgress(line, lead[2] if lead else None, fall[2] if fall else None, exploited)


def verdict(finished: int, window: int, progress: list[SideProgress]) -> str:
    """The stop rule in words: still learning while a main rates above its
    older selves beyond noise or its main exploiters win less against it."""
    if tooEarly(finished, window, progress):
        return f"too early to tell (fewer than {2 * window} generations)"
    if not isStalling(finished, window, progress):
        return "still learning"
    words = f"stalling: no main of the last {window} generations rates above its older ones"
    if any(p.falls is not None for p in progress):
        words += ", and its main exploiters win no less against it"
    if any(p.exploited for p in progress):
        words += "; its main exploiter still exploits it: the main has more to learn than its recipe teaches it"
    return words


def isStalling(finished: int, window: int, progress: list[SideProgress]) -> bool:
    """The stop rule: past the first `window` generations, no side's main rose
    (its newest mains rate above its older ones) and no side's main exploiters fell."""
    if tooEarly(finished, window, progress):
        return False
    return not any(p.rises for p in progress) and not any(p.falls for p in progress)


def tooEarly(finished: int, window: int, progress: list[SideProgress]) -> bool:
    """Whether the league is too young for a verdict: fewer generations than
    both measures need (the exploiters' compares two windows), or no main to compare."""
    return finished < 2 * window or all(p.rises is None for p in progress)


def leadCell(window: int, lead: tuple[Estimate, Estimate, bool] | None) -> str:
    """The summary's words on the side's newest mains against its older ones (mainLead), by rating."""
    if lead is None:
        return "no older main to compare yet"
    new, old, leads = lead
    return f"best main of the last {window} generations rated {ratingText(new)}, best older main {ratingText(old)}" + (
        " (ahead beyond noise)" if leads else " (level with it)"
    )


def fallCell(window: int, fall: tuple[WinRecord, WinRecord, bool] | None, *, exploited: bool) -> str:
    """The summary's words on the main exploiters' wins against the side's main (exploitersFall)."""
    latest = "; the latest exploited it" if exploited else ""
    if fall is None:
        return latest
    recent, before, fell = fall
    return (
        f"; its main exploiters won {recent.rate:.0%} of their checks against it in the last {window} generations, "
        f"{before.rate:.0%} in the {window} before"
        + (" (fallen beyond noise)" if fell else " (no fall beyond noise)")
        + latest
    )


def benchmarkCell(side: Side, benchmark: tuple[str, Estimate] | None) -> str:
    """The summary's words on the side's benchmark: the ceiling its players are measured against."""
    if benchmark is None:
        return ""
    name, rating = benchmark
    return f"; the {name} bot, which knows what {side.value} can't, rated {ratingText(rating)}"

"""The data behind the league's progress plots, from
the registry's records alone: does the league still learn, or has it stalled?

- Strength: each snapshot's win rate against a fixed pool, its rivals' pool
  (its config's: the other side's, or in a symmetric game its own
  population's), which is never pruned, so the yardstick never moves.
- Bounds: per generation, the side's main against its rivals' Nash mix,
  between the best of its own pool (below) and its benchmark (above).
- Exploitability: how much the league exploiter (PSRO's best response) gains
  on the Nash mix it trained against; NashConv is every population's gains.
- The Nash mix per generation, by player id and by role.
- The payoff table of the current population.
"""

from thoth.core.game import Game
from thoth.core.seats import populations, rivalOf
from thoth.core.side import Side
from thoth.train.estimate import Estimate
from thoth.train.league.benchmark_totals import BenchmarkTotals
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.mixes import inMix
from thoth.train.league.models import Player, PlayerKind, Role
from thoth.train.league.registry import Registry
from thoth.train.league.strength_point import StrengthPoint
from thoth.train.win_record import WinRecord

SUMMARY_WINDOW = 3  # generations the verdict looks back over
# a finished generation's number, and each population's league exploiter's gain (None: not measured)
ExploitabilityRow = tuple[int, *tuple[float | None, ...]]
# the pool's bots and checkpoints, then the snapshots by role
CATEGORIES = ["bots", "checkpoints", Role.main.value, Role.exploiter.value, Role.leagueExploiter.value]


def category(player: Player) -> str:
    """The pool's bots or checkpoints, or the snapshot's role."""
    if player.kind == PlayerKind.bot:
        return "bots"
    return player.role.value if player.role is not None else "checkpoints"


def pool(game: Game, registry: Registry, side: Side) -> list[Player]:
    """The fixed pool `side`'s players are measured against: its rivals' pool
    (bots, by name, and checkpoints, its config's when the league started)."""
    return [
        p
        for p in registry.population.players(rivalOf(game, side), activeOnly=False)
        if category(p) in ("bots", "checkpoints")
    ]


def strength(game: Game, registry: Registry, totals: MatchTotals, player: Player) -> StrengthPoint:
    """`player`'s results against its fixed pool."""
    record = sum(
        (totals.record(player.id, o.id) for o in pool(game, registry, game.side(player.side))), WinRecord(0, 0)
    )
    role = player.role or Role.main
    return StrengthPoint(player.id, player.generation or 0, role, record.wins, record.games, active=player.active)


def strengthPoints(game: Game, registry: Registry, side: Side) -> list[StrengthPoint]:
    """Every snapshot of the side against its fixed pool, oldest first."""
    totals = MatchTotals(registry.matches.all())
    return [
        strength(game, registry, totals, p)
        for p in registry.population.players(side, activeOnly=False)
        if p.role is not None and p.generation is not None
    ]


def exploitability(game: Game, registry: Registry) -> list[ExploitabilityRow]:
    """Per finished generation, its number and how much each population's
    league exploiter (the game's first side's, then its second's; a symmetric
    game's one) beats its rivals' part of the start mix it trained against,
    beyond what its own side's part of that mix does (PSRO's NashConv term;
    None without a league exploiter). A true best response would gain at
    least this much: it is a lower bound, and its trend is what counts."""
    totals = MatchTotals(registry.matches.all())
    rows = []
    for generation in registry.generations.all(finishedOnly=True):
        gains = (_leagueExploiterGain(game, registry, totals, generation.id, side) for side in populations(game))
        rows.append((generation.id, *gains))
    return rows


def _leagueExploiterGain(
    game: Game, registry: Registry, totals: MatchTotals, generation: int, side: Side
) -> float | None:
    """What the side's league exploiter of the generation gains on its start mix (exploitability)."""
    mix = registry.generations.startMix(generation)
    response = registry.generations.response(generation, side, Role.leagueExploiter)
    if not mix or response is None or response.championId is None:
        return None
    rival = rivalOf(game, side).value
    own = {i: w for i, w in mix.items() if inMix(w) and registry.population.player(i).side == side.value}
    theirs = {i: w for i, w in mix.items() if inMix(w) and registry.population.player(i).side == rival}
    return totals.payoff({response.championId: 1.0}, theirs) - totals.payoff(own, theirs)


def nashRows(registry: Registry, side: Side) -> tuple[list[int], list[tuple[int, list[float]]]]:
    """The side's player ids (every one it has had, by id) and, per generation,
    its Nash mix over them: generation 0 is the mix the league started with
    (after the bootstrap), generation g the mix it ended with."""
    ids = [p.id for p in registry.population.players(side, activeOnly=False)]
    finished = [g.id for g in registry.generations.all(finishedOnly=True)]
    current = {p.id: p.weight for p in registry.population.players(side)}
    rows = []
    for g in [0, *finished]:
        mix = registry.generations.startMix(g + 1) or (current if g == (finished[-1] if finished else 0) else {})
        if mix:
            rows.append((g, [mix.get(playerId, 0.0) for playerId in ids]))
    return ids, rows


def nashByCategory(registry: Registry, side: Side) -> list[tuple[int, dict[str, float]]]:
    """Per generation, the side's Nash mix summed by category (the pool's bots and checkpoints, each role)."""
    ids, rows = nashRows(registry, side)
    categories = [category(registry.population.player(i)) for i in ids]
    result = []
    for g, weights in rows:
        sums = dict.fromkeys(CATEGORIES, 0.0)
        for name, w in zip(categories, weights, strict=True):
            sums[name] += w
        result.append((g, sums))
    return result


def newestLead(game: Game, registry: Registry, side: Side, generations: int) -> tuple[float, float, bool] | None:
    """The side's best rating (win rate against its rivals' Nash mix) among
    its snapshots of the last `generations` generations, the best among its
    older players (earlier snapshots, its pool), and whether the first is
    ahead beyond noise; None without both. Holding the Nash mix is not enough:
    every player in an equilibrium's mix rates the game's value, so newer
    players that merely tie older ones share the mix too. The side has got
    stronger only when its older players fall below the newest."""
    split = _newestAndOlder(registry, side, generations)
    if split is None:
        return None
    newest, older = split
    totals = MatchTotals(registry.matches.all())
    mix = {p.id: p.weight for p in registry.population.players(rivalOf(game, side)) if inMix(p.weight)}
    best = max(newest, key=lambda p: p.rating)
    rival = max(older, key=lambda p: p.rating)
    ahead = Estimate(best.rating, totals.variance(best.id, mix)).clearlyAbove(
        Estimate(rival.rating, totals.variance(rival.id, mix))
    )
    return best.rating, rival.rating, ahead


def _newestAndOlder(registry: Registry, side: Side, generations: int) -> tuple[list[Player], list[Player]] | None:
    """The side's active players of the last `generations` finished generations, and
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
    pool now and `window` generations earlier, its exploitability, and whether
    its snapshots of the last `window` generations rate above its older players;
    then a verdict (`verdict`)."""
    finished = registry.generations.all(finishedOnly=True)
    sides = populations(game)
    gains = {g: tuple(sideGains) for g, *sideGains in exploitability(game, registry)}
    noGains = (None,) * len(sides)
    lastGains = gains.get(finished[-1].id, noGains) if finished else noGains
    lines, improving, ahead = [], [], []
    for side, gain in zip(sides, lastGains, strict=True):
        line, rose, leads = _sideSummary(game, registry, side, window, gain)
        lines.append(line)
        improving += [rose] if rose is not None else []
        ahead += [leads] if leads is not None else []
    lines.append(f"verdict: {verdict(len(finished), window, improving, ahead)}")
    return "\n".join(lines)


def _sideSummary(
    game: Game, registry: Registry, side: Side, window: int, gain: float | None
) -> tuple[str, bool | None, bool | None]:
    """The side's summary line, whether its main rose beyond noise and whether its
    newest players lead its older ones (None: no main yet, or no lead to tell)."""
    mains = [p for p in strengthPoints(game, registry, side) if p.role == Role.main]
    if not mains:
        return f"{side.value}: no main yet", None, None
    now = mains[-1]
    then = next((p for p in reversed(mains) if p.generation <= now.generation - window), mains[0])
    rose = now.record.estimate().clearlyAbove(then.record.estimate())
    lead = newestLead(game, registry, side, window)
    rival = rivalOf(game, side)
    line = (
        mainCell(side, now, then, rose=rose)
        + (f"; exploitability {gain:+.0%}" if gain is not None else "")
        + newestCell(rival, window, lead)
        + benchmarkCell(side, rival, benchmarkRate(game, registry, side))
    )
    return line, rose, lead[2] if lead is not None else None


def verdict(finished: int, window: int, improving: list[bool], ahead: list[bool]) -> str:
    """The stop rule: still learning while a main rises beyond
    noise or a side's newest players rate above its older ones."""
    if finished <= window or not improving:
        return f"too early to tell (fewer than {window + 1} generations)"
    if any(improving) or any(ahead):
        return "still learning"
    return f"stalling: no main rose beyond noise, and no side's last {window} generations rate above its older players"


def mainCell(side: Side, now: StrengthPoint, then: StrengthPoint, *, rose: bool) -> str:
    """The summary's words on the side's latest main against its fixed pool, now and `window` generations earlier."""
    low, high = now.interval
    return (
        f"{side.value}: main against its fixed pool {now.rate:.0%} [{low:.0%}, {high:.0%}] in generation "
        f"{now.generation}, {then.rate:.0%} in generation {then.generation}"
        + (" (risen beyond noise)" if rose else " (no rise beyond noise)")
    )


def benchmarkRate(game: Game, registry: Registry, side: Side) -> tuple[str, float] | None:
    """The side's benchmark (the one that played last) and its win rate against
    its rivals' Nash mix now; None without one, or before it has met the
    whole mix."""
    name, benchmark = _benchmarkTotals(registry, side)
    if name is None:
        return None
    rate = benchmark.against({p.id: p.weight for p in registry.population.players(rivalOf(game, side))})
    return (name, rate) if rate is not None else None


def boundsRows(
    game: Game, registry: Registry, side: Side
) -> list[tuple[int, float | None, float | None, float | None]]:
    """Per generation, three win rates against its rivals' Nash mix that the
    generation ended with (generation 0: the bootstrap's): the side's main of that
    generation, the best of the side's pool (the lower line) and the side's
    benchmark (the upper line). None where there is none, or it hasn't met the
    whole mix."""
    totals = MatchTotals(registry.matches.all())
    rival = rivalOf(game, side)
    ids, rows = nashRows(registry, rival)
    mains = {p.generation: p for p in registry.population.players(side, activeOnly=False) if p.role == Role.main}
    ownPool = pool(game, registry, rival)
    _, benchmark = _benchmarkTotals(registry, side)
    result = []
    for g, weights in rows:
        mix = dict(zip(ids, weights, strict=True))
        main = mains.get(g)
        mainRate = totals.against(main.id, mix) if main is not None else None
        best = max((r for p in ownPool if (r := totals.against(p.id, mix)) is not None), default=None)
        result.append((g, mainRate, best, benchmark.against(mix)))
    return result


def _benchmarkTotals(registry: Registry, side: Side) -> tuple[str | None, BenchmarkTotals]:
    """The side's benchmark that played last, and its totals."""
    name = registry.benchmarks.latest(side)
    return name, BenchmarkTotals(registry.benchmarks.of(side, name) if name is not None else [])


def benchmarkCell(side: Side, rival: Side, benchmark: tuple[str, float] | None) -> str:
    """The summary's words on the side's benchmark: the ceiling its players are measured against."""
    if benchmark is None:
        return ""
    name, rate = benchmark
    return f"; the {name} bot, which knows what {side.value} can't, {rate:.0%} against {rival.value}'s Nash mix"


def newestCell(rival: Side, window: int, lead: tuple[float, float, bool] | None) -> str:
    """The summary's words on the side's newest players against its older ones
    (newestLead), against the Nash mix of `rival`, the side's rivals."""
    if lead is None:
        return ""
    new, old, leads = lead
    return (
        f"; best of the last {window} generations {new:.0%} against {rival.value}'s Nash mix, "
        f"best older player {old:.0%}" + (" (ahead beyond noise)" if leads else " (level with it)")
    )

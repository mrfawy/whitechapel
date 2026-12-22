"""The data behind the league's progress plots (doc/rl-review.md R6.4), from
the registry's records alone: does the league still learn, or has it stalled?

Each population is measured against its opponents: the other population of an
asymmetric game, its own in a symmetric one (core/population.py).
- Strength: each snapshot's win rate against a fixed pool, its opponents' pool
  (their config's), which is never pruned, so the yardstick never moves.
- Bounds: per generation, the population's main against its opponents' Nash
  mix, between the best of its own pool (below) and its benchmark (above).
- Exploitability: how much the league exploiter (PSRO's best response) gains
  on the Nash mix it trained against; NashConv is every population's gain.
- The Nash mix per generation, by player id and by role.
- The payoff table of the current players.
"""

from whitechapel.core.game import Game
from whitechapel.core.population import Population, population, populationsOf
from whitechapel.train.estimate import Estimate
from whitechapel.train.league.benchmark_totals import BenchmarkTotals
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Player, PlayerKind, Role
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.strength_point import StrengthPoint
from whitechapel.train.win_record import WinRecord

SUMMARY_WINDOW = 3  # generations the verdict looks back over (doc/rl-review.md R6.4)
# the pool's bots and checkpoints, then the snapshots by role
CATEGORIES = ["bots", "checkpoints", Role.main.value, Role.exploiter.value, Role.leagueExploiter.value]


def category(player: Player) -> str:
    """The pool's bots or checkpoints, or the snapshot's role."""
    if player.kind == PlayerKind.bot:
        return "bots"
    return player.role.value if player.role is not None else "checkpoints"


def fixedPlayers(registry: Registry, players: Population) -> list[Player]:
    """The population's own fixed players: its pool (bots, by name, and
    checkpoints, its config's when the league started)."""
    return [p for p in registry.players.all(players, activeOnly=False) if category(p) in ("bots", "checkpoints")]


def pool(game: Game, registry: Registry, players: Population) -> list[Player]:
    """The fixed pool the population's players are measured against: its opponents' pool."""
    return fixedPlayers(registry, players.opponents(game))


def strength(game: Game, registry: Registry, totals: MatchTotals, player: Player) -> StrengthPoint:
    """`player`'s results against its fixed pool."""
    fixed = pool(game, registry, population(game, player.population))
    record = sum((totals.record(player.id, o.id) for o in fixed if o.id != player.id), WinRecord(0, 0))
    role = player.role or Role.main
    return StrengthPoint(player.id, player.generation or 0, role, record.wins, record.games, active=player.active)


def strengthPoints(game: Game, registry: Registry, players: Population) -> list[StrengthPoint]:
    """Every snapshot of the population against its fixed pool, oldest first."""
    totals = MatchTotals(registry.matches.all())
    return [
        strength(game, registry, totals, p)
        for p in registry.players.all(players, activeOnly=False)
        if p.role is not None and p.generation is not None
    ]


def exploitability(game: Game, registry: Registry) -> list[tuple[int, list[float | None]]]:
    """Per finished generation: how much each population's league exploiter (in
    the game's order) beats its opponents' part of the start mix it trained
    against, beyond what its own population's part of that mix does (PSRO's
    NashConv term; None without a league exploiter). A true best response
    would gain at least this much: it is a lower bound, and its trend is what counts."""
    totals = MatchTotals(registry.matches.all())
    return [
        (g.id, [_leagueExploiterGain(game, registry, totals, g.id, players) for players in populationsOf(game)])
        for g in registry.generations.all(finishedOnly=True)
    ]


def _leagueExploiterGain(
    game: Game, registry: Registry, totals: MatchTotals, generation: int, players: Population
) -> float | None:
    """What the population's league exploiter of the generation gains on its start mix (exploitability)."""
    mix = registry.generations.startMix(generation)
    response = registry.generations.response(generation, players, Role.leagueExploiter)
    if not mix or response is None or response.championId is None:
        return None
    opponents = players.opponents(game).name
    own = {i: w for i, w in mix.items() if inMix(w) and registry.players.player(i).population == players.name}
    theirs = {i: w for i, w in mix.items() if inMix(w) and registry.players.player(i).population == opponents}
    return totals.payoff({response.championId: 1.0}, theirs) - totals.payoff(own, theirs)


def nashRows(registry: Registry, players: Population) -> tuple[list[int], list[tuple[int, list[float]]]]:
    """The population's player ids (every one it has had, by id) and, per
    generation, its Nash mix over them: generation 0 is the mix the league
    started with (after the bootstrap), generation g the mix it ended with."""
    ids = [p.id for p in registry.players.all(players, activeOnly=False)]
    finished = [g.id for g in registry.generations.all(finishedOnly=True)]
    current = {p.id: p.weight for p in registry.players.all(players)}
    rows = []
    for g in [0, *finished]:
        mix = registry.generations.startMix(g + 1) or (current if g == (finished[-1] if finished else 0) else {})
        if mix:
            rows.append((g, [mix.get(playerId, 0.0) for playerId in ids]))
    return ids, rows


def nashByCategory(registry: Registry, players: Population) -> list[tuple[int, dict[str, float]]]:
    """Per generation, the population's Nash mix summed by category (the pool's bots and checkpoints, each role)."""
    ids, rows = nashRows(registry, players)
    categories = [category(registry.players.player(i)) for i in ids]
    result = []
    for g, weights in rows:
        sums = dict.fromkeys(CATEGORIES, 0.0)
        for name, w in zip(categories, weights, strict=True):
            sums[name] += w
        result.append((g, sums))
    return result


def newestLead(
    game: Game, registry: Registry, players: Population, generations: int
) -> tuple[float, float, bool] | None:
    """The population's best rating (win rate against its opponents' Nash mix)
    among its snapshots of the last `generations` generations, the best among
    its older players (earlier snapshots, its pool), and whether the first is
    ahead beyond noise; None without both. Holding the Nash mix is not enough:
    every player in an equilibrium's mix rates the game's value, so newer
    players that merely tie older ones share the mix too. The population has got
    stronger only when its older players fall below the newest."""
    split = _newestAndOlder(registry, players, generations)
    if split is None:
        return None
    newest, older = split
    totals = MatchTotals(registry.matches.all())
    mix = {p.id: p.weight for p in registry.players.all(players.opponents(game)) if inMix(p.weight)}
    best = max(newest, key=lambda p: p.rating)
    rival = max(older, key=lambda p: p.rating)
    ahead = Estimate(best.rating, totals.variance(best.id, mix)).clearlyAbove(
        Estimate(rival.rating, totals.variance(rival.id, mix))
    )
    return best.rating, rival.rating, ahead


def _newestAndOlder(
    registry: Registry, players: Population, generations: int
) -> tuple[list[Player], list[Player]] | None:
    """The population's active players of the last `generations` finished
    generations, and the others (earlier snapshots, its pool); None without a
    finished generation or without both."""
    finished = registry.generations.all(finishedOnly=True)
    if not finished:
        return None
    since = finished[-1].id - generations
    members = registry.players.all(players)
    newest = [p for p in members if p.generation is not None and p.generation > since]
    older = [p for p in members if p.generation is None or p.generation <= since]
    return (newest, older) if newest and older else None


def summary(game: Game, registry: Registry, window: int = SUMMARY_WINDOW) -> str:
    """Is the league still learning? Per population, the latest main against its
    fixed pool now and `window` generations earlier, its exploitability, and
    whether its snapshots of the last `window` generations rate above its older
    players; then a verdict by the rule of doc/rl-review.md R6.4."""
    finished = registry.generations.all(finishedOnly=True)
    every = populationsOf(game)
    gains = dict(exploitability(game, registry))
    lastGains = gains.get(finished[-1].id, [None] * len(every)) if finished else [None] * len(every)
    lines, improving, ahead = [], [], []
    for players, gain in zip(every, lastGains, strict=True):
        line, rose, leads = _populationSummary(game, registry, players, window, gain)
        lines.append(line)
        improving += [rose] if rose is not None else []
        ahead += [leads] if leads is not None else []
    lines.append(f"verdict: {verdict(len(finished), window, improving, ahead)}")
    return "\n".join(lines)


def _populationSummary(
    game: Game, registry: Registry, players: Population, window: int, gain: float | None
) -> tuple[str, bool | None, bool | None]:
    """The population's summary line, whether its main rose beyond noise and
    whether its newest players lead its older ones (None: no main yet, or no lead to tell)."""
    mains = [p for p in strengthPoints(game, registry, players) if p.role == Role.main]
    if not mains:
        return f"{players.name}: no main yet", None, None
    now = mains[-1]
    then = next((p for p in reversed(mains) if p.generation <= now.generation - window), mains[0])
    rose = now.record.estimate().clearlyAbove(then.record.estimate())
    lead = newestLead(game, registry, players, window)
    opponents = players.opponents(game).name
    line = (
        mainCell(players, now, then, rose=rose)
        + (f"; exploitability {gain:+.0%}" if gain is not None else "")
        + newestCell(opponents, window, lead)
        + benchmarkCell(opponents, benchmarkRate(game, registry, players))
    )
    return line, rose, lead[2] if lead is not None else None


def verdict(finished: int, window: int, improving: list[bool], ahead: list[bool]) -> str:
    """The rule of doc/rl-review.md R6.4: still learning while a main rises beyond
    noise or a population's newest players rate above its older ones."""
    if finished <= window or not improving:
        return f"too early to tell (fewer than {window + 1} generations)"
    if any(improving) or any(ahead):
        return "still learning"
    return (
        f"stalling: no main rose beyond noise, and no population's last {window} generations "
        "rate above its older players"
    )


def mainCell(players: Population, now: StrengthPoint, then: StrengthPoint, *, rose: bool) -> str:
    """The summary's words on the population's latest main against its fixed
    pool, now and `window` generations earlier."""
    low, high = now.interval
    return (
        f"{players.name}: main against its fixed pool {now.rate:.0%} [{low:.0%}, {high:.0%}] in generation "
        f"{now.generation}, {then.rate:.0%} in generation {then.generation}"
        + (" (risen beyond noise)" if rose else " (no rise beyond noise)")
    )


def benchmarkRate(game: Game, registry: Registry, players: Population) -> tuple[str, float] | None:
    """The population's benchmark (the one that played last) and its win rate
    against its opponents' Nash mix now; None without one, or before it has met
    the whole mix."""
    name, benchmark = _benchmarkTotals(registry, players)
    if name is None:
        return None
    rate = benchmark.against({p.id: p.weight for p in registry.players.all(players.opponents(game))})
    return (name, rate) if rate is not None else None


def boundsRows(
    game: Game, registry: Registry, players: Population
) -> list[tuple[int, float | None, float | None, float | None]]:
    """Per generation, three win rates against its opponents' Nash mix that the
    generation ended with (generation 0: the bootstrap's): the population's main
    of that generation, the best of its own pool (the lower line) and its
    benchmark (the upper line). None where there is none, or it hasn't met the
    whole mix."""
    totals = MatchTotals(registry.matches.all())
    ids, rows = nashRows(registry, players.opponents(game))
    mains = {p.generation: p for p in registry.players.all(players, activeOnly=False) if p.role == Role.main}
    ownPool = fixedPlayers(registry, players)
    _, benchmark = _benchmarkTotals(registry, players)
    result = []
    for g, weights in rows:
        mix = dict(zip(ids, weights, strict=True))
        main = mains.get(g)
        mainRate = totals.against(main.id, mix) if main is not None else None
        best = max((r for p in ownPool if (r := totals.against(p.id, mix)) is not None), default=None)
        result.append((g, mainRate, best, benchmark.against(mix)))
    return result


def _benchmarkTotals(registry: Registry, players: Population) -> tuple[str | None, BenchmarkTotals]:
    """The population's benchmark that played last, and its totals."""
    name = registry.benchmarks.latest(players)
    return name, BenchmarkTotals(registry.benchmarks.of(players, name) if name is not None else [])


def benchmarkCell(opponents: str, benchmark: tuple[str, float] | None) -> str:
    """The summary's words on the population's benchmark: the ceiling its players are measured against."""
    if benchmark is None:
        return ""
    name, rate = benchmark
    return f"; its benchmark {name} {rate:.0%} against {opponents}'s Nash mix"


def newestCell(opponents: str, window: int, lead: tuple[float, float, bool] | None) -> str:
    """The summary's words on the population's newest players against its older ones (newestLead)."""
    if lead is None:
        return ""
    new, old, leads = lead
    return (
        f"; best of the last {window} generations {new:.0%} against {opponents}'s Nash mix, "
        f"best older player {old:.0%}" + (" (ahead beyond noise)" if leads else " (level with it)")
    )

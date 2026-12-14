"""The data behind the league's progress plots (doc/rl-review.md R6.4), from
the registry's records alone: does the league still learn, or has it stalled?

- Strength: each snapshot's win rate against a fixed pool, the other side's
  pool (its config's), which is never pruned, so the yardstick never moves.
- Bounds: per generation, the side's main against the other side's Nash mix,
  between the best of its own pool (below) and its benchmark (above).
- Exploitability: how much the league exploiter (PSRO's best response) gains
  on the Nash mix it trained against; NashConv is both sides' gains.
- The Nash mix per generation, by player id and by role.
- The payoff table of the current population.
"""

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.mixes import MIN_WEIGHT
from whitechapel.train.league.models import Player, PlayerKind, Role
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.strength_point import StrengthPoint

# the pool's bots and checkpoints, then the snapshots by role
CATEGORIES = ["bots", "checkpoints", Role.main.value, Role.exploiter.value, Role.leagueExploiter.value]


def category(player: Player) -> str:
    """The pool's bots or checkpoints, or the snapshot's role."""
    if player.kind == PlayerKind.bot:
        return "bots"
    return player.role.value if player.role is not None else "checkpoints"


def pool(registry: Registry, side: Side) -> list[Player]:
    """The fixed pool `side`'s players are measured against: the other side's pool
    (bots, by name, and checkpoints, its config's when the league started)."""
    return [p for p in registry.players(side.opponent, activeOnly=False) if category(p) in ("bots", "checkpoints")]


def strength(game: Game, registry: Registry, totals: MatchTotals, player: Player) -> StrengthPoint:
    """`player`'s results against its fixed pool."""
    wins = games = 0
    for opponent in pool(registry, game.side(player.side)):
        won, played = totals.record(player, opponent.id)
        wins, games = wins + won, games + played
    return StrengthPoint(player.id, player.generation or 0, player.role or Role.main, wins, games, active=player.active)


def strengthPoints(game: Game, registry: Registry, side: Side) -> list[StrengthPoint]:
    """Every snapshot of the side against its fixed pool, oldest first."""
    totals = MatchTotals(registry.matches())
    return [
        strength(game, registry, totals, p)
        for p in registry.players(side, activeOnly=False)
        if p.role is not None and p.generation is not None
    ]


def exploitability(game: Game, registry: Registry) -> list[tuple[int, float | None, float | None]]:
    """Per finished generation: how much each side's league exploiter (the
    game's first side's, then its second's) beats the
    other side's part of the start mix it trained against, beyond what its own
    side's part of that mix does (PSRO's NashConv term; None without a league
    exploiter). A true best response would gain at least this much: it is a
    lower bound, and its trend is what counts."""
    totals = MatchTotals(registry.matches())
    rows = []
    for generation in registry.generations(finishedOnly=True):
        mix = registry.startMix(generation.id)
        gains: list[float | None] = []
        for side in game.sides:
            response = registry.response(generation.id, side, Role.leagueExploiter)
            if not mix or response is None or response.championId is None:
                gains.append(None)
                continue
            exploiter = registry.player(response.championId)
            own = {i: w for i, w in mix.items() if w > 0 and registry.player(i).side == side.value}
            theirs = {i: w for i, w in mix.items() if w > 0 and registry.player(i).side != side.value}
            value = _payoff(totals, registry, own, theirs)
            gains.append(_payoff(totals, registry, {exploiter.id: 1.0}, theirs) - value)
        rows.append((generation.id, gains[0], gains[1]))
    return rows


def _payoff(totals: MatchTotals, registry: Registry, mine: dict[int, float], theirs: dict[int, float]) -> float:
    """The win rate of the mix `mine` against the mix `theirs` (weights by player id)."""
    total = sum(mine.values()) * sum(theirs.values())
    payoff = 0.0
    for i, w in mine.items():
        player = registry.player(i)
        for j, v in theirs.items():
            payoff += w * v * (totals.rate(player, j) or 0.0)
    return payoff / total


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


def nashByCategory(registry: Registry, side: Side) -> list[tuple[int, dict[str, float]]]:
    """Per generation, the side's Nash mix summed by category (the pool's bots and checkpoints, each role)."""
    ids, rows = nashRows(registry, side)
    categories = [category(registry.player(i)) for i in ids]
    result = []
    for g, weights in rows:
        sums = dict.fromkeys(CATEGORIES, 0.0)
        for name, w in zip(categories, weights, strict=True):
            sums[name] += w
        result.append((g, sums))
    return result


def newestLead(registry: Registry, side: Side, generations: int) -> tuple[float, float, bool] | None:
    """The side's best rating (win rate against the other side's Nash mix) among
    its snapshots of the last `generations` generations, the best among its
    older players (earlier snapshots, its pool), and whether the first is
    ahead beyond noise; None without both. Holding the Nash mix is not enough:
    every player in an equilibrium's mix rates the game's value, so newer
    players that merely tie older ones share the mix too. The side has got
    stronger only when its older players fall below the newest."""
    finished = registry.generations(finishedOnly=True)
    if not finished:
        return None
    since = finished[-1].id - generations
    players = registry.players(side)
    newest = [p for p in players if p.generation is not None and p.generation > since]
    older = [p for p in players if p.generation is None or p.generation <= since]
    if not newest or not older:
        return None
    totals = MatchTotals(registry.matches())
    mix = {p.id: p.weight for p in registry.players(side.opponent) if p.weight > 0}
    best = max(newest, key=lambda p: p.rating)
    rival = max(older, key=lambda p: p.rating)
    noise = 2 * (_ratingVariance(totals, best, mix) + _ratingVariance(totals, rival, mix)) ** 0.5
    return best.rating, rival.rating, best.rating - rival.rating > noise


def _ratingVariance(totals: MatchTotals, player: Player, mix: dict[int, float]) -> float:
    """The variance of `player`'s rating, its win rates against the mix's players weighted by the mix."""
    variance = 0.0
    for opponentId, weight in mix.items():
        won, games = totals.record(player, opponentId)
        if games:
            rate = won / games
            variance += weight**2 * rate * (1 - rate) / games
    return variance


def summary(game: Game, registry: Registry, window: int = 3) -> str:
    """Is the league still learning? Per side, the latest main against its fixed
    pool now and `window` generations earlier, its exploitability, and whether
    its snapshots of the last `window` generations rate above its older players;
    then a verdict by the rule of doc/rl-review.md R6.4."""
    lines = []
    improving = []
    ahead = []
    finished = registry.generations(finishedOnly=True)
    gains = {g: (first, second) for g, first, second in exploitability(game, registry)}
    for i, side in enumerate(game.sides):
        mains = [p for p in strengthPoints(game, registry, side) if p.role == Role.main]
        if not mains:
            lines.append(f"{side.value}: no main yet")
            continue
        now = mains[-1]
        then = next((p for p in reversed(mains) if p.generation <= now.generation - window), mains[0])
        low, high = now.interval
        rose = now.rate - then.rate > _noise(now, then)
        improving.append(rose)
        gain = gains.get(finished[-1].id, (None, None))[i] if finished else None
        lead = newestLead(registry, side, window)
        if lead is not None:
            ahead.append(lead[2])
        lines.append(
            f"{side.value}: main against its fixed pool {now.rate:.0%} [{low:.0%}, {high:.0%}] in generation "
            f"{now.generation}, {then.rate:.0%} in generation {then.generation}"
            + (" (risen beyond noise)" if rose else " (no rise beyond noise)")
            + (f"; exploitability {gain:+.0%}" if gain is not None else "")
            + newestCell(side, window, lead)
            + benchmarkCell(side, benchmarkRate(registry, side))
        )
    if len(finished) <= window or not improving:
        verdict = f"too early to tell (fewer than {window + 1} generations)"
    elif any(improving) or any(ahead):
        verdict = "still learning"
    else:
        verdict = (
            f"stalling: no main rose beyond noise, and no side's last {window} generations rate above its older players"
        )
    lines.append(f"verdict: {verdict}")
    return "\n".join(lines)


def benchmarkRate(registry: Registry, side: Side) -> tuple[str, float] | None:
    """The side's benchmark (the one that played last) and its win rate against
    the other side's Nash mix now; None without one, or before it has met the
    whole mix."""
    name, played = _benchmarkRecord(registry, side)
    if name is None:
        return None
    rate = _benchmarkAgainst(played, {p.id: p.weight for p in registry.players(side.opponent)})
    return (name, rate) if rate is not None else None


def boundsRows(registry: Registry, side: Side) -> list[tuple[int, float | None, float | None, float | None]]:
    """Per generation, three win rates against the other side's Nash mix that the
    generation ended with (generation 0: the bootstrap's): the side's main of that
    generation, the best of the side's pool (the lower line) and the side's
    benchmark (the upper line). None where there is none, or it hasn't met the
    whole mix."""
    totals = MatchTotals(registry.matches())
    ids, rows = nashRows(registry, side.opponent)
    mains = {p.generation: p for p in registry.players(side, activeOnly=False) if p.role == Role.main}
    ownPool = pool(registry, side.opponent)
    _, played = _benchmarkRecord(registry, side)
    result = []
    for g, weights in rows:
        mix = dict(zip(ids, weights, strict=True))
        main = mains.get(g)
        mainRate = _rateAgainst(totals, main, mix) if main is not None else None
        best = max((r for p in ownPool if (r := _rateAgainst(totals, p, mix)) is not None), default=None)
        result.append((g, mainRate, best, _benchmarkAgainst(played, mix)))
    return result


def _rateAgainst(totals: MatchTotals, player: Player, mix: dict[int, float]) -> float | None:
    """`player`'s win rate against a Nash mix of the other side, weighed by it; None
    unless it has met every player of the mix."""
    inMix = {j: w for j, w in mix.items() if w > MIN_WEIGHT}
    rates = {j: totals.rate(player, j) for j in inMix}
    if not inMix or any(r is None for r in rates.values()):
        return None
    return sum(w * (rates[j] or 0.0) for j, w in inMix.items()) / sum(inMix.values())


def _benchmarkRecord(registry: Registry, side: Side) -> tuple[str | None, dict[int, tuple[int, int]]]:
    """The side's benchmark that played last, and its games and wins by opponent id."""
    name = registry.latestBenchmark(side)
    played: dict[int, tuple[int, int]] = {}
    for m in registry.benchmarkMatches(side, name) if name is not None else []:
        games, wins = played.get(m.opponentId, (0, 0))
        played[m.opponentId] = (games + m.games, wins + m.wins)
    return name, played


def _benchmarkAgainst(played: dict[int, tuple[int, int]], mix: dict[int, float]) -> float | None:
    """The benchmark's win rate against a Nash mix, weighed by it; None unless it has met all of it."""
    inMix = {j: w for j, w in mix.items() if w > MIN_WEIGHT}
    if not inMix or any(not played.get(j, (0, 0))[0] for j in inMix):
        return None
    return sum(w * played[j][1] / played[j][0] for j, w in inMix.items()) / sum(inMix.values())


def benchmarkCell(side: Side, benchmark: tuple[str, float] | None) -> str:
    """The summary's words on the side's benchmark: the ceiling its players are measured against."""
    if benchmark is None:
        return ""
    name, rate = benchmark
    return f"; the {name} bot, which knows what {side.value} can't, {rate:.0%} against {side.opponent.value}'s Nash mix"


def newestCell(side: Side, window: int, lead: tuple[float, float, bool] | None) -> str:
    """The summary's words on the side's newest players against its older ones (newestLead)."""
    if lead is None:
        return ""
    new, old, leads = lead
    return (
        f"; best of the last {window} generations {new:.0%} against {side.opponent.value}'s Nash mix, "
        f"best older player {old:.0%}" + (" (ahead beyond noise)" if leads else " (level with it)")
    )


def _noise(a: StrengthPoint, b: StrengthPoint) -> float:
    """Twice the standard error of the difference between two win rates."""
    variance = sum(p.rate * (1 - p.rate) / p.games for p in (a, b) if p.games)
    return 2 * variance**0.5

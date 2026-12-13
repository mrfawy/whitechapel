"""The data behind the league's progress plots (doc/rl-review.md R6.4), from
the registry's records alone: does the league still learn, or has it stalled?

- Strength: each snapshot's win rate against a fixed pool, the other side's
  bots and imports, which are never pruned, so the yardstick never moves.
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

CATEGORIES = ["bots", "imports", Role.main.value, Role.exploiter.value, Role.leagueExploiter.value]


def category(player: Player) -> str:
    """Bots, imports, or the snapshot's role."""
    if player.kind == PlayerKind.bot:
        return "bots"
    return player.role.value if player.role is not None else "imports"


def pool(registry: Registry, side: Side) -> list[Player]:
    """The fixed pool `side`'s players are measured against: the other side's bots and imports."""
    return [p for p in registry.players(side.opponent, activeOnly=False) if category(p) in ("bots", "imports")]


def strength(game: Game, registry: Registry, totals: MatchTotals, player: Player) -> StrengthPoint:
    """`player`'s results against its fixed pool."""
    wins = games = 0
    for opponent in pool(registry, game.side(player.side)):
        won, played = totals.record(player, opponent.id)
        wins, games = wins + won, games + played
    return StrengthPoint(player.id, player.generation or 0, player.role or Role.main, wins, games, player.active)


def strengthPoints(game: Game, registry: Registry, side: Side) -> list[StrengthPoint]:
    """Every snapshot of the side against its fixed pool, oldest first."""
    totals = MatchTotals(registry.matches())
    return [
        strength(game, registry, totals, p)
        for p in registry.players(side, activeOnly=False)
        if p.role is not None and p.generation is not None
    ]


def referenceStrength(game: Game, registry: Registry, side: Side) -> float | None:
    """The side's sensible bot (`Game.referenceBot`) against the same pool: the line a network should clear."""
    reference = game.referenceBot(side)
    bot = next((p for p in registry.players(side) if p.kind == PlayerKind.bot and p.name == reference), None)
    if bot is None:
        return None
    point = strength(game, registry, MatchTotals(registry.matches()), bot)
    return point.rate if point.games else None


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
    """Per generation, the side's Nash mix summed by category (bots, imports, each role)."""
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
    older players (earlier snapshots, imports, bots), and whether the first is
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
            + benchmarkCell(side, benchmarkRate(game, registry, side))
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


def benchmarkRate(game: Game, registry: Registry, side: Side) -> tuple[str, float] | None:
    """The side's benchmark (`Game.benchmarkBot`) and its win rate against the other
    side's Nash mix now: its rate against each player of the mix, weighed by the
    mix. None without a benchmark, or before it has met the whole mix."""
    name = game.benchmarkBot(side)
    if name is None:
        return None
    mix = {p.id: p.weight for p in registry.players(side.opponent) if p.weight > MIN_WEIGHT}
    played: dict[int, tuple[int, int]] = {}
    for m in registry.benchmarkMatches(side, name):
        games, wins = played.get(m.opponentId, (0, 0))
        played[m.opponentId] = (games + m.games, wins + m.wins)
    if not mix or any(not played.get(i, (0, 0))[0] for i in mix):
        return None
    rate = sum(w * played[i][1] / played[i][0] for i, w in mix.items()) / sum(mix.values())
    return name, rate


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

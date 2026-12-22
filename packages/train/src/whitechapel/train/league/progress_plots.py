"""The league's progress plots (doc/rl-review.md R6.4): matplotlib figures for
TensorBoard and the league's report/ (every generation, and `make
league-report`), after AlphaStar's league plots and PSRO's diagnostics. Each
answers one question about whether the league still learns.

Figures are built with matplotlib's object API (no pyplot), so they need no
display and leave no global state behind.
"""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.progress import (
    CATEGORIES,
    boundsRows,
    exploitability,
    nashByCategory,
    nashRows,
    strengthPoints,
    summary,
)
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.standings import standings
from whitechapel.train.league.strength_point import StrengthPoint

ROLE_STYLE = {Role.main: ("tab:blue", "o"), Role.exploiter: ("tab:red", "s"), Role.leagueExploiter: ("tab:orange", "^")}
CATEGORY_COLORS = ["tab:gray", "tab:green", "tab:blue", "tab:red", "tab:orange"]


def strengthFigure(game: Game, registry: Registry, players: Population) -> Figure:
    """Is the main getting stronger? Each snapshot's win rate against a fixed
    pool (its opponents' pool), by the generation it joined: the mains as a
    line with its band (two standard errors), the exploiters as markers (hollow once pruned)."""
    figure = Figure(figsize=(8.0, 4.5))
    ax = figure.add_subplot()
    points = [p for p in strengthPoints(game, registry, players) if p.games]
    _plotMains(ax, [p for p in points if p.role == Role.main])
    for role in (Role.exploiter, Role.leagueExploiter):
        _plotSnapshots(ax, role, [p for p in points if p.role == role])
    opponents = players.opponents(game).name
    ax.set_title(f"{players.name}: win rate against the {opponents} pool (rises while it learns)")
    ax.set_xlabel("generation it joined")
    ax.set_ylabel("win rate")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize="small")
    figure.tight_layout()
    return figure


def _plotMains(ax: Axes, mains: list[StrengthPoint]) -> None:
    """The mains as a line with its band (two standard errors)."""
    if not mains:
        return
    x = [p.generation for p in mains]
    ax.fill_between(x, [p.interval[0] for p in mains], [p.interval[1] for p in mains], color="tab:blue", alpha=0.2)
    ax.plot(x, [p.rate for p in mains], color="tab:blue", marker="o", label="main (band: two standard errors)")


def _plotSnapshots(ax: Axes, role: Role, snapshots: list[StrengthPoint]) -> None:
    """A role's snapshots as markers, hollow once pruned; the role labelled once."""
    color, marker = ROLE_STYLE[role]
    for k, p in enumerate(snapshots):
        face = color if p.active else "none"
        label = role.value if k == 0 else None
        ax.plot(p.generation, p.rate, marker=marker, color=color, markerfacecolor=face, linestyle="", label=label)


def boundsFigure(game: Game, registry: Registry, players: Population) -> Figure:
    """How close is the population to the best it could play? Per generation, its
    main against its opponents' Nash mix, between the best of its own pool (the
    lower line: what its sensible scripted players and earlier picks reach) and
    its benchmark (the upper line: a strong player the config names, never a
    member, e.g. one that knows what the population can't)."""
    figure = Figure(figsize=(8.0, 4.5))
    ax = figure.add_subplot()
    rows = boundsRows(game, registry, players)

    def line(rates: list[tuple[int, float | None]]) -> tuple[list[int], list[float]]:
        points = [(g, r) for g, r in rates if r is not None]
        return [g for g, _ in points], [r for _, r in points]

    x, y = line([(g, main) for g, main, _, _ in rows])
    if x:
        ax.plot(x, y, color="tab:blue", marker="o", label="main")
    x, y = line([(g, best) for g, _, best, _ in rows])
    if x:
        ax.plot(x, y, color="grey", linestyle="--", label="best of its pool (lower line)")
    x, y = line([(g, benchmark) for g, _, _, benchmark in rows])
    if x:
        ax.plot(x, y, color="black", linestyle="--", label="benchmark (upper line)")
    opponents = players.opponents(game).name
    ax.set_title(f"{players.name}: against the {opponents} Nash mix, between its pool and its benchmark")
    ax.set_xlabel("generation")
    ax.set_ylabel("win rate")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize="small")
    figure.tight_layout()
    return figure


def exploitabilityFigure(game: Game, registry: Registry) -> Figure:
    """Is there more to learn? How much each population's league exploiter (a
    best response to the start mix) gains on it, and NashConv, their sum: it
    falls towards 0 as the league converges."""
    figure = Figure(figsize=(8.0, 4.5))
    ax = figure.add_subplot()
    rows = exploitability(game, registry)
    for i, players in enumerate(populationsOf(game)):
        points = [(g, gains[i]) for g, gains in rows if gains[i] is not None]
        if points:
            ax.plot(*zip(*points, strict=True), marker="o", label=f"{players.name} best response's gain")
    total = [(g, sum(gain or 0.0 for gain in gains)) for g, gains in rows if None not in gains]
    if total:
        ax.plot(*zip(*total, strict=True), color="black", marker="o", linewidth=2, label="NashConv (all)")
    ax.axhline(0.0, color="grey", linestyle="--")
    ax.set_title("Exploitability: what a best response still gains on the Nash mix (falls towards 0)")
    ax.set_xlabel("generation")
    ax.set_ylabel("win rate gained")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize="small")
    figure.tight_layout()
    return figure


def nashByRoleFigure(registry: Registry, players: Population) -> Figure:
    """Who carries the equilibrium? The population's Nash mix each generation ended
    with, summed by the pool's bots and checkpoints and each role: the networks
    should take over from the pool."""
    figure = Figure(figsize=(8.0, 4.0))
    ax = figure.add_subplot()
    rows = nashByCategory(registry, players)
    if rows:
        x = [g for g, _ in rows]
        ax.stackplot(x, *[[sums[c] for _, sums in rows] for c in CATEGORIES], labels=CATEGORIES, colors=CATEGORY_COLORS)
        ax.legend(loc="upper left", fontsize="small")
    ax.set_title(f"{players.name}: the Nash mix by kind of player")
    ax.set_xlabel("generation")
    ax.set_ylabel("weight in the Nash mix")
    ax.set_ylim(0.0, 1.0)
    figure.tight_layout()
    return figure


def nashMixFigure(registry: Registry, players: Population) -> Figure:
    """Do newer players dominate older ones? One row per generation (the Nash
    mix it ended with), one column per player id: the weight should move to
    the right, onto the newest snapshots."""
    ids, rows = nashRows(registry, players)
    figure = Figure(figsize=(max(6.0, 0.18 * len(ids) + 2.0), max(3.0, 0.3 * len(rows) + 1.5)))
    ax = figure.add_subplot()
    if rows:
        image = ax.imshow(
            [weights for _, weights in rows], aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=1.0
        )
        figure.colorbar(image, ax=ax, label="weight in the Nash mix")
        ax.set_yticks(range(len(rows)), [str(g) for g, _ in rows])
        step = max(1, len(ids) // 30)
        ax.set_xticks(range(0, len(ids), step), [str(i) for i in ids[::step]], rotation=90)
    ax.set_xlabel("player id (order of joining)")
    ax.set_ylabel("generation")
    ax.set_title(f"{players.name}: the Nash mix each generation ended with")
    figure.tight_layout()
    return figure


def payoffFigure(game: Game, registry: Registry) -> Figure:
    """Where are the counters and cycles? The first population's win rate for
    every pair of its players and its opponents' (a symmetric game's: its own),
    coloured around the game's value: red cells favour the row player more than
    the equilibrium does, blue ones the column player."""
    first = populationsOf(game)[0]
    second = first.opponents(game)
    firsts, seconds = registry.players.all(first), registry.players.all(second)
    figure = Figure(figsize=(max(6.0, 0.3 * len(seconds) + 3.0), max(4.0, 0.3 * len(firsts) + 2.0)))
    ax = figure.add_subplot()
    if firsts and seconds and MetaGame.isComplete(firsts, seconds, registry.matches.all()):
        table = MetaGame.of(firsts, seconds, registry.matches.all())
        finished = registry.generations.all(finishedOnly=True)
        value = finished[-1].value if finished and finished[-1].value is not None else float(table.wins.mean())
        value = min(max(value, 0.01), 0.99)
        image = ax.imshow(table.wins, cmap="coolwarm", norm=TwoSlopeNorm(value, 0.0, 1.0), aspect="auto")
        figure.colorbar(image, ax=ax, label=f"the row player's win rate (centre: the game's value, {value:.0%})")
        ax.set_yticks(range(len(firsts)), [_label(p) for p in firsts], fontsize="small")
        ax.set_xticks(range(len(seconds)), [_label(p) for p in seconds], fontsize="small", rotation=90)
    ax.set_xlabel(second.name)
    ax.set_ylabel(first.name)
    ax.set_title("The payoff table of the current players")
    figure.tight_layout()
    return figure


def _label(player) -> str:
    """A bot's name, or a network's id and kind (M main, E main exploiter, L league exploiter, I import)."""
    if player.kind == PlayerKind.bot:
        return player.name
    short = {Role.main: "M", Role.exploiter: "E", Role.leagueExploiter: "L"}
    return f"{player.id} {short[player.role] if player.role is not None else 'I'}"


def progressFigures(game: Game, registry: Registry) -> dict[str, Figure]:
    """Every progress plot by name, the most telling first."""
    every = populationsOf(game)
    figures = {f"{p.name}_bounds": boundsFigure(game, registry, p) for p in every}
    figures |= {f"{p.name}_strength": strengthFigure(game, registry, p) for p in every}
    figures["exploitability"] = exploitabilityFigure(game, registry)
    figures |= {f"{p.name}_nash_by_role": nashByRoleFigure(registry, p) for p in every}
    figures |= {f"{p.name}_nash_mix": nashMixFigure(registry, p) for p in every}
    figures["payoff"] = payoffFigure(game, registry)
    return figures


def writeReport(game: Game, registry: Registry, folder: Path) -> list[Path]:
    """The progress plots as PNG files in `folder`, and in summary.txt the
    summary with its verdict and the standings; returns their paths. The
    league rewrites it every generation."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, figure in progressFigures(game, registry).items():
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=120)
        written.append(path)
    text = folder / "summary.txt"
    finished = len(registry.generations.all(finishedOnly=True))
    report = f"after {finished} generations\n{summary(game, registry)}\n\n{standings(registry, populationsOf(game))}\n"
    text.write_text(report)
    written.append(text)
    return written

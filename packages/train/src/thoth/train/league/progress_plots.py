"""The league's progress plots: matplotlib figures for
TensorBoard and the league's report/ (every generation, and `make
league-report`), after AlphaStar's league plots. Each answers one question
about whether the league still learns.

Figures are built with matplotlib's object API (no pyplot), so they need no
display and leave no global state behind.
"""

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from thoth.core.game import Game
from thoth.core.seats import populations, rivalOf
from thoth.core.side import Side
from thoth.train.league.deployment import deploymentScores
from thoth.train.league.models import PlayerKind, Role
from thoth.train.league.payoff_table import PayoffTable
from thoth.train.league.progress import benchmarkRating, poolBest, ratingPoints, strengthPoints, summary
from thoth.train.league.rating_point import RatingPoint
from thoth.train.league.registry import Registry
from thoth.train.league.standings import standings
from thoth.train.league.strength_point import StrengthPoint

UNPLAYED = "lightgrey"  # a pair that never met, in the payoff table
MEAN_LIMIT = 0.01  # the payoff table's centre stays this far inside (0, 1), where its colour scale needs it
ROLE_STYLE = {Role.main: ("tab:blue", "o"), Role.exploiter: ("tab:red", "s"), Role.leagueExploiter: ("tab:orange", "^")}


def strengthFigure(game: Game, registry: Registry, side: Side) -> Figure:
    """Is the main getting stronger? Each snapshot's win rate against a fixed
    pool (its rivals' pool), by the generation it joined: the mains as a
    line with its band (two standard errors), the exploiters as markers."""
    figure = Figure(figsize=(8.0, 4.5))
    ax = figure.add_subplot()
    points = [p for p in strengthPoints(game, registry, side) if p.games]
    _plotMains(ax, [p for p in points if p.role == Role.main])
    for role in (Role.exploiter, Role.leagueExploiter):
        _plotSnapshots(ax, role, [p for p in points if p.role == role])
    ax.set_title(f"{side.value}: win rate against the {rivalOf(game, side).value} pool (rises while it learns)")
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
    """A role's snapshots as markers, the role labelled once."""
    color, marker = ROLE_STYLE[role]
    if snapshots:
        ax.plot(
            [p.generation for p in snapshots],
            [p.rate for p in snapshots],
            marker=marker,
            color=color,
            linestyle="",
            label=role.value,
        )


def ratingsFigure(game: Game, registry: Registry, side: Side, minGames: int) -> Figure:
    """How strong is the side, and how close to the best it could play? Each
    snapshot's rating by the generation it joined (the framework's one
    rating, fitted from every game the league has played): the mains as a
    line with its band (two standard errors), the exploiters as markers,
    between the best of its own pool (the lower line: what its scripted
    players and imports reach) and its benchmark (the upper line: a player
    that knows what the side can't, so very strong, though not perfect), and
    a star on the deployment pick, the main hardest to beat."""
    figure = Figure(figsize=(8.0, 4.5))
    ax = figure.add_subplot()
    points = ratingPoints(game, registry, side)
    _plotRatedMains(ax, [p for p in points if p.role == Role.main])
    for role in (Role.exploiter, Role.leagueExploiter):
        color, marker = ROLE_STYLE[role]
        rated = [p for p in points if p.role == role]
        if rated:
            ax.plot(
                [p.generation for p in rated],
                [p.rating.value for p in rated],
                marker=marker,
                color=color,
                linestyle="",
                label=role.value,
            )
    _plotBounds(ax, game, registry, side)
    _plotPick(ax, registry, side, points, minGames)
    ax.set_title(f"{side.value}: ratings, between its pool and its benchmark (rise while it learns)")
    ax.set_xlabel("generation it joined")
    ax.set_ylabel("rating (Elo)")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize="small")
    figure.tight_layout()
    return figure


def _plotRatedMains(ax: Axes, mains: list[RatingPoint]) -> None:
    """The mains' ratings as a line with its band (two standard errors)."""
    if not mains:
        return
    x = [p.generation for p in mains]
    low = [p.rating.value - p.rating.margin for p in mains]
    high = [p.rating.value + p.rating.margin for p in mains]
    ax.fill_between(x, low, high, color="tab:blue", alpha=0.2)
    ax.plot(x, [p.rating.value for p in mains], color="tab:blue", marker="o", label="main (band: two standard errors)")


def _plotBounds(ax: Axes, game: Game, registry: Registry, side: Side) -> None:
    """The best of the side's pool and its benchmark, as lines across the plot."""
    best = poolBest(game, registry, side)
    if best is not None:
        ax.axhline(best[1].value, color="grey", linestyle="--", label=f"best of its pool, {best[0].name} (lower line)")
    benchmark = benchmarkRating(game, registry, side)
    if benchmark is not None:
        ax.axhline(benchmark[1].value, color="black", linestyle="--", label=f"benchmark, {benchmark[0]} (upper line)")


def _plotPick(ax: Axes, registry: Registry, side: Side, points: list[RatingPoint], minGames: int) -> None:
    """A star on the deployment pick, the main hardest to beat."""
    scores = deploymentScores(registry, side, minGames)
    pick = next((p for p in points if scores and p.playerId == scores[0].player.id), None)
    if pick is not None:
        ax.scatter(
            [pick.generation],
            [pick.rating.value],
            marker="*",
            s=320,
            color="gold",
            edgecolors="black",
            zorder=5,
            label="deployment pick (the hardest to beat)",
        )


def payoffFigure(game: Game, registry: Registry) -> Figure:
    """Where are the counters and cycles? The first side's win rate for every
    pair of the population that has met (a symmetric game's: the row player's,
    from either seat), coloured around the table's mean: red cells favour the
    rows more than on average, blue ones the columns, grey ones never met."""
    first = game.sides[0]
    second = rivalOf(game, first)
    firsts, seconds = registry.population.players(first), registry.population.players(second)
    figure = Figure(figsize=(max(6.0, 0.3 * len(seconds) + 3.0), max(4.0, 0.3 * len(firsts) + 2.0)))
    ax = figure.add_subplot()
    table = PayoffTable.of(firsts, seconds, registry.matches.all())
    if not np.isnan(table.wins).all():
        mean = min(max(float(np.nanmean(table.wins)), MEAN_LIMIT), 1.0 - MEAN_LIMIT)
        colours = colormaps["coolwarm"].with_extremes(bad=UNPLAYED)
        image = ax.imshow(table.wins, cmap=colours, norm=TwoSlopeNorm(mean, 0.0, 1.0), aspect="auto")
        figure.colorbar(image, ax=ax, label=f"{first.value}'s win rate (centre: the table's mean, {mean:.0%})")
        ax.set_yticks(range(len(firsts)), [_label(p) for p in firsts], fontsize="small")
        ax.set_xticks(range(len(seconds)), [_label(p) for p in seconds], fontsize="small", rotation=90)
    ax.set_xlabel(second.value)
    ax.set_ylabel(first.value)
    ax.set_title("The payoff table of the population")
    figure.tight_layout()
    return figure


def _label(player) -> str:
    """A bot's name, or a network's id and kind (M main, E main exploiter, L league exploiter, I import)."""
    if player.kind == PlayerKind.bot:
        return player.name
    short = {Role.main: "M", Role.exploiter: "E", Role.leagueExploiter: "L"}
    return f"{player.id} {short[player.role] if player.role is not None else 'I'}"


def progressFigures(game: Game, registry: Registry, minGames: int) -> dict[str, Figure]:
    """Every progress plot by name, the most telling first; a worst case
    (the deployment pick's) counts the opponents of `minGames` games or more."""
    sides = populations(game)
    figures = {f"{side.value}_ratings": ratingsFigure(game, registry, side, minGames) for side in sides}
    figures |= {f"{side.value}_strength": strengthFigure(game, registry, side) for side in sides}
    figures["payoff"] = payoffFigure(game, registry)
    return figures


def writeReport(game: Game, registry: Registry, folder: Path, minGames: int) -> list[Path]:
    """The progress plots as PNG files in `folder`, and in summary.txt the
    summary with its verdict and the standings; returns their paths. The
    league rewrites it every generation."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, figure in progressFigures(game, registry, minGames).items():
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=120)
        written.append(path)
    text = folder / "summary.txt"
    finished = len(registry.generations.all(finishedOnly=True))
    text.write_text(
        f"after {finished} generations\n{summary(game, registry)}\n\n"
        f"{standings(registry, populations(game), minGames)}\n"
    )
    written.append(text)
    return written

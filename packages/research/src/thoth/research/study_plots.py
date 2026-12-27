"""A study's progress plot, a matplotlib figure for its report: each agent
of a population rated (the benchmark's ratings, on Elo's scale) by the
benchmark's version: each member at the version it joined (its anchors at
0), and each of the study's other agents just after the latest version it
was measured against. The study's whole progress at a glance: the members
rise version by version, the dead ends below them. Built with matplotlib's
object API (no pyplot), so it needs no display."""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from thoth.core.side import Side
from thoth.train.estimate import Estimate

Point = tuple[float, Estimate]  # where on the versions' axis, and the rating with its noise

AGENT = ("o", 5)  # an agent's marker and its size
MEMBER = ("*", 11)  # a member's


def progressFigure(side: Side, members: Sequence[Point], others: Sequence[Point]) -> Figure:
    """The population's members and the study's other agents by their rating, by version."""
    figure = Figure(figsize=(9.0, 5.5))
    ax = figure.subplots()
    _plotRatings(ax, others, AGENT, "an agent, after the version it was measured against")
    _plotRatings(ax, members, MEMBER, "a member, at the version it joined")
    ax.set_title(f"{side.value}: each agent's rating (the benchmark's, from all its games)")
    ax.set_ylabel("rating (Elo)")
    ax.set_xlabel("the benchmark's version")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower right", fontsize="small")
    figure.tight_layout()
    return figure


def _plotRatings(ax: Axes, points: Sequence[Point], marker: tuple[str, int], label: str) -> None:
    """Each rated agent with its noise."""
    if not points:
        return
    shape, size = marker
    values = [rating.value for _, rating in points]
    margins = [rating.margin for _, rating in points]
    ax.errorbar([at for at, _ in points], values, yerr=margins, fmt=shape, markersize=size, capsize=3, label=label)

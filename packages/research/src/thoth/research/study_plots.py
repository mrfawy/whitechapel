"""A study's progress plot, a matplotlib figure for its report, for one
population: above, its agents by rating (the benchmark's, on Elo's scale) by
the number of the job that made them, in the order the jobs ended, the
benchmark's members coloured apart from the agents tried besides, a line at
each promotion, and a star on the benchmark's best member, the hardest to beat, the agent to
deploy; below, the latest version's mix, the bar every new agent is measured against, as each
job's share, the best member's in the star's colour. The
study's progress at a glance: the members climb, the bar follows. Built with
matplotlib's object API (no pyplot), so it needs no display."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from thoth.core.side import Side
from thoth.research.chart_point import ChartPoint
from thoth.research.study_chart import StudyChart

TRIED = {"fmt": "o", "markersize": 5, "color": "0.55", "label": "tried"}
MEMBER = {"fmt": "o", "markersize": 6, "color": "tab:orange", "label": "in the benchmark (at #0: the anchors)"}
BEST_COLOUR = "gold"
BEST = {  # the one star: the benchmark's best member, the agent to deploy, over its dot
    "marker": "*",
    "s": 260,
    "color": BEST_COLOUR,
    "edgecolors": "black",
    "zorder": 3,
    "label": "the hardest to beat (its worst match the highest): the one to deploy",
}
PROMOTION = {"linestyle": "--", "color": "0.6", "linewidth": 1}
HEIGHTS = (3, 1)  # the ratings' panel's height to the mix's
MAX_TICKS = 20  # job numbers on the axis at most: a long study's are thinned
FULL_SHARE = 115  # the mix panel's top, in percent: room for a full bar's label
MARGIN = 1  # room on the axis past the last job, for a promotion after it


def progressFigure(side: Side, chart: StudyChart) -> Figure:
    """The population's agents by rating above, the latest mix below, both by job number."""
    figure = Figure(figsize=(10.0, 7.0))
    ratings, mix = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": HEIGHTS})
    _ratingsPanel(ratings, side, chart)
    _mixPanel(mix, chart)
    for panel in (ratings, mix):
        for _, at in chart.promotions:
            panel.axvline(at, **PROMOTION)
    mix.set_xlim(-0.5, chart.jobs + MARGIN)
    mix.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS, integer=True))
    mix.set_xlabel("job # (in the order the jobs ended, as the report's table numbers them)")
    figure.tight_layout()
    return figure


def _ratingsPanel(ax: Axes, side: Side, chart: StudyChart) -> None:
    """The agents by rating, the anchors named, the best member starred and named, each promotion's version
    on its line."""
    _plotRatings(ax, chart.tried, TRIED)
    _plotRatings(ax, chart.members, MEMBER)
    for point in (member for member in chart.members if member.at == 0):
        ax.annotate(point.name, (0, point.rating.value), xytext=(8, -3), textcoords="offset points", fontsize="small")
    if chart.best is not None:
        top = chart.best
        ax.scatter([top.at], [top.rating.value], **BEST)
        ax.annotate(
            top.name,
            (top.at, top.rating.value),
            xytext=(-10, 18),
            textcoords="offset points",
            ha="right",
            fontsize="small",
            arrowprops={"arrowstyle": "-", "color": "0.4"},
        )
    for version, at in chart.promotions:
        ax.text(at, 1.01, f"v{version}", transform=ax.get_xaxis_transform(), ha="center", fontsize="small")
    ax.set_title(f"{side.value}: the study's agents by rating; dashed: a promotion raised the bar", pad=18)
    ax.set_ylabel("rating (Elo)")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower right", fontsize="small")


def _plotRatings(ax: Axes, points: tuple[ChartPoint, ...], style: dict) -> None:
    """Each rated agent with its noise."""
    if not points:
        return
    values = [point.rating.value for point in points]
    margins = [point.rating.margin for point in points]
    ax.errorbar([point.at for point in points], values, yerr=margins, capsize=3, **style)


def _mixPanel(ax: Axes, chart: StudyChart) -> None:
    """The latest version's mix, each job's share as a bar with its percent, the best member's in the star's colour."""
    if not chart.mix:
        ax.set_title(f"v{chart.mixVersion}'s mix: not solved yet", fontsize="medium")
        return
    shares = [100 * share for _, share in chart.mix]
    bestAt = chart.best.at if chart.best is not None else None
    colours = [BEST_COLOUR if at == bestAt else MEMBER["color"] for at, _ in chart.mix]
    ax.bar([at for at, _ in chart.mix], shares, width=0.6, color=colours, edgecolor="0.3", linewidth=0.5)
    for (at, _), share in zip(chart.mix, shares, strict=True):
        ax.annotate(
            f"{share:.0f}%", (at, share), xytext=(0, 2), textcoords="offset points", ha="center", fontsize="small"
        )
    ax.set_ylim(0, FULL_SHARE)
    ax.set_ylabel("share (%)")
    ax.set_title(
        f"the bar: v{chart.mixVersion}'s mix, each member weighted by how hard it is for the best (gold)",
        fontsize="medium",
    )
    ax.grid(alpha=0.3, axis="y")

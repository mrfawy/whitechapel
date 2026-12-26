"""A study's progress plot, a matplotlib figure for its report: each
population's agents by when their jobs ended, on the anchors (which never
change: the study's whole progress) and on the active pool (what tells
today's best apart once the anchors are beaten), with the benchmark's
promotions marked. Built with matplotlib's object API (no pyplot), so it
needs no display."""

from collections.abc import Callable, Sequence
from datetime import datetime

from matplotlib.axes import Axes
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num
from matplotlib.figure import Figure

from thoth.core.side import Side
from thoth.research.measured_agent import MeasuredAgent
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.benchmark.promotion import Promotion
from thoth.train.estimate import Estimate

Measure = Callable[[MeasuredAgent], Estimate | None]


def progressFigure(
    side: Side, agents: Sequence[MeasuredAgent], promotions: Sequence[Promotion], logRecord: int
) -> Figure:
    """The population's agents on the anchors (above, with the best so far)
    and on the active pool (below), by when their jobs ended."""
    figure = Figure(figsize=(9.0, 7.0))
    anchors, pool = figure.subplots(2, 1, sharex=True)
    _plotScores(anchors, agents, _onAnchors, best=True)
    anchors.set_title(f"{side.value}: each agent on the benchmark's anchors (fixed: the study's progress)")
    _plotScores(pool, agents, _onPool, best=False)
    pool.set_title(f"on the pool now (log record {logRecord}): the agents measured on it")
    for ax in (anchors, pool):
        _markPromotions(ax, promotions)
        ax.set_ylabel("win rate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    pool.set_xlabel("when its job ended")
    locator = AutoDateLocator()
    pool.xaxis.set_major_locator(locator)
    pool.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    figure.tight_layout()
    return figure


def _plotScores(ax: Axes, agents: Sequence[MeasuredAgent], measure: Measure, *, best: bool) -> None:
    """Each measured agent's score with its noise, and with `best` the best so far as a step line."""
    points = [(agent.ended, estimate) for agent in agents if (estimate := measure(agent)) is not None]
    if not points:
        ax.text(0.5, 0.5, "no agent measured", ha="center", va="center", transform=ax.transAxes)
        return
    times = date2num([when for when, _ in points])
    values = [estimate.value for _, estimate in points]
    ax.errorbar(times, values, yerr=[e.margin for _, e in points], fmt="o", capsize=3, label="an agent (its noise)")
    if best:
        ax.step(times, _bestSoFar(values), where="post", color="tab:green", label="the best so far")
    ax.legend(loc="lower right", fontsize="small")


def _bestSoFar(values: Sequence[float]) -> list[float]:
    best, running = [], 0.0
    for value in values:
        running = max(running, value)
        best.append(running)
    return best


def _markPromotions(ax: Axes, promotions: Sequence[Promotion]) -> None:
    for place, promotion in enumerate(promotions, start=1):
        _markPromotion(ax, place, promotion.when)


def _markPromotion(ax: Axes, place: int, when: datetime) -> None:
    at = float(date2num(when))
    ax.axvline(at, color="tab:red", linestyle="--", alpha=0.6)
    ax.annotate(f"record {place}", (at, 1.0), fontsize="small", color="tab:red", rotation=90, va="top")


def _onAnchors(agent: MeasuredAgent) -> Estimate | None:
    return _estimate(agent.latest, anchorsOnly=True)


def _onPool(agent: MeasuredAgent) -> Estimate | None:
    return _estimate(agent.current, anchorsOnly=False)


def _estimate(score: BenchmarkScore | None, *, anchorsOnly: bool) -> Estimate | None:
    if score is None:
        return None
    return score.anchorsEstimate() if anchorsOnly else score.estimate()

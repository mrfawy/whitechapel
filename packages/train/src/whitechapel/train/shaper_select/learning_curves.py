"""A shaper selection's learning curves (curves.png in its folder): one line per
candidate, its total rate (every eval opponent's games) by the decisions it
trained, so a candidate that learns faster or further shows at a glance.

Built with matplotlib's object API (no pyplot), as the league's plots are: no
display needed and no global state left behind."""

from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from whitechapel.train.shaper_select.candidate_result import CandidateResult
from whitechapel.train.shaper_select.shaper_select_config import ShaperSelectConfig

# categorical hues in a fixed order, a candidate's by its place among the shapers (checked for colour blindness)
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")  # with the hue, so no line is told by its colour alone


def curvesFigure(config: ShaperSelectConfig, results: dict[str, CandidateResult]) -> Figure:
    """Each candidate run so far as a line, in the legend by its hue and marker
    (the report is the same numbers as a table)."""
    figure = Figure(figsize=(8.0, 4.5))
    ax = figure.add_subplot()
    for place, shaper in enumerate(config.shapers):
        if shaper not in results:
            continue
        decisions = [evaluation.decisions for evaluation in results[shaper].evaluations]
        rates = [evaluation.total.rate for evaluation in results[shaper].evaluations]
        label = f"{shaper} (baseline)" if shaper == config.baseline else shaper
        ax.plot(
            decisions,
            rates,
            color=COLORS[place % len(COLORS)],
            marker=MARKERS[place % len(MARKERS)],
            linewidth=2,
            markersize=6,
            label=label,
        )
    run = config.run
    ax.set_title(f"shaper selection {config.name}: {run.side.value}'s {run.metric} rate against its eval opponents")
    ax.set_xlabel("decisions trained")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel(f"{run.metric} rate, every eval opponent")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize="small")
    figure.tight_layout()
    return figure

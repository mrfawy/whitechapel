"""The league's progress plots (doc/rl-review.md R6.4), after AlphaStar's Fig. 4:
matplotlib figures for TensorBoard and `make league-report`.

Figures are built with matplotlib's object API (no pyplot), so they need no
display and leave no global state behind.
"""

from pathlib import Path

from matplotlib.figure import Figure

from rl.side import Side
from training.league.models import Role
from training.league.progress import SENSIBLE_BOT, botReference, nashRows, ratingPoints
from training.league.registry import Registry

ROLE_STYLE = {Role.main: ("tab:blue", "o"), Role.exploiter: ("tab:red", "s"), Role.leagueExploiter: ("tab:orange", "^")}


def nashMixFigure(registry: Registry, side: Side) -> Figure:
    """One row per generation (the Nash mix it ended with), one column per player
    id: weight moving to the right means newer players dominate older ones."""
    ids, rows = nashRows(registry, side)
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
    ax.set_title(f"{side.value}: the Nash mix each generation ended with")
    figure.tight_layout()
    return figure


def ratingsFigure(registry: Registry, side: Side, vsBot: bool = False) -> Figure:
    """Each snapshot by the generation it joined: its rating now (its win rate
    against the other side's Nash mix), or with `vsBot` its win rate against the
    other side's sensible bot; one line per role, hollow once pruned, and the
    side's own sensible bot as the reference line."""
    figure = Figure(figsize=(8.0, 4.5))
    ax = figure.add_subplot()
    points = ratingPoints(registry, side)
    for role in Role:
        mine = sorted((p for p in points if p.role == role), key=lambda p: p.playerId)
        values = [(p, p.vsBot if vsBot else p.rating) for p in mine]
        shown = [(p, value) for p, value in values if value is not None]  # vsBot: only those that met the bot
        if not shown:
            continue
        color, marker = ROLE_STYLE[role]
        ax.plot(
            [p.generation for p, _ in shown], [value for _, value in shown], color=color, alpha=0.6, label=role.value
        )
        for p, value in shown:
            ax.plot(p.generation, value, marker=marker, color=color, markerfacecolor=color if p.active else "none")
    rating, rate = botReference(registry, side)
    reference = rate if vsBot else rating
    if reference is not None:
        ax.axhline(reference, color="grey", linestyle="--", label=f"{SENSIBLE_BOT[side]} bot")
    against = f"the {SENSIBLE_BOT[side.opponent]} bot" if vsBot else "the Nash mix"
    ax.set_title(f"{side.value}: each snapshot's win rate against {against} (hollow: pruned)")
    ax.set_xlabel("generation it joined")
    ax.set_ylabel("win rate")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize="small")
    figure.tight_layout()
    return figure


def progressFigures(registry: Registry) -> dict[str, Figure]:
    """Every progress plot by name: <side>_nash_mix, <side>_ratings, <side>_vs_bot."""
    figures = {}
    for side in Side:
        figures[f"{side.value}_nash_mix"] = nashMixFigure(registry, side)
        figures[f"{side.value}_ratings"] = ratingsFigure(registry, side)
        figures[f"{side.value}_vs_bot"] = ratingsFigure(registry, side, vsBot=True)
    return figures


def writeReport(registry: Registry, folder: Path) -> list[Path]:
    """The progress plots as PNG files in `folder`; returns their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, figure in progressFigures(registry).items():
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=120)
        written.append(path)
    return written

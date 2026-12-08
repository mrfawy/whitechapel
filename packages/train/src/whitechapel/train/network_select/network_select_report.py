"""A network selection's report: per side, each candidate's strength
round by round, its share of the Nash mix, and what its training cost."""

from whitechapel.core.side import Side
from whitechapel.train.network_select.copy_record import CopyRecord
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.training_record import TrainingRecord


def networkSelectReport(
    config: NetworkSelectConfig,
    copies: dict[str, CopyRecord],
    rounds: list[RoundRecord],
    trainings: list[TrainingRecord],
    reason: str | None,
) -> str:
    lines = [
        f"network selection {config.name}: "
        + (f"{len(rounds) - 1} rounds after the warm-up; " if rounds else "warming up; ")
        + (reason or "running"),
        f"each round: every candidate still in trains {config.budget:,} decisions against the other side's Nash mix "
        f"({config.epsilon:.0%} of it spread evenly); then the pairings play {config.games} games, and a candidate "
        f"clearly behind its side's best {config.dropAfter} rounds in a row is dropped, down to {config.finalists}",
    ]
    if rounds:
        first = config.sides[0]
        lines.append(
            f"Nash value ({first.value}'s win rate, both sides at their mix): " + roundCells(r.value for r in rounds)
        )
        moves = [rounds[i].movedFrom(rounds[i - 1]) for i in range(1, len(rounds))]
        if moves:
            lines.append(
                "how far the mixes moved (total variation, the larger side): "
                + "  ".join(f"r{i} {m:.2f}" for i, m in enumerate(moves, start=1))
                + f" (stable under {config.stableBelow} for {config.stableRounds} rounds)"
            )
    for side in config.sides:
        lines += ["", *sideTable(config, side, copies, rounds, trainings)]
    if rounds and rounds[-1].dropped:
        lines += ["", "dropped: " + ", ".join(f"{name} after r{n}" for name, n in rounds[-1].dropped.items())]
    lines += [
        "",
        "copy: the warm-up copy's win rate next to its teacher's (failed: under the warm-up's pass share)",
        "r0, r1, ...: win rate against the other side's Nash mix after each round; ±: the last one's 95% margin",
        "nash: share of the side's Nash mix after the last round (out: dropped after that round); "
        "decisions, minutes, dec/s: its training so far",
        "gain/100k: points gained since r0 for each 100k decisions trained",
    ]
    return "\n".join(lines)


def sideTable(
    config: NetworkSelectConfig,
    side: Side,
    copies: dict[str, CopyRecord],
    rounds: list[RoundRecord],
    trainings: list[TrainingRecord],
) -> list[str]:
    candidates = config.of(side)
    byRound = [record.strengths()[side] for record in rounds]
    header = ["id", "network", "weights", "copy", *(f"r{r.round}" for r in rounds)]
    header += ["±", "nash", "decisions", "minutes", "dec/s", "gain/100k"] if rounds else []
    rows = []
    for i, candidate in enumerate(candidates):
        copy = copies.get(candidate.id)
        row = [candidate.id, candidate.network.name]
        row += [f"{copy.weights:,}", copyCell(copy)] if copy else ["", "not copied yet"]
        if rounds:
            rates = [rate[i] for rate, _ in byRound]
            own = [t for t in trainings if t.candidate == candidate.id]
            decisions, minutes = sum(t.decisions for t in own), sum(t.minutes for t in own)
            row += [f"{rate:.0%}" for rate in rates]
            dropped = rounds[-1].dropped.get(candidate.id)
            share = f"out r{dropped}" if dropped is not None else f"{rounds[-1].nash(side)[i]:.2f}"
            row += [f"{byRound[-1][1][i]:.0%}", share, f"{decisions:,}", f"{minutes:.0f}"]
            row += [f"{decisions / (60 * minutes):.0f}" if minutes else "-"]
            row += [f"{100 * (rates[-1] - rates[0]) / (decisions / 100_000):+.1f}" if decisions else "-"]
        rows.append(row)
    if rounds:  # those still in first, then the last round's rate
        rows.sort(key=lambda row: (row[5 + len(rounds)].startswith("out"), -float(row[3 + len(rounds)].rstrip("%"))))
    title = f"{side.value} candidates" + (", strongest after the last round first" if rounds else "")
    return [title, *table([header, *rows])]


def copyCell(copy: CopyRecord) -> str:
    return f"{copy.rate:.0%} ({copy.teacherRate:.0%})" + ("" if copy.passed else " failed")


def roundCells(values) -> str:
    return "  ".join(f"r{i} {value:.0%}" for i, value in enumerate(values))


def table(rows: list[list[str]]) -> list[str]:
    """Rows as aligned columns: text to the left, numbers to the right."""
    widths = [max(len(row[c]) for row in rows if c < len(row)) for c in range(len(rows[0]))]
    lines = []
    for row in rows:
        cells = [
            cell.ljust(width) if c < 2 or c == 3 else cell.rjust(width)
            for c, (cell, width) in enumerate(zip(row, widths, strict=False))
        ]
        lines.append("  ".join(cells).rstrip())
    return lines

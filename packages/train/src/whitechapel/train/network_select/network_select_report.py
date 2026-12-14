"""A network selection's report: per side, each candidate's strength
round by round and on average, its share of the Nash mix, what its training
cost, and which candidates the rounds can't tell from the best (the cheapest of
them is the pick when nobody is clearly better)."""

from whitechapel.core.side import Side
from whitechapel.train.estimate import NOISE_Z, Estimate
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
        "r0, r1, ...: win rate against the other side's Nash mix after each round; "
        "±: the last one's margin of two standard errors",
        "mean, ±: the mean of the rounds after training (r1 on) and its margin of two standard errors; "
        "a single round is noisy",
        "nash: share of the side's Nash mix after the last round (out: dropped after that round); "
        "decisions, minutes, dec/s: its training so far; min/round: its minutes per round of training",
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
    trained = byRound[1:]  # the rounds after some training: r0 is the warm-up copies
    header = ["id", "network", "weights", "copy", *(f"r{r.round}" for r in rounds)]
    header += ["±", "mean", "±"] if trained else ["±"] if rounds else []
    header += ["nash", "decisions", "minutes", "min/round", "dec/s", "gain/100k"] if rounds else []
    rows, keys, means, costs = [], [], {}, {}
    for i, candidate in enumerate(candidates):
        copy = copies.get(candidate.id)
        row = [candidate.id, candidate.network.name]
        row += [f"{copy.weights:,}", copyCell(copy)] if copy else ["", "not copied yet"]
        dropped = rounds[-1].dropped.get(candidate.id) if rounds else None
        rate = 0.0
        if rounds:
            rates = [strengths[i] for strengths, _ in byRound]
            own = [t for t in trainings if t.candidate == candidate.id]
            decisions, minutes = sum(t.decisions for t in own), sum(t.minutes for t in own)
            row += [f"{each:.0%}" for each in rates] + [f"{byRound[-1][1][i]:.0%}"]
            rate = rates[-1]
            if trained:
                rate, margin = meanOf([(strengths[i], margins[i]) for strengths, margins in trained])
                row += [f"{rate:.0%}", f"{margin:.0%}"]
                if dropped is None:
                    means[candidate.id] = (rate, margin)
            share = f"out r{dropped}" if dropped is not None else f"{rounds[-1].nash(side)[i]:.2f}"
            perRound = minutes / len({t.round for t in own}) if own else 0.0
            costs[candidate.id] = perRound
            row += [share, f"{decisions:,}", f"{minutes:.0f}", f"{perRound:.0f}" if own else "-"]
            row += [f"{decisions / (60 * minutes):.0f}" if minutes else "-"]
            row += [f"{100 * (rates[-1] - rates[0]) / (decisions / 100_000):+.1f}" if decisions else "-"]
        rows.append(row)
        keys.append((dropped is not None, -rate))
    if rounds:  # those still in first, then by the mean after training (the last round's rate before)
        rows = [row for _, row in sorted(zip(keys, rows, strict=True), key=lambda pair: pair[0])]
    by = "mean after training" if trained else "last round"
    title = f"{side.value} candidates" + (f", strongest on the {by} first" if rounds else "")
    lines = [title, *table([header, *rows])]
    if len(means) > 1:
        lines.append(level(side, candidates, means, costs, len(trained)))
    return lines


def meanOf(rounds: list[tuple[float, float]]) -> tuple[float, float]:
    """The mean of rates with their margins, and its own margin (the rounds'
    games are independent)."""
    mean = Estimate.mean([_estimate(rate, margin) for rate, margin in rounds])
    return mean.value, mean.margin


def level(side: Side, candidates, means: dict[str, tuple[float, float]], costs: dict[str, float], rounds: int) -> str:
    """The candidates still in that the rounds can't tell from the side's best
    (their means differ by less than the difference's margin), and the
    cheapest of them to train: when nobody is clearly better, the cheapest is
    the pick."""
    best = max(means, key=lambda name: means[name][0])
    leader = _estimate(*means[best])
    tied = [name for name, (rate, margin) in means.items() if not leader.clearlyAbove(_estimate(rate, margin))]
    cheapest = min(tied, key=lambda name: (costs[name], name))
    network = next(c.network.name for c in candidates if c.id == cheapest)
    return (
        f"{side.value}: level with the best ({best}) on the mean of {rounds} rounds: {', '.join(sorted(tied))}; "
        f"the cheapest of them: {cheapest} ({network}, {costs[cheapest]:.0f} minutes a round)"
    )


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


def _estimate(rate: float, margin: float) -> Estimate:
    """A rate and its margin (NOISE_Z standard errors) as an Estimate."""
    return Estimate(rate, (margin / NOISE_Z) ** 2)

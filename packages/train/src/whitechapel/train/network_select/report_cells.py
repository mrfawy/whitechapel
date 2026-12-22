"""The cells of a network selection's report, and its tables' alignment."""

from whitechapel.train.estimate import NOISE_Z, Estimate
from whitechapel.train.network_select.copy_record import CopyRecord


def meanOf(rounds: list[tuple[float, float]]) -> tuple[float, float]:
    """The mean of rates with their margins, and its own margin (the rounds'
    games are independent)."""
    mean = Estimate.mean([_estimate(rate, margin) for rate, margin in rounds])
    return mean.value, mean.margin


def level(
    population: str, candidates, means: dict[str, tuple[float, float]], costs: dict[str, float], rounds: int
) -> str:
    """The candidates still in that the rounds can't tell from their
    population's best (their means differ by less than the difference's
    margin), and the cheapest of them to train: when nobody is clearly better,
    the cheapest is the pick. `population` is its name, which leads the line."""
    best = max(means, key=lambda name: means[name][0])
    leader = _estimate(*means[best])
    tied = [name for name, (rate, margin) in means.items() if not leader.clearlyAbove(_estimate(rate, margin))]
    cheapest = min(tied, key=lambda name: (costs[name], name))
    network = next(c.network.name for c in candidates if c.id == cheapest)
    return (
        f"{population}: level with the best ({best}) on the mean of {rounds} rounds: {', '.join(sorted(tied))}; "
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

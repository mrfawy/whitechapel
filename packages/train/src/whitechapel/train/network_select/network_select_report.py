"""A network selection's report: per population, each candidate's strength
round by round and on average, its share of the Nash mix, what its training
cost, and which candidates the rounds can't tell from the best (the cheapest of
them is the pick when nobody is clearly better)."""

from whitechapel.train.network_select.copy_record import CopyRecord
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.population_table import PopulationTable
from whitechapel.train.network_select.report_cells import roundCells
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
        f"each round: every candidate still in trains {config.budget:,} decisions against its opponents' Nash mix "
        f"({config.epsilon:.0%} of it spread evenly); then the pairs play {config.games} games, and a candidate "
        f"clearly behind its population's best {config.dropAfter} rounds in a row is dropped, down to "
        f"{config.finalists}",
    ]
    lines += roundLines(config, rounds)
    for players in config.populations:
        lines += ["", *PopulationTable(config, players, copies, rounds, trainings).lines()]
    if rounds and rounds[-1].dropped:
        lines += ["", "dropped: " + ", ".join(f"{name} after r{n}" for name, n in rounds[-1].dropped.items())]
    lines += ["", *LEGEND]
    return "\n".join(lines)


def roundLines(config: NetworkSelectConfig, rounds: list[RoundRecord]) -> list[str]:
    """The game's value round by round, and how far the mixes moved."""
    if not rounds:
        return []
    lines = [
        f"Nash value ({config.populations[0].name}'s win rate against its opponents, both at their mix): "
        + roundCells(r.value for r in rounds)
    ]
    moves = [rounds[i].movedFrom(rounds[i - 1]) for i in range(1, len(rounds))]
    if moves:
        lines.append(
            "how far the mixes moved (total variation, the largest population's): "
            + "  ".join(f"r{i} {m:.2f}" for i, m in enumerate(moves, start=1))
            + f" (stable under {config.stableBelow} for {config.stableRounds} rounds)"
        )
    return lines


LEGEND = [
    "copy: the warm-up copy's win rate next to its teacher's (failed: under the warm-up's pass share)",
    "r0, r1, ...: win rate against its opponents' Nash mix after each round (a symmetric game's: its own "
    "population's, from both seats); "
    "±: the last one's margin of two standard errors",
    "mean, ±: the mean of the rounds after training (r1 on) and its margin of two standard errors; "
    "a single round is noisy",
    "nash: share of the population's Nash mix after the last round (out: dropped after that round); "
    "decisions, minutes, dec/s: its training so far; min/round: its minutes per round of training",
    "gain/100k: points gained since r0 for each 100k decisions trained",
]

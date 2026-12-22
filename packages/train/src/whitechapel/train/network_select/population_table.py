from whitechapel.core.population import Population
from whitechapel.train.network_select.copy_record import CopyRecord
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.report_cells import copyCell, level, meanOf, table
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.training_record import TrainingRecord


class PopulationTable:
    """One population's table in a network selection's report: per candidate, its
    warm-up copy, its strength round by round and on average, its share of the
    Nash mix and what its training cost; then which candidates the rounds can't
    tell from the best."""

    def __init__(
        self,
        config: NetworkSelectConfig,
        players: Population,
        copies: dict[str, CopyRecord],
        rounds: list[RoundRecord],
        trainings: list[TrainingRecord],
    ):
        self.config, self.players, self.copies, self.rounds, self.trainings = config, players, copies, rounds, trainings
        self.byRound = [record.strengths()[players.name] for record in rounds]
        self.trained = self.byRound[1:]  # the rounds after some training: r0 is the warm-up copies
        self.means: dict[str, tuple[float, float]] = {}  # the candidates still in: their mean after training
        self.costs: dict[str, float] = {}  # their minutes a round of training

    def lines(self) -> list[str]:
        candidates = self.config.of(self.players)
        rows, keys = [], []
        for i, candidate in enumerate(candidates):
            row, key = self._row(i, candidate.id, candidate.network.name)
            rows.append(row)
            keys.append(key)
        if self.rounds:  # those still in first, then by the mean after training (the last round's rate before)
            rows = [row for _, row in sorted(zip(keys, rows, strict=True), key=lambda pair: pair[0])]
        by = "mean after training" if self.trained else "last round"
        title = f"{self.players.name} candidates" + (f", strongest on the {by} first" if self.rounds else "")
        lines = [title, *table([self._header(), *rows])]
        if len(self.means) > 1:
            lines.append(level(self.players.name, candidates, self.means, self.costs, len(self.trained)))
        return lines

    def _header(self) -> list[str]:
        header = ["id", "network", "weights", "copy", *(f"r{r.round}" for r in self.rounds)]
        header += ["±", "mean", "±"] if self.trained else ["±"] if self.rounds else []
        header += ["nash", "decisions", "minutes", "min/round", "dec/s", "gain/100k"] if self.rounds else []
        return header

    def _row(self, i: int, candidate: str, network: str) -> tuple[list[str], tuple[bool, float]]:
        """The candidate's cells, and where it sorts (those still in first, the strongest first)."""
        copy = self.copies.get(candidate)
        row = [candidate, network]
        row += [f"{copy.weights:,}", copyCell(copy)] if copy else ["", "not copied yet"]
        if not self.rounds:
            return row, (False, -0.0)
        dropped = self.rounds[-1].dropped.get(candidate)
        rates = [strengths[i] for strengths, _ in self.byRound]
        row += [f"{each:.0%}" for each in rates] + [f"{self.byRound[-1][1][i]:.0%}"]
        rate = rates[-1]
        if self.trained:
            rate, margin = meanOf([(strengths[i], margins[i]) for strengths, margins in self.trained])
            row += [f"{rate:.0%}", f"{margin:.0%}"]
            if dropped is None:
                self.means[candidate] = (rate, margin)
        share = f"out r{dropped}" if dropped is not None else f"{self.rounds[-1].nash(self.players)[i]:.2f}"
        return row + [share, *self._costCells(candidate, rates)], (dropped is not None, -rate)

    def _costCells(self, candidate: str, rates: list[float]) -> list[str]:
        """What the candidate's training cost: decisions, minutes, minutes a
        round, decisions a second and gain per 100k decisions."""
        own = [t for t in self.trainings if t.candidate == candidate]
        decisions, minutes = sum(t.decisions for t in own), sum(t.minutes for t in own)
        perRound = minutes / len({t.round for t in own}) if own else 0.0
        self.costs[candidate] = perRound
        return [
            f"{decisions:,}",
            f"{minutes:.0f}",
            f"{perRound:.0f}" if own else "-",
            f"{decisions / (60 * minutes):.0f}" if minutes else "-",
            f"{100 * (rates[-1] - rates[0]) / (decisions / 100_000):+.1f}" if decisions else "-",
        ]

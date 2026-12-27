from collections.abc import Sequence
from dataclasses import dataclass

from thoth.core.seats import populationOf, populations
from thoth.core.side import Side
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.benchmark.contestant import specName
from thoth.train.benchmark.entrant import Entrant

Agents = Sequence[tuple[Side, str]]  # agents, each with the side it plays


@dataclass(frozen=True)
class Promoter:
    """Who joins a benchmark's members, measured with `ruler` against its
    active mix (every score cached): a candidate joins its population when it
    beats the mix (BenchmarkScore.beatsTheMix), since no mix of the members
    already in does as well against their rivals. The members never leave."""

    ruler: BenchmarkRuler

    def candidates(self, agents: Agents) -> tuple[BenchmarkScore, ...]:
        """Each agent's score against the mix, in the order given (a member already: ValueError)."""
        game, members = self.ruler.game, self.ruler.mix.members
        for side, agent in agents:
            population = populationOf(game, side).value
            if specName(agent) in members[population]:
                raise ValueError(f"{specName(agent)} is a member of {population}'s population already")
        return tuple(self.ruler.score(agent, side) for side, agent in agents)

    def promote(self, candidates: Sequence[BenchmarkScore], source: str | None) -> int | None:
        """The candidates that beat the mix joined to their populations in a
        new version: their matches against every rival member played, its
        mixes solved; its number (None: none joined, no version made)."""
        joining = [score for score in candidates if score.beatsTheMix()]
        if not joining:
            return None
        game = self.ruler.game
        added = {
            population.value: tuple(_entrant(s) for s in joining if populationOf(game, game.side(s.side)) == population)
            for population in populations(game)
        }
        version = self.ruler.store.promote(source, added)
        self.ruler.completeVersion()
        return version


def _entrant(score: BenchmarkScore) -> Entrant:
    return Entrant(score.agent, score.estimate())

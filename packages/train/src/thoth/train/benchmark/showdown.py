from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from thoth.core.seats import populationOf, populations, rivalOf
from thoth.core.side import Side
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler, specName
from thoth.train.benchmark.challenger import Challenger
from thoth.train.benchmark.pool_showdown import PoolShowdown
from thoth.train.benchmark.promotion import Promotion

Agents = Sequence[tuple[Side, str]]  # agents, each with the side it plays


@dataclass(frozen=True)
class Showdown:
    """Who holds a benchmark's challenger slots, measured with `ruler` on its
    active pool (every score cached). A pool's candidates are its current
    challengers and the agents given that would join it, those of the
    population it is made of (the other side's, a symmetric game's own); each
    is ranked by its score as an agent of its own population against that
    population's pool, so a Jack that would join the police's pool is ranked
    against the police's best. The best of them, as many as the pool has
    slots, hold the slots; the anchors never change. Ranking against the
    whole pool, not the latest champion, keeps the challengers from
    following self-play round a circle."""

    ruler: BenchmarkRuler

    def pools(self, agents: Agents) -> tuple[PoolShowdown, ...]:
        """Every pool's showdown, with the `agents` given as candidates."""
        return tuple(self.poolShowdown(pool, agents) for pool in populations(self.ruler.game))

    def poolShowdown(self, pool: Side, agents: Agents) -> PoolShowdown:
        """The showdown of `pool`'s population's pool."""
        game = self.ruler.game
        current = self.ruler.pool.challengersOf(game, pool)
        candidates = {challenger.agent: game.side(challenger.side) for challenger in current}
        for side, agent in agents:
            if populationOf(game, side) == rivalOf(game, pool):
                candidates.setdefault(specName(agent), side)
        anchors = {specName(anchor.spec) for anchor in self.ruler.benchmark.anchorsOf(game, pool)}
        clash = sorted(candidates.keys() & anchors)
        if clash:
            raise ValueError(f"{', '.join(clash)}: an anchor of {pool.value}'s pool, in it already")
        ranked = sorted((self.challenger(agent, side) for agent, side in candidates.items()), key=_bestFirst)
        holding = tuple(challenger.agent for challenger in current)
        return PoolShowdown(pool.value, self.ruler.benchmark.challengers, tuple(ranked), holding)

    def challenger(self, agent: str, side: Side) -> Challenger:
        """`agent` as a candidate: its score as `side` against its population's pool."""
        score = self.ruler.score(agent, side).estimate()
        return Challenger(agent, side.value, score.value, score.variance)

    def promote(self, showdowns: Sequence[PoolShowdown], source: str | None) -> int | None:
        """The showdowns' slots appended to the benchmark's log, when any of
        them changes; the record's place (None: nothing appended)."""
        if not any(showdown.changed for showdown in showdowns):
            return None
        promotion = Promotion(
            datetime.now(),
            source,
            {showdown.side: showdown.chosen for showdown in showdowns},
            {showdown.side: showdown.replaced for showdown in showdowns},
        )
        return BenchmarkLog(self.ruler.game.name).append(promotion)


def _bestFirst(challenger: Challenger) -> float:
    return -challenger.score

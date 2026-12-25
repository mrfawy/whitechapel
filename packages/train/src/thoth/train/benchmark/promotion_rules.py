from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from thoth.agents.paths import portable
from thoth.core.seats import populations, rivalOf
from thoth.core.side import Side
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.benchmark.pool_proposal import PoolProposal
from thoth.train.benchmark.promotion_candidate import PromotionCandidate
from thoth.train.benchmark.proposal import Proposal

Agents = Mapping[str, Sequence[str]]  # agents by their population's side value, in the order they were measured


@dataclass(frozen=True)
class PromotionRules:
    """When a benchmark version's pool should change, and how, measured with
    `ruler` (every score cached): a promotion of a population's pool is due
    when its kept best's mean is above `threshold`, the pool no longer telling
    agents apart. It would add the kept agents of the population the pool's
    members belong to (the other side's, or a symmetric game's own) that are
    at least as strong as the pool's strongest member, both measured as agents
    of that population: no member clearly above them, by the trainer's one
    rule for noise; and retire the members every agent of the pool's
    population measured on the version beats beyond noise. Older strong
    members stay, so a ruler can't follow self-play round a circle. The
    rules propose; a person approves."""

    ruler: BenchmarkRuler
    threshold: float

    def proposal(self, kept: Agents, measured: Agents) -> Proposal:
        """The proposal from each population's `kept` agents (the last its kept
        best) and every one `measured` on the version."""
        game = self.ruler.game
        pools = tuple(self.poolProposal(side, kept, measured) for side in populations(game))
        return Proposal(game.name, self.ruler.benchmark.version, pools)

    def poolProposal(self, side: Side, kept: Agents, measured: Agents) -> PoolProposal:
        """The proposal for `side`'s pool."""
        own = kept.get(side.value, ())
        if not own:
            return PoolProposal(side.value, self.threshold)
        best = self.ruler.score(own[-1], side)
        if best.estimate().value <= self.threshold:
            return PoolProposal(side.value, self.threshold, best)
        rival = rivalOf(self.ruler.game, side)
        strongest = self._strongest(side)
        return PoolProposal(
            side.value,
            self.threshold,
            best,
            self.ruler.score(best.agent, side, fresh=True),
            strongest,
            self._additions(side, kept.get(rival.value, ()), strongest),
            self._retirements(side, measured),
        )

    def _strongest(self, side: Side) -> BenchmarkScore:
        """The strongest member of `side`'s pool, measured as an agent of the population it belongs to."""
        rival = rivalOf(self.ruler.game, side)
        pool = self.ruler.benchmark.pool(self.ruler.game, side)
        return max((self.ruler.score(member.spec, rival) for member in pool), key=_mean)

    def _additions(
        self, side: Side, agents: Sequence[str], strongest: BenchmarkScore
    ) -> tuple[PromotionCandidate, ...]:
        """The `agents` not in `side`'s pool yet that its strongest member is
        not clearly stronger than, each measured on fresh seeds too."""
        rival = rivalOf(self.ruler.game, side)
        members = {portable(member.spec) for member in self.ruler.benchmark.pool(self.ruler.game, side)}
        scores = [self.ruler.score(agent, rival) for agent in agents if portable(agent) not in members]
        strong = [score for score in scores if not _clearlyStronger(strongest, score)]
        return tuple(PromotionCandidate(score, self.ruler.score(score.agent, rival, fresh=True)) for score in strong)

    def _retirements(self, side: Side, measured: Agents) -> tuple[str, ...]:
        """The members of `side`'s pool every measured agent of it beats."""
        pool = self.ruler.benchmark.pool(self.ruler.game, side)
        return tuple(member.label for member in pool if self._beatenByAll(member.label, side, measured))

    def _beatenByAll(self, member: str, side: Side, measured: Agents) -> bool:
        """Whether every agent of `side` measured on the version beats `member` (none measured: no)."""
        scores = [self.ruler.score(agent, side) for agent in measured.get(side.value, ())]
        return bool(scores) and all(score.beats(member) for score in scores)


def _mean(score: BenchmarkScore) -> float:
    return score.estimate().value


def _clearlyStronger(member: BenchmarkScore, candidate: BenchmarkScore) -> bool:
    return member.estimate().clearlyAbove(candidate.estimate())

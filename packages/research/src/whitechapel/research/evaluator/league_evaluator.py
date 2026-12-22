import math
from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.research.contracts.result import Result
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.contracts.verdict import Verdict
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.study_game import leagueFolder, roundsOf
from whitechapel.train import paths
from whitechapel.train.estimate import NOISE_Z
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.comparison import Comparison


@dataclass(frozen=True)
class LeagueEvaluator:
    """Did a population's player get better? (doc/universal-trainer.md, "Evaluator").
    It plays no games: after a generation it reads the league's own verdict
    (train/league/pool_judge.py: the new main against the best earlier main,
    the highest worst case, both on the same games against the population's
    fixed pool until the signal is clear, with a cap; the first generation's
    main alone, level). After a warm-up round: the copy's agreement with its
    teacher on held-out decisions against the round before's. Better or worse
    only beyond two standard errors of the difference."""

    config: ResearchConfig
    game: Game

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]:
        every = populationsOf(self.game)
        if unit.kind == UnitKind.warmupRound:
            return tuple(v for p in every if (v := self._round(p)) is not None)
        with Registry(self._registryPath()) as registry:
            return tuple(self._generation(registry, p, unit.number) for p in every)

    def _registryPath(self):
        return paths.registryPath(leagueFolder(self.config))

    def _round(self, players: Population) -> Verdict | None:
        records = roundsOf(self.config, players)
        if not records:
            return None
        now = records[-1].agreement
        if len(records) == 1:
            return Verdict.judged(players.name, now.value, None, now.margin)
        before = records[-2].agreement
        noise = NOISE_Z * math.sqrt(now.variance + before.variance)
        return Verdict.judged(players.name, now.value, before.value, noise)

    def _generation(self, registry: Registry, players: Population, generation: int) -> Verdict:
        """The league's verdict for the population in the generation; level with nothing to compare without one."""
        answer = registry.poolVerdicts.answer(generation, players)
        if answer is None:
            return Verdict.judged(players.name, 0.0, None, 0.0)
        return _verdictOf(players, answer)


def _verdictOf(players: Population, answer: Comparison) -> Verdict:
    bestSoFar = answer.incumbent.rate if answer.incumbent is not None else None
    return Verdict(players.name, Result(answer.difference.value), answer.candidate.rate, bestSoFar, answer.noise)

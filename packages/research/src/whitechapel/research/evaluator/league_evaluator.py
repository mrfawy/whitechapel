import math
from dataclasses import dataclass, field

from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.research.contracts.result import Result
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.contracts.verdict import Verdict
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.study_game import leagueFolder, poolRuleOf, roundsOf
from whitechapel.train import paths
from whitechapel.train.estimate import NOISE_Z
from whitechapel.train.league.deployment import deploymentScores
from whitechapel.train.league.models import Role
from whitechapel.train.league.progress import pool
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches import matches
from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.matches.matchup import Matchup
from whitechapel.train.matches.paired_test import PairedTest

CHANGE_SEEDS = 400_000_000  # the changes' verdicts, apart from the league's games
SEEDS_PER_CHANGE = 10_000_000  # each change's verdict on seeds of its own


@dataclass(frozen=True)
class LeagueEvaluator:
    """Did a population's player get better? (doc/universal-trainer.md, "Evaluator").
    It plays no games: after a generation it reads the league's own verdict
    (train/league/pool_judge.py: the new main against the best earlier main,
    the highest worst case, both on the same games against the population's
    fixed pool until the signal is clear, with a cap; the first generation's
    main alone, level). After a warm-up round: the copy's agreement with its
    teacher on held-out decisions against the round before's. Better or worse
    only beyond two standard errors of the difference.

    A change's verdict, at the end of its trial, is the one it plays: each
    population's latest main against the deployment pick from when the change
    was decided, on the fixed pool, by the league's rule for its generations'
    verdicts (study_game.poolRuleOf). Gains that are too small to show in one
    generation add up over the trial."""

    config: ResearchConfig
    game: Game
    play: MatchPlayer = field(default=matches.playJobs)

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]:
        every = populationsOf(self.game)
        if unit.kind == UnitKind.warmupRound:
            return tuple(v for p in every if (v := self._round(p)) is not None)
        with Registry(self._registryPath()) as registry:
            return tuple(self._generation(registry, p, unit.number) for p in every)

    def standing(self) -> dict[str, str]:
        if not self._registryPath().exists():
            return {}
        with Registry(self._registryPath()) as registry:
            picks = ((p, deploymentScores(registry, p)) for p in populationsOf(self.game))
            return {p.name: scores[0].player.spec for p, scores in picks if scores}

    def judgeChange(self, before: dict[str, str], seed: int) -> tuple[Verdict, ...]:
        matchups = self._changeMatchups(before, CHANGE_SEEDS + SEEDS_PER_CHANGE * seed)
        test = PairedTest(poolRuleOf(self.config), self.config.evaluationWorkers, self.play)
        return tuple(_verdictOf(m.population, test.run(self.game, m)) for m in matchups)

    def _changeMatchups(self, before: dict[str, str], seed: int) -> list[Matchup]:
        """Per population with a player to beat: its latest main against it, on its fixed pool."""
        with Registry(self._registryPath()) as registry:
            every = (self._changeMatchup(registry, p, before.get(p.name), seed) for p in populationsOf(self.game))
            return [m for m in every if m is not None]

    def _changeMatchup(self, registry: Registry, players: Population, rival: str | None, seed: int) -> Matchup | None:
        """None when there is nobody to compare: no pick before the change, no main since, or no fixed pool."""
        main = registry.players.latestChampion(players, Role.main)
        fixed = tuple(o.spec for o in pool(self.game, registry, players))
        if rival is None or main is None or not fixed:
            return None
        if main.spec == rival:  # no main has joined since the change
            return None
        return Matchup(players, main.spec, rival, fixed, (1.0,) * len(fixed), seed)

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

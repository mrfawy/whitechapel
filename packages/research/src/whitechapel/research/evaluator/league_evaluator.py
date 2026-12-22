import math
from dataclasses import dataclass, field

from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.research.contracts.result import Result
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.contracts.verdict import Verdict
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.study_game import leagueFolder, roundsOf
from whitechapel.train import paths
from whitechapel.train.diagnostics.paired_test import Matchup, PairedTest
from whitechapel.train.estimate import NOISE_Z
from whitechapel.train.league.deployment import deploymentScores
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.models import Player, Role
from whitechapel.train.league.progress import pool, strength
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_player import MatchPlayer

EVALUATION_SEEDS = 300_000_000  # the evaluation's games, apart from the league's
GENERATION_SEEDS = 10_000_000  # each generation's evaluation on seeds of its own


@dataclass(frozen=True)
class LeagueEvaluator:
    """Did a population's player get better? (doc/universal-trainer.md, "Evaluator").
    After a generation: its new main against the best earlier main (the highest
    worst case, the deployment pick's rule), both on the same games against the
    population's fixed opponents, until the signal is clear (train/diagnostics/
    paired_test.py), with a cap. After a warm-up round: the copy's agreement with
    its teacher on held-out decisions against the round before's. Better or
    worse only beyond two standard errors of the difference."""

    config: ResearchConfig
    game: Game
    play: MatchPlayer = field(default=matches.playJobs)

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]:
        every = populationsOf(self.game)
        if unit.kind == UnitKind.warmupRound:
            return tuple(v for p in every if (v := self._round(p)) is not None)
        with Registry(paths.registryPath(leagueFolder(self.config))) as registry:
            return tuple(self._generation(registry, p, unit.number) for p in every)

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
        mains = [p for p in registry.players.all(players, activeOnly=False) if p.role == Role.main]
        candidate = next((p for p in mains if p.generation == generation), None)
        if candidate is None:
            return Verdict.judged(players.name, 0.0, None, 0.0)
        incumbent = self._incumbent(registry, players, generation)
        if incumbent is None:
            point = strength(self.game, registry, MatchTotals(registry.matches.all()), candidate)
            return Verdict.judged(players.name, point.rate, None, point.record.estimate().margin)
        opponents = tuple(o.spec for o in pool(self.game, registry, players))
        seed = EVALUATION_SEEDS + GENERATION_SEEDS * generation
        test = PairedTest(
            self.config.evaluationBatch, self.config.evaluationMargin, self.config.evaluationMaxPairs,
            self.config.evaluationWorkers, self.play,
        )  # fmt: skip
        answer = test.run(self.game, Matchup(players, candidate.spec, incumbent.spec, opponents, seed))
        return Verdict(
            players.name, Result(answer.difference.value), answer.candidate.rate, answer.incumbent.rate, answer.noise
        )

    def _incumbent(self, registry: Registry, players: Population, generation: int) -> Player | None:
        """The best main before this generation: the highest worst case, as the deployment pick."""
        earlier = [s for s in deploymentScores(registry, players) if (s.player.generation or 0) < generation]
        return max(earlier, key=lambda s: s.worstCase).player if earlier else None

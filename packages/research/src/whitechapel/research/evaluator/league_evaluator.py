import math
from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.contracts.verdict import Verdict
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.study_game import leagueFolder, roundsOf
from whitechapel.train import paths
from whitechapel.train.estimate import NOISE_Z
from whitechapel.train.league.deployment import deploymentScores
from whitechapel.train.league.deployment_score import DeploymentScore
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.registry import Registry
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class LeagueEvaluator:
    """Did a population's player get better? (doc/universal-trainer.md,
    "Evaluator"), from what the framework already measured.
    After a generation: its main's worst case (its lowest win rate against
    anyone it played, the deployment pick's score) against the best earlier
    main's. After a warm-up round: the copy's agreement with its teacher on
    held-out decisions against the round before's. Better or worse only beyond
    two standard errors of the difference."""

    config: ResearchConfig
    game: Game

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]:
        every = populationsOf(self.game)
        if unit.kind == UnitKind.warmupRound:
            return tuple(v for p in every if (v := self._round(p)) is not None)
        with Registry(paths.registryPath(leagueFolder(self.config))) as registry:
            totals = MatchTotals(registry.matches.all())
            return tuple(self._generation(registry, totals, p, unit.number) for p in every)

    def _round(self, players: Population) -> Verdict | None:
        records = roundsOf(self.config, players)
        if not records:
            return None
        now = records[-1].agreement
        if len(records) == 1:
            return Verdict.judged(players.name, now.value, None, now.margin)
        before = records[-2].agreement
        return Verdict.judged(
            players.name, now.value, before.value, NOISE_Z * math.sqrt(now.variance + before.variance)
        )

    def _generation(self, registry: Registry, totals: MatchTotals, players: Population, generation: int) -> Verdict:
        scores = deploymentScores(registry, players)
        mine = [s for s in scores if s.player.generation == generation]
        earlier = [s for s in scores if s.player.generation is not None and s.player.generation < generation]
        if not mine:
            return Verdict.judged(players.name, 0.0, None, 0.0)
        best = max(earlier, key=lambda s: s.worstCase, default=None)
        noise = NOISE_Z * math.sqrt(_variance(totals, mine[0]) + (_variance(totals, best) if best else 0.0))
        return Verdict.judged(players.name, mine[0].worstCase, best.worstCase if best else None, noise)


def _variance(totals: MatchTotals, score: DeploymentScore) -> float:
    """The variance of a worst case: its worst pairing's binomial variance."""
    records = [totals.record(score.player.id, o) for o in totals.opponentsOf(score.player.id)]
    worst = min((r for r in records if r.games), key=lambda r: r.rate, default=WinRecord(0, 0))
    return worst.estimate().variance

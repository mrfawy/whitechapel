"""What the loop reads from the framework: the evaluator's verdicts on warm-up
rounds, and the consultant's queries."""

from pathlib import Path

import numpy as np
import pytest

from whitechapel.research.consultant.league_consultant import LeagueConsultant
from whitechapel.research.contracts.result import Result
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.evaluator.league_evaluator import LeagueEvaluator
from whitechapel.research.research_config import ResearchConfig
from whitechapel.toy.toy import CHASERS, GAME, RUNNERS
from whitechapel.train import paths
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.round_record import RoundRecord

ROUND = Unit("l1", UnitKind.warmupRound, 2)
NOTHING = Demonstrations({}, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool))


@pytest.fixture
def study(tmp_path: Path, monkeypatch) -> ResearchConfig:
    monkeypatch.setattr(paths, "CURRICULA", tmp_path / "curricula")
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    return ResearchConfig(league="l1", curriculum="w")


def finishRounds(config: ResearchConfig, population, agreed: list[int]) -> None:
    """Rounds of a warm-up as runRound leaves them, each agreeing `agreed` of 400 held-out decisions."""
    rounds = imitate.roundsOf(Curriculum.resultOf(str(config.curriculum), population))
    for number, count in enumerate(agreed, start=1):
        rounds.keep(NOTHING, NOTHING, RoundRecord(number, 3, 400 * number, count, 400))


def test_a_warm_up_round_is_judged_by_its_agreement_against_the_round_before(study):
    finishRounds(study, RUNNERS, [200, 320])  # 50% then 80%: better beyond noise
    finishRounds(study, CHASERS, [300, 304])  # 75% then 76%: level
    verdicts = {v.population: v for v in LeagueEvaluator(study, GAME).evaluate(ROUND)}
    assert verdicts["player.runner"].result == Result.better and verdicts["player.runner"].bestSoFar == 0.5
    assert verdicts["player.chaser"].result == Result.level and verdicts["player.chaser"].noise > 0


def test_a_first_round_has_nothing_to_be_compared_with(study):
    finishRounds(study, RUNNERS, [200])
    [verdict] = LeagueEvaluator(study, GAME).evaluate(Unit("l1", UnitKind.warmupRound, 1))
    assert verdict.bestSoFar is None and verdict.result == Result.level


def test_the_consultant_answers_its_queries_and_names_them_for_any_other(study, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    finishRounds(study, RUNNERS, [200])
    consultant = LeagueConsultant(study, GAME)
    assert consultant.ask("warmup").startswith("player.runner round 1: agrees 50.0%")
    assert "no records yet" in consultant.ask("standings") and consultant.ask("ledger") == "nothing tried yet"
    assert consultant.ask("who will win?") == "ask one of: standings, summary, runs, warmup, ledger"

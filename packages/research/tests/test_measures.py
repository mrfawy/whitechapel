"""What the loop reads from the framework: the evaluator's verdicts on warm-up
rounds and on generations (the league's own), and the consultant's queries."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from whitechapel.core.testing.present import present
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
from whitechapel.train.league.finished_run import FinishedRun
from whitechapel.train.league.learner_slot import LearnerSlot
from whitechapel.train.league.match_result import MatchResult
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.matches.difference import Difference
from whitechapel.train.tally import Tally
from whitechapel.train.win_record import WinRecord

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
    assert consultant.ask("who will win?") == "ask one of: standings, summary, runs, warmup, ledger, probes"
    assert consultant.ask("probes") == "no custom probe made yet"


def addMain(registry: Registry, generation: int, path: str) -> int:
    """A chaser main of `generation` that joined the league; its player id."""
    registry.generations.open()
    run = registry.generations.startRun(LearnerSlot(generation, CHASERS, Role.main), None, "base.pt", {})
    registry.generations.finishRun(run.id, FinishedRun(f"run-{generation}", path))
    return registry.generations.addChampion(present(registry.generations.response(generation, CHASERS, Role.main))).id


def test_a_generation_is_judged_by_the_leagues_own_verdict_without_a_game(study):
    with Registry(paths.registryPath(paths.LEAGUES / "l1")) as registry:
        first = addMain(registry, 1, "g1.pt")
        alone = registry.poolVerdicts.start(1, CHASERS, first, None)
        registry.poolVerdicts.finish(alone.id, Comparison(WinRecord(30, 40), None, 0.13, Difference.level, "the cap"))
        registry.generations.finish(1, 0.5)
        second = addMain(registry, 2, "g2.pt")
        verdict = registry.poolVerdicts.start(2, CHASERS, second, first)
        answer = Comparison(WinRecord(36, 40), WinRecord(12, 40), 0.2, Difference.better, "the signal was clear")
        registry.poolVerdicts.finish(verdict.id, answer)
    evaluator = LeagueEvaluator(study, GAME)
    verdicts = {v.population: v for v in evaluator.evaluate(Unit("l1", UnitKind.generation, 2))}
    chasers = verdicts["player.chaser"]
    assert chasers.result == Result.better and (chasers.score, chasers.bestSoFar, chasers.noise) == (0.9, 0.3, 0.2)
    assert verdicts["player.runner"].bestSoFar is None  # no verdict of its own yet: level
    [firstChasers] = [v for v in evaluator.evaluate(Unit("l1", UnitKind.generation, 1)) if v.population == CHASERS.name]
    assert (firstChasers.result, firstChasers.score, firstChasers.bestSoFar) == (Result.level, 0.75, None)


class ScriptedMatches:
    """Stands in for the match player: each player's share of wins in its games, by spec."""

    def __init__(self, shares: dict[str, float]):
        self.shares, self.jobs = shares, []

    def __call__(self, game, jobs, workers):
        for job in jobs:
            self.jobs.append(job)
            mine = job.firstSpec if job.firstSpec in self.shares else job.secondSpec
            seat = game.sides[0] if mine == job.firstSpec else game.sides[1]
            wins = round(self.shares[mine] * job.games)
            yield job, Tally(games=job.games, wins={seat.value: wins, seat.opponent.value: job.games - wins})


def test_a_change_is_judged_by_the_latest_main_against_the_pick_from_when_it_was_decided(study, tmp_path):
    league = tmp_path / "league.toml"
    league.write_text('game = "toy"\npool-batch = 20\n')
    config = replace(study, leagueConfig=str(league))
    with Registry(paths.registryPath(paths.LEAGUES / "l1")) as registry:
        greedy = registry.players.add(RUNNERS, PlayerKind.bot, "greedy")  # the chasers' fixed pool
        first = addMain(registry, 1, "g1.pt")
        registry.matches.add(MatchResult(greedy.id, first, 20, 14.0, 0, 1))  # its worst case: the pick
    play = ScriptedMatches({"g2.pt": 0.8, "g1.pt": 0.6})
    evaluator = LeagueEvaluator(config, GAME, play)
    before = evaluator.standing()
    assert before == {"player.chaser": "g1.pt"}  # the runners have no main yet
    with Registry(paths.registryPath(paths.LEAGUES / "l1")) as registry:
        registry.generations.finish(1, 0.5)
        addMain(registry, 2, "g2.pt")
    [verdict] = evaluator.judgeChange(before, 1)
    assert (verdict.population, verdict.result, verdict.score, verdict.bestSoFar) == (
        "player.chaser",
        Result.better,
        0.8,
        0.6,
    )
    assert {j.secondSpec for j in play.jobs} == {"g1.pt", "g2.pt"} and {j.firstSpec for j in play.jobs} == {"greedy"}
    assert all(j.games <= 20 for j in play.jobs)  # the league's pool rule, batch by batch

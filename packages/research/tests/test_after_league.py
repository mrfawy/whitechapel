"""After a league (research/league_job_type.py, runner.py), on fixed scores:
a done league job's picks are judged by the keep rule like any agent, then go
to the benchmark's showdown as challenger candidates, a record appended (the
league's name in it) only when they rank among the best."""

import pytest

from packages.research.tests.study_parts import tictactoeStudy
from thoth.agents.paths import portable
from thoth.research.models import Job
from thoth.research.runner import Runner
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train.benchmark.active_pool import ActivePool
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.testing.fixed_scores import fixedScore
from toychase.tictactoe_side import TicTacToeSide

CROSS = TicTacToeSide.cross


class PlayedLeagues:
    """Each league job ends at once, its pick in its deploy folder; as one
    starts, each league's pick is given its fixed score on the active pool as
    it is then."""

    def __init__(self, rates: dict[str, float]):
        self.rates = rates

    def __call__(self, study: Study, job: Job):
        pick(study, job.label).parent.mkdir(parents=True, exist_ok=True)
        pick(study, job.label).write_bytes(b"")  # a pick's file: its score is fixed
        ruler = study.setup.ruler(1)
        for label, rate in self.rates.items():
            fixedScore(ruler, portable(pick(study, label)), CROSS, rate)
        return Ended()


class Ended:
    def poll(self) -> int:
        return 0


def pick(study: Study, label: str):
    return study.setup.leaguesFolder / label / "deploy" / "cross.pt"


def league(name: str) -> dict:
    return {"game": "tictactoe", "name": name, "generations": 1, "cross": {"base": "new"}}


@pytest.fixture
def study(tmp_path):
    with tictactoeStudy(tmp_path) as opened:  # its benchmark has one challenger slot
        yield opened


def test_a_leagues_picks_are_judged_then_join_the_pool_if_they_rank_in(study):
    study.add(league("l1"))
    Runner(study, RunnerSettings(workers=1), PlayedLeagues({"l1": 0.6})).run()
    (attempt,) = study.log.attempts()
    assert attempt.kept and attempt.agent == portable(pick(study, "l1")) and attempt.pool == 0  # judged first
    (record,) = BenchmarkLog("tictactoe").promotions()
    assert record.source == "l1" and [c.agent for c in record.challengers["cross"]] == [attempt.agent]
    members = ActivePool.of(study.setup.benchmark).members(study.setup.game, CROSS)
    assert [member.spec for member in members] == ["random", attempt.agent]


def test_a_leagues_picks_that_rank_below_the_challengers_append_nothing(study):
    study.add(league("l1"))
    study.add(league("l2"))
    Runner(study, RunnerSettings(workers=1), PlayedLeagues({"l1": 0.6, "l2": 0.3})).run()
    first, second = study.log.attempts()
    assert first.kept and not second.kept and second.pool == 1  # measured on the pool l1's pick joined
    (record,) = BenchmarkLog("tictactoe").promotions()
    assert record.source == "l1"

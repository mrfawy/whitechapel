"""The keep rule (research/keep_rule.py, judge.py), on fixed scores: a
population's first agent is kept, a later one only beyond the noise of its
difference from the kept best, measured on the same active pool, and every
attempt is logged."""

import pytest

from packages.research.tests.study_parts import attempted, toyStudy
from thoth.research.keep_rule import isKept
from thoth.research.log_listing import logListing
from thoth.train.benchmark.showdown import Showdown
from thoth.train.estimate import Estimate
from thoth.train.testing.fixed_scores import fixedScore
from toychase.toy_side import ToySide

RUNNER, CHASER = ToySide.runner, ToySide.chaser


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def test_a_populations_first_agent_is_kept():
    assert isKept(Estimate(0.1, 0.01), None)


def test_a_later_agent_is_kept_only_beyond_the_noise_of_its_difference():
    best = Estimate(0.5, 0.0004)  # ±4 points
    assert isKept(Estimate(0.6, 0.0004), best)  # 10 points above: beyond the difference's ±5.7
    assert not isKept(Estimate(0.54, 0.0004), best)  # 4 points: within it
    assert not isKept(Estimate(0.3, 0.0004), best)


def test_each_finished_run_is_judged_against_its_populations_kept_best_and_logged(study):
    ruler = study.setup.ruler(1)
    first = attempted(study, ruler, "first", 0.5, RUNNER)
    close = attempted(study, ruler, "close", 0.53, RUNNER)
    better = attempted(study, ruler, "better", 0.7, RUNNER)
    after = attempted(study, ruler, "after", 0.72, RUNNER)
    assert [a.kept for a in (first, close, better, after)] == [True, False, True, False]
    assert first.best is None and first.differenceEstimate is None
    assert close.best == first.agent and better.best == first.agent and after.best == better.agent
    assert after.differenceEstimate is not None and after.differenceEstimate.value == pytest.approx(0.02)
    assert [a.job.label for a in study.log.kept("runner")] == ["first", "better"]
    lines = logListing(study, "runner").splitlines()
    assert [line.split()[-3] for line in lines[1:]] == ["kept", "discarded", "kept", "discarded"]
    assert "first" in lines[1] and "+20.0" in lines[3]
    assert logListing(study, "chaser") == "no attempts yet"


def test_the_kept_best_is_compared_on_the_pool_the_agent_was_measured_on(study):
    best = attempted(study, study.setup.ruler(1), "first", 0.7, RUNNER)
    ruler = study.setup.ruler(1)
    showdown = Showdown(ruler)
    strong = fixedScore(ruler, str(study.setup.folder / "strong.pt"), CHASER, 0.9)
    showdown.promote(showdown.pools([(CHASER, strong)]), None)
    promoted = study.setup.ruler(1)  # the runners' pool has a challenger now
    assert promoted.cached(best.agent, RUNNER) is None  # its score on the old pool doesn't count
    fixedScore(promoted, best.agent, RUNNER, 0.3)  # as if measured again on the harder pool
    after = attempted(study, promoted, "after", 0.5, RUNNER)
    assert after.kept and after.pool == 1 and best.pool == 0
    assert after.differenceEstimate is not None and after.differenceEstimate.value == pytest.approx(0.2)

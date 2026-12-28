"""A league resumes after a crash, training and playing only what is left."""

import pytest

from packages.train.tests.league.fakes import FakeMatches, FakeTrainer
from packages.train.tests.league.helpers import (
    BOOTSTRAP_MATCHES,
    GAME,
    baseOf,
    champions,
    generationOf,
    mixOf,
    networks,
    newLeague,
    penniesScore,
)
from thoth.core.testing.present import present
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Role
from thoth.train.league.progress import pool
from toychase.toy_side import ToySide


def test_resume_after_a_crash_in_the_chaser_mains_training_trains_only_what_is_left(tmp_path, caplog):
    trainer = FakeTrainer(tmp_path / "runs", failOnce={(1, ToySide.chaser, Role.main)})
    lg = newLeague(tmp_path, trainer=trainer)
    with pytest.raises(RuntimeError, match="training crashed"):
        lg.run(generations=1)
    r = lg.registry
    assert (
        present(r.generations.response(1, ToySide.runner)).run is not None
        and present(r.generations.response(1, ToySide.chaser)).run is None
    )
    assert networks(r, ToySide.runner) == [] and r.generations.all()[0].finished is None  # nobody joined yet
    assert r.generations.responses(role=Role.exploiter) == []
    runnerRun = present(r.generations.response(1, ToySide.runner)).run
    r.close()
    caplog.clear()

    lg = newLeague(tmp_path, trainer=trainer)
    lg.run(generations=1)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in trainer.calls] == [
        (1, ToySide.runner, Role.main),
        (1, ToySide.chaser, Role.main),
        (1, ToySide.chaser, Role.main),
        (1, ToySide.runner, Role.exploiter),
        (1, ToySide.chaser, Role.exploiter),
        (1, ToySide.runner, Role.leagueExploiter),
        (1, ToySide.chaser, Role.leagueExploiter),
    ]
    crashed, resumed = trainer.calls[1], trainer.calls[2]
    assert resumed.opponents == crashed.opponents
    assert [g.id for g in r.generations.all()] == [1] and r.generations.all()[0].finished is not None
    assert len(r.generations.responses()) == 6 and present(r.generations.response(1, ToySide.runner)).run == runnerRun
    # the main exploiters neither exploited the mains (all even) nor timed out after one run
    assert sorted(p.name for p in champions(r, 1)) == [
        "league-test-g1-chaser",
        "league-test-g1-league-exploiter-chaser",
        "league-test-g1-league-exploiter-runner",
        "league-test-g1-runner",
    ]
    assert not any("bootstrap" in line for line in caplog.messages)


def test_resume_after_a_crash_in_a_main_exploiters_training_trains_only_what_is_left(tmp_path):
    trainer = FakeTrainer(tmp_path / "runs", failOnce={(1, ToySide.chaser, Role.exploiter)})
    lg = newLeague(tmp_path, trainer=trainer)
    with pytest.raises(RuntimeError, match="training crashed"):
        lg.run(generations=1)
    r = lg.registry
    mains = {(p.side, p.role): p.id for p in champions(r, 1)}
    assert set(mains) == {(ToySide.runner, Role.main), (ToySide.chaser, Role.main)}  # the mains joined
    runnerExploiter = present(r.generations.response(1, ToySide.runner, Role.exploiter))
    # trained, and judged only once all the exploiters have trained
    assert runnerExploiter.run is not None and present(r.generations.verdict(runnerExploiter.id)).joins is None
    assert (
        present(r.generations.response(1, ToySide.chaser, Role.exploiter)).run is None
        and r.generations.all()[0].finished is None
    )
    r.close()

    lg = newLeague(tmp_path, trainer=trainer)
    lg.run(generations=1)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in trainer.calls[4:]] == [
        (1, ToySide.chaser, Role.exploiter),
        (1, ToySide.runner, Role.leagueExploiter),
        (1, ToySide.chaser, Role.leagueExploiter),
    ]
    crashed, resumed = trainer.calls[3], trainer.calls[4]
    runnerMain = r.population.player(mains[(ToySide.runner, Role.main)])
    assert mixOf(resumed) == mixOf(crashed) == pytest.approx({runnerMain.spec: 1.0})
    assert len(r.generations.responses()) == 6 and len(champions(r, 1)) == 4  # no duplicate snapshots
    assert {(p.side, p.role): p.id for p in champions(r, 1) if p.role == Role.main} == mains
    assert present(r.generations.response(1, ToySide.runner, Role.exploiter)).run == runnerExploiter.run
    assert present(r.generations.verdict(runnerExploiter.id)).joins is False  # judged on resume, not trained again
    assert [g.id for g in r.generations.all()] == [1] and r.generations.all()[0].finished is not None


def test_resume_after_a_crash_in_the_pool_top_ups_plays_only_the_missing_games(tmp_path):
    crashing = FakeMatches(
        penniesScore, failAt=lambda runner, chaser, played: generationOf(runner) == 1 and chaser == "random"
    )
    trainer = FakeTrainer(tmp_path / "runs")
    lg = newLeague(tmp_path, play=crashing, trainer=trainer)
    trainer.matches = FakeMatches(penniesScore)  # the runs' evaluations don't crash: the league's own matches do
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.run(generations=1)
    r = lg.registry
    assert len(champions(r, 1)) == 4 and r.generations.all()[0].finished is None  # every run joined; a top-up crashed
    r.close()

    lg = newLeague(tmp_path, trainer=trainer)
    lg.run(generations=1)
    r = lg.registry
    totals = MatchTotals(r.matches.all())
    for side in ToySide:
        main = present(r.population.latestChampion(side, Role.main))
        assert all(totals.seated(*_seating(side, main.id, o.id)) >= lg.config.poolGames for o in pool(GAME, r, side))
    runSeeds = {m.seed for response in r.generations.responses() for m in r.generations.runMatches(response.id)}
    topUps = [(m.firstId, m.secondId) for m in r.matches.all() if m.seed not in runSeeds and m.id > BOOTSTRAP_MATCHES]
    assert len(topUps) == len(set(topUps))  # each pair topped up once: nothing played twice
    assert len(champions(r, 1)) == 4 and len(trainer.calls) == 6  # no retraining, no duplicates
    assert [g.id for g in r.generations.all()] == [1] and r.generations.all()[0].finished is not None


def _seating(side: ToySide, playerId: int, opponentId: int) -> tuple[int, int]:
    """The pair as the table keeps it, the runner first."""
    return (playerId, opponentId) if side == ToySide.runner else (opponentId, playerId)


def test_a_league_keeps_its_own_bases_and_resumes_without_the_checkpoints_they_came_from(tmp_path):
    lg = newLeague(tmp_path, leagueResetChance=1.0)  # the league exploiters reset: they need the base again
    lg.run(generations=1)
    for side in ToySide:
        assert (tmp_path / "league" / "base" / f"{side.value}.pt").read_bytes() == (
            tmp_path / "base" / f"{side.value}.pt"
        ).read_bytes()
    lg.registry.close()
    gone = str(tmp_path / "base-deleted.pt")  # the checkpoints they came from are gone
    lg = newLeague(tmp_path, leagueResetChance=1.0, bases={"runner": gone, "chaser": gone})
    lg.run(generations=1)
    assert {c.config.start for c in lg.fakeTrainer.calls if c.role == Role.leagueExploiter} == {
        baseOf(tmp_path, side) for side in ToySide
    }

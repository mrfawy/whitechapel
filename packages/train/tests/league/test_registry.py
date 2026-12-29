"""The league's records in sqlite (registry.py, models/)."""

from typing import Any, cast

import pytest
from sqlalchemy.exc import IntegrityError

from packages.train.tests.league.helpers import addChampion, snapshotPlayer
from thoth.core.testing.present import present
from thoth.train import paths
from thoth.train.league.benchmark_result import BenchmarkResult
from thoth.train.league.finished_run import FinishedRun
from thoth.train.league.learner_slot import LearnerSlot
from thoth.train.league.match_result import MatchResult
from thoth.train.league.models import BestResponse, Milestone, PlayerKind, Role
from thoth.train.league.registry import Registry
from thoth.train.league.run_match_result import RunMatchResult
from thoth.train.win_record import WinRecord
from toychase.toy_side import ToySide


def test_registry_players_are_unique_per_side_and_a_failed_insert_rolls_back(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    r.population.add(ToySide.runner, PlayerKind.bot, "random")
    r.population.add(ToySide.chaser, PlayerKind.bot, "random")  # the same name on the other side
    with pytest.raises(IntegrityError):
        r.population.add(ToySide.runner, PlayerKind.network, "random", path="x.pt")
    assert [p.name for p in r.population.players()] == ["random", "random"]
    r.population.add(ToySide.runner, PlayerKind.bot, "greedy")  # still usable after the failed insert
    assert [p.name for p in r.population.players(ToySide.runner)] == ["random", "greedy"]


def test_a_failed_benchmark_match_rolls_back_and_the_registry_stays_usable(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    opponent = r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    with pytest.raises(IntegrityError):  # a benchmark needs a name
        r.benchmarks.add(BenchmarkResult(ToySide.chaser, cast(Any, None), opponent.id, games=10, wins=8, seed=1))
    r.benchmarks.add(BenchmarkResult(ToySide.chaser, "cheater", opponent.id, games=10, wins=8, seed=1))  # still usable
    assert [(m.name, m.wins) for m in r.benchmarks.of(ToySide.chaser, "cheater")] == [("cheater", 8)]


def test_registry_adds_and_gets_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    bot = r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    # the kind's value, not the member: addPlayer coerces it
    net = r.population.add(ToySide.chaser, cast(Any, "network"), "run-1", path="run-1/best.pt")
    child = snapshotPlayer(r, ToySide.chaser, "run-2", parent=net.id, generation=3)
    assert r.population.player(bot.id) is bot and bot.side == "runner" and bot.kind == PlayerKind.bot
    assert (bot.games, bot.path, bot.parentId, bot.generation) == (0, None, None, None)
    assert net.side == "chaser" and child.parentId == net.id and child.generation == 3
    assert bot.spec == "greedy" and child.spec == "run-2/best.pt"
    assert [p.id for p in r.population.players()] == [bot.id, net.id, child.id]
    assert [p.id for p in r.population.players(ToySide.chaser)] == [net.id, child.id]


def test_registry_add_match_adds_the_games_to_both_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    runner = r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    chaser = r.population.add(ToySide.chaser, PlayerKind.bot, "tracker")
    other = r.population.add(ToySide.chaser, PlayerKind.bot, "random")
    assert r.matches.count() == 0 and not r.matches.has(runner.id, chaser.id)
    r.matches.add(MatchResult(runner.id, chaser.id, games=10, firstWins=7, metricHits=2, seed=123))
    r.matches.add(MatchResult(runner.id, chaser.id, games=4, firstWins=0, metricHits=4, seed=124))
    assert r.matches.count() == 2 and r.matches.has(runner.id, chaser.id) and not r.matches.has(runner.id, other.id)
    assert [(m.firstId, m.secondId, m.games, m.firstWins, m.metricHits, m.seed) for m in r.matches.all()] == [
        (runner.id, chaser.id, 10, 7, 2, 123),
        (runner.id, chaser.id, 4, 0, 4, 124),
    ]
    assert [m.seed for m in r.matches.all()[1:]] == [124]
    assert (
        r.population.player(runner.id).games,
        r.population.player(chaser.id).games,
        r.population.player(other.id).games,
    ) == (14, 14, 0)


def test_registry_open_generation_returns_the_unfinished_one_or_a_new_one(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert r.generations.all() == []
    first = r.generations.open()
    assert r.generations.open().id == first.id  # still unfinished: the same one
    assert first.finished is None
    r.generations.finish(first.id)
    second = r.generations.open()
    assert second.id == first.id + 1
    assert [g.id for g in r.generations.all(finishedOnly=True)] == [first.id]
    assert r.generations.all(finishedOnly=True)[0].finished is not None
    assert [g.id for g in r.generations.all()] == [first.id, second.id]


def test_registry_start_response_reuses_an_interrupted_response(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    parent = r.population.add(ToySide.runner, PlayerKind.network, "parent", path="parent.pt")
    generation = r.generations.open()
    started = r.generations.startRun(LearnerSlot(generation.id, ToySide.runner, Role.main), None, "base-runner.pt")
    again = r.generations.startRun(
        LearnerSlot(generation.id, ToySide.runner, Role.main), parent.id, "parent.pt"
    )  # after a crash
    assert again.id == started.id and (again.parentId, again.init) == (parent.id, "parent.pt")
    chaser = r.generations.startRun(LearnerSlot(generation.id, ToySide.chaser, Role.main), None, "plain-chaser.pt")
    assert chaser.id != started.id
    assert [
        (b.side, b.init) for b in r.generations.responses()
    ] == [  # by generation, then side (by its value), then role
        (ToySide.chaser, "plain-chaser.pt"),
        (ToySide.runner, "parent.pt"),
    ]
    assert [b.id for b in r.generations.responses(ToySide.chaser)] == [chaser.id]
    assert (
        present(r.generations.response(generation.id, ToySide.runner)).run is None
        and r.generations.response(generation.id + 1, ToySide.runner) is None
    )


def test_registry_keeps_one_response_per_generation_side_and_role(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.generations.open()
    main = r.generations.startRun(LearnerSlot(generation.id, ToySide.runner, Role.main), None, "base-runner.pt")
    exploiter = r.generations.startRun(
        LearnerSlot(generation.id, ToySide.runner, Role.exploiter), None, "base-runner.pt"
    )
    assert exploiter.id != main.id and (main.role, exploiter.role) == (Role.main, Role.exploiter)
    assert present(r.generations.response(generation.id, ToySide.runner)).id == main.id  # the main by default
    assert present(r.generations.response(generation.id, ToySide.runner, Role.exploiter)).id == exploiter.id
    assert r.generations.response(generation.id, ToySide.chaser, Role.exploiter) is None
    assert [b.id for b in r.generations.responses(ToySide.runner, Role.exploiter)] == [exploiter.id]
    assert [b.id for b in r.generations.responses(role=Role.main)] == [main.id]
    with pytest.raises(IntegrityError):  # the table itself allows only one
        r.session.add(BestResponse(generationId=generation.id, side=ToySide.runner, role=Role.main, init="x.pt"))
        r.session.commit()
    r.session.rollback()
    assert len(r.generations.responses()) == 2


def test_registry_finish_response_records_the_run(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, ToySide.chaser, Role.main), None, "plain-chaser.pt")
    assert response.trained is None
    r.generations.finishRun(response.id, FinishedRun("run-7", "run-7/best.pt", 0.61, 0.2))
    done = present(r.generations.response(generation.id, ToySide.chaser))
    assert (done.run, done.path, done.lastRate, done.randomRate) == ("run-7", "run-7/best.pt", 0.61, 0.2)
    assert done.trained is not None and done.championId is None


def test_registry_add_champion_joins_the_population_and_records_it(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    parent = r.population.add(ToySide.runner, PlayerKind.network, "parent", path="parent.pt")
    generation = r.generations.open()
    response = r.generations.startRun(
        LearnerSlot(generation.id, ToySide.runner, Role.exploiter), parent.id, "parent.pt"
    )
    r.generations.finishRun(response.id, FinishedRun("run-1", "run-1/best.pt", 0.6, 0.1))
    champion = r.generations.addChampion(present(r.generations.response(generation.id, ToySide.runner, Role.exploiter)))
    assert present(r.generations.response(generation.id, ToySide.runner, Role.exploiter)).championId == champion.id
    assert (champion.side, champion.kind, champion.name, champion.path) == (
        ToySide.runner,
        PlayerKind.network,
        "run-1",
        "run-1/best.pt",
    )
    assert (champion.parentId, champion.generation) == (parent.id, generation.id)
    assert champion.role == Role.exploiter and parent.role is None  # added players (bots, imports): no role
    r.close()
    reopened = Registry(paths.registryPath(tmp_path))
    committed = present(reopened.generations.response(generation.id, ToySide.runner, Role.exploiter))
    assert committed.championId == champion.id
    assert reopened.population.player(champion.id).role == Role.exploiter


def test_a_runs_last_evaluation_games_are_kept_with_it_and_become_its_matches_when_it_joins(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    chaser = r.population.add(ToySide.chaser, PlayerKind.bot, "greedy")
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, ToySide.runner, Role.main), None, "base.pt")
    lost = (RunMatchResult(chaser.id, learnerFirst=True, games=4, firstWins=0.0, metricHits=4, seed=1),)
    r.generations.finishRun(response.id, FinishedRun("run-1", "run-1/last.pt", 0.0, 0.1, lost))
    games = (
        RunMatchResult(chaser.id, learnerFirst=True, games=6, firstWins=4.5, metricHits=1, seed=7),
        RunMatchResult(chaser.id, learnerFirst=True, games=4, firstWins=1.0, metricHits=3, seed=13),
    )
    r.generations.finishRun(response.id, FinishedRun("run-1", "run-1/last.pt", 0.55, 0.1, games))  # run again
    assert r.generations.runRecord(response.id, chaser.id) == WinRecord(5.5, 10)  # the latest run's alone
    assert r.matches.count() == 0  # not the table's before the snapshot joins
    r.close()
    reopened = Registry(paths.registryPath(tmp_path))  # a crash before it joined loses nothing
    champion = reopened.generations.addChampion(
        present(reopened.generations.response(generation.id, ToySide.runner, Role.main))
    )
    matches = [(m.firstId, m.secondId, m.games, m.firstWins, m.metricHits, m.seed) for m in reopened.matches.all()]
    assert matches == [(champion.id, chaser.id, 6, 4.5, 1, 7), (champion.id, chaser.id, 4, 1.0, 3, 13)]
    assert reopened.population.player(champion.id).games == reopened.population.player(chaser.id).games == 10


def test_a_run_of_the_second_side_records_its_games_with_the_first_side_first(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    runner = r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, ToySide.chaser, Role.main), None, "base.pt")
    games = (RunMatchResult(runner.id, learnerFirst=False, games=10, firstWins=3.0, metricHits=7, seed=5),)
    r.generations.finishRun(response.id, FinishedRun("run-2", "run-2/last.pt", 0.7, 0.1, games))
    assert r.generations.runRecord(response.id, runner.id) == WinRecord(7.0, 10)  # the learner's wins
    champion = r.generations.addChampion(present(r.generations.response(generation.id, ToySide.chaser, Role.main)))
    [match] = r.matches.all()
    assert (match.firstId, match.secondId, match.firstWins) == (runner.id, champion.id, 3.0)


def test_registry_latest_champion_is_the_roles_snapshot_from_the_most_recent_generation(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert r.population.latestChampion(ToySide.runner) is None
    first = addChampion(r, ToySide.runner, "runner-1")
    chaser = addChampion(r, ToySide.chaser, "chaser-2")
    second = addChampion(r, ToySide.runner, "runner-3")
    exploiter = addChampion(r, ToySide.runner, "runner-exploiter-4", role=Role.exploiter)
    assert present(r.population.latestChampion(ToySide.runner)).id == second.id != first.id  # the main by default
    assert present(r.population.latestChampion(ToySide.runner, Role.main)).id == second.id
    assert present(r.population.latestChampion(ToySide.runner, Role.exploiter)).id == exploiter.id
    assert (
        present(r.population.latestChampion(ToySide.chaser)).id == chaser.id
        and r.population.latestChampion(ToySide.chaser, Role.exploiter) is None
    )
    unfinished = r.generations.open()
    # training, no snapshot yet
    r.generations.startRun(LearnerSlot(unfinished.id, ToySide.runner, Role.main), second.id, present(second.path))
    assert present(r.population.latestChampion(ToySide.runner)).id == second.id


def exploiterRun(r: Registry, run: str, *, resets: bool | None, side: ToySide = ToySide.runner) -> int:
    """A finished main exploiter's run of a new generation, judged unless `resets` is None."""
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, side, Role.exploiter), None, "base.pt")
    r.generations.finishRun(response.id, FinishedRun(run, f"{run}/last.pt", 0.5, 0.1))
    if resets is not None:
        r.generations.recordJudgement(response.id, joins=resets, resets=resets)
    r.generations.finish(generation.id)
    return generation.id


def test_registry_counts_an_exploiters_runs_since_it_last_reset(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert (
        r.generations.runsSinceReset(ToySide.runner, Role.exploiter, 1) == 1
        and r.generations.lastRun(ToySide.runner, Role.exploiter) is None
    )
    exploiterRun(r, "x-1", resets=False)
    assert r.generations.runsSinceReset(ToySide.runner, Role.exploiter, 2) == 2  # this generation's run is the second
    exploiterRun(r, "x-2", resets=True)
    assert r.generations.runsSinceReset(ToySide.runner, Role.exploiter, 3) == 1
    exploiterRun(r, "chaser-x-3", resets=False, side=ToySide.chaser)  # the other side doesn't count
    exploiterRun(r, "x-4", resets=False)
    exploiterRun(r, "x-5", resets=False)
    unfinished = r.generations.open()
    r.generations.startRun(
        LearnerSlot(unfinished.id, ToySide.runner, Role.exploiter), None, "base.pt"
    )  # training: not a run yet
    assert r.generations.runsSinceReset(ToySide.runner, Role.exploiter, unfinished.id) == 3
    assert present(r.generations.lastRun(ToySide.runner, Role.exploiter)).run == "x-5"
    assert r.generations.runsSinceReset(ToySide.chaser, Role.exploiter, unfinished.id) == 2


def test_registry_a_finished_run_without_a_verdict_is_an_error(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    exploiterRun(r, "x-1", resets=None)
    with pytest.raises(ValueError, match="x-1 has no verdict"):
        r.generations.runsSinceReset(ToySide.runner, Role.exploiter, 2)


def test_registry_keeps_a_main_exploiters_probe_and_judgement(tmp_path):
    path = paths.registryPath(tmp_path)
    r = Registry(path)
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, ToySide.chaser, Role.exploiter), None, "base.pt")
    assert r.generations.verdict(response.id) is None
    r.generations.recordProbe(response.id, sideRate=0.85, probeRate=0.2, curriculum=True)
    r.generations.recordProbe(
        response.id, sideRate=0.85, probeRate=0.3, curriculum=True
    )  # a run that starts over probes again
    r.generations.recordJudgement(response.id, joins=True, resets=True, checkRate=0.95, exploited=True)
    r.close()
    v = present(Registry(path).generations.verdict(response.id))
    assert (v.sideRate, v.probeRate, v.curriculum, v.checkRate, v.exploited, v.joins, v.resets) == (
        0.85,
        0.3,
        True,
        0.95,
        True,
        True,
        True,
    )


def test_registry_flags(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert not r.generations.passed(Milestone.bootstrapped)
    r.generations.mark(Milestone.bootstrapped)
    r.generations.mark(Milestone.bootstrapped)  # setting it again is harmless
    assert r.generations.passed(Milestone.bootstrapped)


def test_registry_persists_across_reopening(tmp_path):
    path = paths.registryPath(tmp_path / "sub")
    r = Registry(path)
    runner = r.population.add(ToySide.runner, PlayerKind.network, "j", path="j.pt")
    chaser = r.population.add(ToySide.chaser, PlayerKind.bot, "random")
    r.matches.add(MatchResult(runner.id, chaser.id, 10, 6, 1, 7))
    champion = addChampion(r, ToySide.runner, "run-1")
    unfinished = r.generations.open()
    r.generations.mark(Milestone.bootstrapped)
    r.close()
    r = Registry(path)
    assert r.population.player(runner.id).games == 10 and r.population.player(chaser.id).games == 10
    assert r.matches.count() == 1
    assert present(r.population.latestChampion(ToySide.runner)).id == champion.id and r.generations.passed(
        Milestone.bootstrapped
    )
    assert [g.finished is None for g in r.generations.all()] == [False, True]
    assert r.generations.open().id == unfinished.id

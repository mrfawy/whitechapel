"""The league's records in sqlite (registry.py, models/)."""

from typing import Any, cast

import pytest
from sqlalchemy.exc import IntegrityError

from packages.train.tests.league.helpers import addChampion, snapshotPlayer
from whitechapel.core.population import Population
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, RUNNERS
from whitechapel.train import paths
from whitechapel.train.league.benchmark_result import BenchmarkResult
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.finished_run import FinishedRun
from whitechapel.train.league.learner_slot import LearnerSlot
from whitechapel.train.league.match_result import MatchResult
from whitechapel.train.league.models import BestResponse, Milestone, PlayerKind, Role
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.matches.difference import Difference
from whitechapel.train.win_record import WinRecord


def test_registry_players_are_unique_per_population_and_a_failed_insert_rolls_back(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    r.players.add(RUNNERS, PlayerKind.bot, "random")
    r.players.add(CHASERS, PlayerKind.bot, "random")  # the same name in the other population
    with pytest.raises(IntegrityError):
        r.players.add(RUNNERS, PlayerKind.network, "random", path="x.pt")
    assert [p.name for p in r.players.all(activeOnly=False)] == ["random", "random"]
    r.players.add(RUNNERS, PlayerKind.bot, "greedy")  # still usable after the failed insert
    assert [p.name for p in r.players.all(RUNNERS)] == ["random", "greedy"]


def test_a_failed_benchmark_match_rolls_back_and_the_registry_stays_usable(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    opponent = r.players.add(RUNNERS, PlayerKind.bot, "greedy")
    with pytest.raises(IntegrityError):  # a benchmark needs a name
        r.benchmarks.add(BenchmarkResult(CHASERS, cast(Any, None), opponent.id, 10, 8, 1, benchmarkFirst=False))
    r.benchmarks.add(BenchmarkResult(CHASERS, "oracle", opponent.id, 10, 8, 1, benchmarkFirst=False))  # still usable
    assert [(m.name, m.wins) for m in r.benchmarks.of(CHASERS, "oracle")] == [("oracle", 8)]


def test_registry_adds_and_gets_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    bot = r.players.add(RUNNERS, PlayerKind.bot, "greedy")
    # the kind's value, not the member: addPlayer coerces it
    net = r.players.add(CHASERS, cast(Any, "network"), "run-1", path="run-1/best.pt")
    child = snapshotPlayer(r, CHASERS, "run-2", parent=net.id, generation=3)
    assert r.players.player(bot.id) is bot and bot.population == "player.runner" and bot.kind == PlayerKind.bot
    assert (bot.games, bot.active, bot.path, bot.parentId, bot.generation) == (0, True, None, None, None)
    assert (bot.rating, bot.weight) == (0.0, 0.0)
    assert net.population == "player.chaser" and child.parentId == net.id and child.generation == 3
    assert bot.spec == "greedy" and child.spec == "run-2/best.pt"
    assert [p.id for p in r.players.all()] == [bot.id, net.id, child.id]
    assert [p.id for p in r.players.all(CHASERS)] == [net.id, child.id]


def test_registry_add_match_adds_the_games_to_both_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    runner = r.players.add(RUNNERS, PlayerKind.bot, "greedy")
    chaser = r.players.add(CHASERS, PlayerKind.bot, "tracker")
    other = r.players.add(CHASERS, PlayerKind.bot, "random")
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
        r.players.player(runner.id).games,
        r.players.player(chaser.id).games,
        r.players.player(other.id).games,
    ) == (14, 14, 0)


def test_registry_open_generation_returns_the_unfinished_one_or_a_new_one(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert r.generations.all() == []
    first = r.generations.open()
    assert r.generations.open().id == first.id  # still unfinished: the same one
    assert first.finished is None and first.value is None
    r.generations.finish(first.id, 0.42)
    second = r.generations.open()
    assert second.id == first.id + 1
    assert [(g.id, g.value) for g in r.generations.all(finishedOnly=True)] == [(first.id, 0.42)]
    assert r.generations.all(finishedOnly=True)[0].finished is not None
    assert [g.id for g in r.generations.all()] == [first.id, second.id]


def test_registry_start_response_reuses_an_interrupted_response(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    parent = r.players.add(RUNNERS, PlayerKind.network, "parent", path="parent.pt")
    generation = r.generations.open()
    started = r.generations.startRun(LearnerSlot(generation.id, RUNNERS, Role.main), None, "base-runner.pt", {})
    again = r.generations.startRun(
        LearnerSlot(generation.id, RUNNERS, Role.main), parent.id, "parent.pt", {}
    )  # after a crash
    assert again.id == started.id and (again.parentId, again.init) == (parent.id, "parent.pt")
    chaser = r.generations.startRun(LearnerSlot(generation.id, CHASERS, Role.main), None, "plain-chaser.pt", {})
    assert chaser.id != started.id
    assert [
        (b.population, b.init) for b in r.generations.responses()
    ] == [  # by generation, then population (by its name), then role
        (CHASERS.name, "plain-chaser.pt"),
        (RUNNERS.name, "parent.pt"),
    ]
    assert [b.id for b in r.generations.responses(CHASERS)] == [chaser.id]
    assert (
        present(r.generations.response(generation.id, RUNNERS)).run is None
        and r.generations.response(generation.id + 1, RUNNERS) is None
    )


def test_registry_keeps_one_response_per_generation_population_and_role(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.generations.open()
    main = r.generations.startRun(LearnerSlot(generation.id, RUNNERS, Role.main), None, "base-runner.pt", {})
    exploiter = r.generations.startRun(LearnerSlot(generation.id, RUNNERS, Role.exploiter), None, "base-runner.pt", {})
    assert exploiter.id != main.id and (main.role, exploiter.role) == (Role.main, Role.exploiter)
    assert present(r.generations.response(generation.id, RUNNERS)).id == main.id  # the main by default
    assert present(r.generations.response(generation.id, RUNNERS, Role.exploiter)).id == exploiter.id
    assert r.generations.response(generation.id, CHASERS, Role.exploiter) is None
    assert [b.id for b in r.generations.responses(RUNNERS, Role.exploiter)] == [exploiter.id]
    assert [b.id for b in r.generations.responses(role=Role.main)] == [main.id]
    with pytest.raises(IntegrityError):  # the table itself allows only one
        r.session.add(BestResponse(generationId=generation.id, population=RUNNERS.name, role=Role.main, init="x.pt"))
        r.session.commit()
    r.session.rollback()
    assert len(r.generations.responses()) == 2


def test_registry_finish_response_records_the_run_then_its_verdict(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, CHASERS, Role.main), None, "plain-chaser.pt", {})
    assert response.trained is None
    r.generations.finishRun(response.id, FinishedRun("run-7", "run-7/best.pt"))
    done = present(r.generations.response(generation.id, CHASERS))
    assert (done.run, done.path, done.result, done.endRate) == ("run-7", "run-7/best.pt", None, None)
    assert done.trained is not None and done.championId is None
    verdict = Comparison(WinRecord(24, 40), WinRecord(16, 40), 0.22, Difference.level, "the cap")
    r.generations.recordRunVerdict(response.id, verdict)
    judged = present(r.generations.response(generation.id, CHASERS))
    assert (judged.endRate, judged.startRate, judged.verdictGames, judged.noise, judged.result) == (
        0.6,
        0.4,
        40,
        0.22,
        Difference.level,
    )


def test_registry_keeps_a_runs_opponents_and_a_run_that_starts_over_replaces_them(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    greedy, random = (r.players.add(CHASERS, PlayerKind.bot, name) for name in ("greedy", "random"))
    slot = LearnerSlot(r.generations.open().id, RUNNERS, Role.main)
    response = r.generations.startRun(slot, None, "base.pt", {random.id: 0.25, greedy.id: 0.75})
    assert r.generations.opponents(response.id) == {greedy.id: 0.75, random.id: 0.25}  # in the order they joined
    r.generations.startRun(slot, None, "base.pt", {random.id: 1.0})  # after a crash
    assert r.generations.opponents(response.id) == {random.id: 1.0}


def test_registry_add_champion_joins_the_league_and_records_it(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    parent = r.players.add(RUNNERS, PlayerKind.network, "parent", path="parent.pt")
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, RUNNERS, Role.exploiter), parent.id, "parent.pt", {})
    r.generations.finishRun(response.id, FinishedRun("run-1", "run-1/best.pt"))
    champion = r.generations.addChampion(present(r.generations.response(generation.id, RUNNERS, Role.exploiter)))
    assert present(r.generations.response(generation.id, RUNNERS, Role.exploiter)).championId == champion.id
    assert (champion.population, champion.kind, champion.name, champion.path) == (
        RUNNERS.name,
        PlayerKind.network,
        "run-1",
        "run-1/best.pt",
    )
    assert (champion.parentId, champion.generation, champion.active) == (parent.id, generation.id, True)
    assert champion.role == Role.exploiter and parent.role is None  # added players (bots, imports): no role
    r.close()
    reopened = Registry(paths.registryPath(tmp_path))
    committed = present(reopened.generations.response(generation.id, RUNNERS, Role.exploiter))
    assert committed.championId == champion.id
    assert reopened.players.player(champion.id).role == Role.exploiter


def test_registry_latest_champion_is_the_roles_snapshot_from_the_most_recent_generation(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert r.players.latestChampion(RUNNERS) is None
    first = addChampion(r, RUNNERS, "runner-1")
    chaser = addChampion(r, CHASERS, "chaser-2")
    second = addChampion(r, RUNNERS, "runner-3")
    exploiter = addChampion(r, RUNNERS, "runner-exploiter-4", role=Role.exploiter)
    assert present(r.players.latestChampion(RUNNERS)).id == second.id != first.id  # the main by default
    assert present(r.players.latestChampion(RUNNERS, Role.main)).id == second.id
    assert present(r.players.latestChampion(RUNNERS, Role.exploiter)).id == exploiter.id
    assert (
        present(r.players.latestChampion(CHASERS)).id == chaser.id
        and r.players.latestChampion(CHASERS, Role.exploiter) is None
    )
    unfinished = r.generations.open()
    # training, no snapshot yet
    r.generations.startRun(LearnerSlot(unfinished.id, RUNNERS, Role.main), second.id, present(second.path), {})
    assert present(r.players.latestChampion(RUNNERS)).id == second.id


def exploiterRun(r: Registry, run: str, *, resets: bool | None, players: Population = RUNNERS) -> int:
    """A finished main exploiter's run of a new generation, judged unless `resets` is None."""
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, players, Role.exploiter), None, "base.pt", {})
    r.generations.finishRun(response.id, FinishedRun(run, f"{run}/last.pt"))
    if resets is not None:
        r.generations.recordJudgement(response.id, joins=resets, resets=resets)
    r.generations.finish(generation.id, 0.5)
    return generation.id


def test_registry_counts_an_exploiters_runs_since_it_last_reset(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert (
        r.generations.runsSinceReset(RUNNERS, Role.exploiter, 1) == 1
        and r.generations.lastRun(RUNNERS, Role.exploiter) is None
    )
    exploiterRun(r, "x-1", resets=False)
    assert r.generations.runsSinceReset(RUNNERS, Role.exploiter, 2) == 2  # this generation's run is the second
    exploiterRun(r, "x-2", resets=True)
    assert r.generations.runsSinceReset(RUNNERS, Role.exploiter, 3) == 1
    exploiterRun(r, "chaser-x-3", resets=False, players=CHASERS)  # the other population's don't count
    exploiterRun(r, "x-4", resets=False)
    exploiterRun(r, "x-5", resets=False)
    unfinished = r.generations.open()
    r.generations.startRun(
        LearnerSlot(unfinished.id, RUNNERS, Role.exploiter), None, "base.pt", {}
    )  # training: not a run yet
    assert r.generations.runsSinceReset(RUNNERS, Role.exploiter, unfinished.id) == 3
    assert present(r.generations.lastRun(RUNNERS, Role.exploiter)).run == "x-5"
    assert r.generations.runsSinceReset(CHASERS, Role.exploiter, unfinished.id) == 2


def test_registry_a_finished_run_without_a_verdict_is_an_error(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    exploiterRun(r, "x-1", resets=None)
    with pytest.raises(ValueError, match="x-1 has no verdict"):
        r.generations.runsSinceReset(RUNNERS, Role.exploiter, 2)


def test_registry_keeps_a_main_exploiters_probe_and_judgement(tmp_path):
    path = paths.registryPath(tmp_path)
    r = Registry(path)
    generation = r.generations.open()
    response = r.generations.startRun(LearnerSlot(generation.id, CHASERS, Role.exploiter), None, "base.pt", {})
    assert r.generations.verdict(response.id) is None
    r.generations.recordProbe(response.id, mixRate=0.85, probeRate=0.2, curriculum=True)
    r.generations.recordProbe(
        response.id, mixRate=0.85, probeRate=0.3, curriculum=True
    )  # a run that starts over probes again
    r.generations.recordJudgement(response.id, joins=True, resets=True, checkRate=0.95, exploited=True)
    r.close()
    v = present(Registry(path).generations.verdict(response.id))
    assert (v.mixRate, v.probeRate, v.curriculum, v.checkRate, v.exploited, v.joins, v.resets) == (
        0.85,
        0.3,
        True,
        0.95,
        True,
        True,
        True,
    )


def test_registry_set_equilibrium_stores_every_rating_and_weight(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    runner = r.players.add(RUNNERS, PlayerKind.bot, "greedy")
    chaser = r.players.add(CHASERS, PlayerKind.bot, "tracker")
    other = r.players.add(CHASERS, PlayerKind.bot, "random")
    r.players.setEquilibrium(
        Equilibrium(
            weights={RUNNERS.name: {runner.id: 1.0}, CHASERS.name: {chaser.id: 0.25, other.id: 0.75}},
            ratings={RUNNERS.name: {runner.id: 0.3}, CHASERS.name: {chaser.id: 0.6, other.id: 0.7}},
            value=0.3,
        )
    )
    r.close()
    r = Registry(paths.registryPath(tmp_path))
    assert [(p.name, p.weight, p.rating) for p in r.players.all()] == [
        ("greedy", 1.0, 0.3),
        ("tracker", 0.25, 0.6),
        ("random", 0.75, 0.7),
    ]


def test_registry_retire_takes_a_player_out_of_the_league(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    p = r.players.add(CHASERS, PlayerKind.network, "old", path="old.pt")
    r.players.retire(p.id)
    assert not r.players.player(p.id).active and r.players.all(CHASERS) == []
    assert [q.id for q in r.players.all(CHASERS, activeOnly=False)] == [p.id]


def test_registry_flags(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert not r.generations.passed(Milestone.bootstrapped)
    r.generations.mark(Milestone.bootstrapped)
    r.generations.mark(Milestone.bootstrapped)  # setting it again is harmless
    assert r.generations.passed(Milestone.bootstrapped)


def test_registry_persists_across_reopening(tmp_path):
    path = paths.registryPath(tmp_path / "sub")
    r = Registry(path)
    runner = r.players.add(RUNNERS, PlayerKind.network, "j", path="j.pt")
    chaser = r.players.add(CHASERS, PlayerKind.bot, "random")
    r.matches.add(MatchResult(runner.id, chaser.id, 10, 6, 1, 7))
    r.players.retire(chaser.id)
    champion = addChampion(r, RUNNERS, "run-1")
    unfinished = r.generations.open()
    r.generations.mark(Milestone.bootstrapped)
    r.close()
    r = Registry(path)
    assert r.players.player(runner.id).games == 10 and not r.players.player(chaser.id).active and r.matches.count() == 1
    assert present(r.players.latestChampion(RUNNERS)).id == champion.id and r.generations.passed(Milestone.bootstrapped)
    assert [g.finished is None for g in r.generations.all()] == [False, True]
    assert r.generations.open().id == unfinished.id

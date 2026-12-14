"""The league's records in sqlite (registry.py, models/)."""

from typing import Any, cast

import pytest
from sqlalchemy.exc import IntegrityError

from packages.train.tests.league.helpers import addChampion
from whitechapel.core.testing.present import present
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import paths
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.models import BestResponse, PlayerKind, Role
from whitechapel.train.league.registry import Registry


def test_registry_players_are_unique_per_side_and_a_failed_insert_rolls_back(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    r.addPlayer(ToySide.runner, PlayerKind.bot, "random")
    r.addPlayer(ToySide.chaser, PlayerKind.bot, "random")  # the same name on the other side
    with pytest.raises(IntegrityError):
        r.addPlayer(ToySide.runner, PlayerKind.network, "random", path="x.pt")
    assert [p.name for p in r.players(activeOnly=False)] == ["random", "random"]
    r.addPlayer(ToySide.runner, PlayerKind.bot, "greedy")  # still usable after the failed insert
    assert [p.name for p in r.players(ToySide.runner)] == ["random", "greedy"]


def test_a_failed_benchmark_match_rolls_back_and_the_registry_stays_usable(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    opponent = r.addPlayer(ToySide.runner, PlayerKind.bot, "greedy")
    with pytest.raises(IntegrityError):  # a benchmark needs a name
        r.addBenchmarkMatch(ToySide.chaser, cast(Any, None), opponent.id, games=10, wins=8, seed=1)
    r.addBenchmarkMatch(ToySide.chaser, "oracle", opponent.id, games=10, wins=8, seed=1)  # still usable
    assert [(m.name, m.wins) for m in r.benchmarkMatches(ToySide.chaser, "oracle")] == [("oracle", 8)]


def test_registry_adds_and_gets_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    bot = r.addPlayer(ToySide.runner, PlayerKind.bot, "greedy")
    # the kind's value, not the member: addPlayer coerces it
    net = r.addPlayer(ToySide.chaser, cast(Any, "network"), "run-1", path="run-1/best.pt")
    child = r.addPlayer(ToySide.chaser, PlayerKind.network, "run-2", path="run-2/best.pt", parent=net.id, generation=3)
    assert r.player(bot.id) is bot and bot.side == "runner" and bot.kind == PlayerKind.bot
    assert (bot.games, bot.active, bot.path, bot.parentId, bot.generation) == (0, True, None, None, None)
    assert (bot.rating, bot.weight) == (0.0, 0.0)
    assert net.side == "chaser" and child.parentId == net.id and child.generation == 3
    assert bot.spec == "greedy" and child.spec == "run-2/best.pt"
    assert [p.id for p in r.players()] == [bot.id, net.id, child.id]
    assert [p.id for p in r.players(ToySide.chaser)] == [net.id, child.id]


def test_registry_add_match_adds_the_games_to_both_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    runner = r.addPlayer(ToySide.runner, PlayerKind.bot, "greedy")
    chaser = r.addPlayer(ToySide.chaser, PlayerKind.bot, "tracker")
    other = r.addPlayer(ToySide.chaser, PlayerKind.bot, "random")
    assert r.matchCount() == 0 and not r.hasMatch(runner.id, chaser.id)
    r.addMatch(runner.id, chaser.id, games=10, firstWins=7, metricHits=2, seed=123)
    r.addMatch(runner.id, chaser.id, games=4, firstWins=0, metricHits=4, seed=124)
    assert r.matchCount() == 2 and r.hasMatch(runner.id, chaser.id) and not r.hasMatch(runner.id, other.id)
    assert [(m.firstId, m.secondId, m.games, m.firstWins, m.metricHits, m.seed) for m in r.matches()] == [
        (runner.id, chaser.id, 10, 7, 2, 123),
        (runner.id, chaser.id, 4, 0, 4, 124),
    ]
    assert [m.seed for m in r.matches()[1:]] == [124]
    assert (r.player(runner.id).games, r.player(chaser.id).games, r.player(other.id).games) == (14, 14, 0)


def test_registry_open_generation_returns_the_unfinished_one_or_a_new_one(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert r.generations() == []
    first = r.openGeneration()
    assert r.openGeneration().id == first.id  # still unfinished: the same one
    assert first.finished is None and first.value is None
    r.finishGeneration(first.id, 0.42)
    second = r.openGeneration()
    assert second.id == first.id + 1
    assert [(g.id, g.value) for g in r.generations(finishedOnly=True)] == [(first.id, 0.42)]
    assert r.generations(finishedOnly=True)[0].finished is not None
    assert [g.id for g in r.generations()] == [first.id, second.id]


def test_registry_start_response_reuses_an_interrupted_response(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    parent = r.addPlayer(ToySide.runner, PlayerKind.network, "parent", path="parent.pt")
    generation = r.openGeneration()
    started = r.startResponse(generation.id, ToySide.runner, Role.main, None, "base-runner.pt")
    again = r.startResponse(generation.id, ToySide.runner, Role.main, parent.id, "parent.pt")  # after a crash
    assert again.id == started.id and (again.parentId, again.init) == (parent.id, "parent.pt")
    chaser = r.startResponse(generation.id, ToySide.chaser, Role.main, None, "plain-chaser.pt")
    assert chaser.id != started.id
    assert [(b.side, b.init) for b in r.responses()] == [  # by generation, then side (by its value), then role
        (ToySide.chaser, "plain-chaser.pt"),
        (ToySide.runner, "parent.pt"),
    ]
    assert [b.id for b in r.responses(ToySide.chaser)] == [chaser.id]
    assert (
        present(r.response(generation.id, ToySide.runner)).run is None
        and r.response(generation.id + 1, ToySide.runner) is None
    )


def test_registry_keeps_one_response_per_generation_side_and_role(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.openGeneration()
    main = r.startResponse(generation.id, ToySide.runner, Role.main, None, "base-runner.pt")
    exploiter = r.startResponse(generation.id, ToySide.runner, Role.exploiter, None, "base-runner.pt")
    assert exploiter.id != main.id and (main.role, exploiter.role) == (Role.main, Role.exploiter)
    assert present(r.response(generation.id, ToySide.runner)).id == main.id  # the main by default
    assert present(r.response(generation.id, ToySide.runner, Role.exploiter)).id == exploiter.id
    assert r.response(generation.id, ToySide.chaser, Role.exploiter) is None
    assert [b.id for b in r.responses(ToySide.runner, Role.exploiter)] == [exploiter.id]
    assert [b.id for b in r.responses(role=Role.main)] == [main.id]
    with pytest.raises(IntegrityError):  # the table itself allows only one
        r.session.add(BestResponse(generationId=generation.id, side=ToySide.runner, role=Role.main, init="x.pt"))
        r._commit()
    assert len(r.responses()) == 2


def test_registry_finish_response_records_the_run(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.openGeneration()
    response = r.startResponse(generation.id, ToySide.chaser, Role.main, None, "plain-chaser.pt")
    assert response.trained is None
    r.finishResponse(response.id, "run-7", "run-7/best.pt", 0.61, 0.2)
    done = present(r.response(generation.id, ToySide.chaser))
    assert (done.run, done.path, done.lastRate, done.randomRate) == ("run-7", "run-7/best.pt", 0.61, 0.2)
    assert done.trained is not None and done.championId is None


def test_registry_add_champion_joins_the_population_and_records_it(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    parent = r.addPlayer(ToySide.runner, PlayerKind.network, "parent", path="parent.pt")
    generation = r.openGeneration()
    response = r.startResponse(generation.id, ToySide.runner, Role.exploiter, parent.id, "parent.pt")
    r.finishResponse(response.id, "run-1", "run-1/best.pt", 0.6, 0.1)
    champion = r.addChampion(present(r.response(generation.id, ToySide.runner, Role.exploiter)))
    assert present(r.response(generation.id, ToySide.runner, Role.exploiter)).championId == champion.id
    assert (champion.side, champion.kind, champion.name, champion.path) == (
        ToySide.runner,
        PlayerKind.network,
        "run-1",
        "run-1/best.pt",
    )
    assert (champion.parentId, champion.generation, champion.active) == (parent.id, generation.id, True)
    assert champion.role == Role.exploiter and parent.role is None  # added players (bots, imports): no role
    r.close()
    reopened = Registry(paths.registryPath(tmp_path))
    committed = present(reopened.response(generation.id, ToySide.runner, Role.exploiter))
    assert committed.championId == champion.id
    assert reopened.player(champion.id).role == Role.exploiter


def test_registry_latest_champion_is_the_roles_snapshot_from_the_most_recent_generation(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert r.latestChampion(ToySide.runner) is None
    first = addChampion(r, ToySide.runner, "runner-1")
    chaser = addChampion(r, ToySide.chaser, "chaser-2")
    second = addChampion(r, ToySide.runner, "runner-3")
    exploiter = addChampion(r, ToySide.runner, "runner-exploiter-4", role=Role.exploiter)
    assert present(r.latestChampion(ToySide.runner)).id == second.id != first.id  # the main by default
    assert present(r.latestChampion(ToySide.runner, Role.main)).id == second.id
    assert present(r.latestChampion(ToySide.runner, Role.exploiter)).id == exploiter.id
    assert (
        present(r.latestChampion(ToySide.chaser)).id == chaser.id
        and r.latestChampion(ToySide.chaser, Role.exploiter) is None
    )
    unfinished = r.openGeneration()
    # training, no snapshot yet
    r.startResponse(unfinished.id, ToySide.runner, Role.main, second.id, present(second.path))
    assert present(r.latestChampion(ToySide.runner)).id == second.id


def exploiterRun(r: Registry, run: str, *, resets: bool | None, side: ToySide = ToySide.runner) -> int:
    """A finished main exploiter's run of a new generation, judged unless `resets` is None."""
    generation = r.openGeneration()
    response = r.startResponse(generation.id, side, Role.exploiter, None, "base.pt")
    r.finishResponse(response.id, run, f"{run}/last.pt", 0.5, 0.1)
    if resets is not None:
        r.recordJudgement(response.id, joins=resets, resets=resets)
    r.finishGeneration(generation.id, 0.5)
    return generation.id


def test_registry_counts_an_exploiters_runs_since_it_last_reset(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert (
        r.runsSinceReset(ToySide.runner, Role.exploiter, 1) == 1 and r.lastRun(ToySide.runner, Role.exploiter) is None
    )
    exploiterRun(r, "x-1", resets=False)
    assert r.runsSinceReset(ToySide.runner, Role.exploiter, 2) == 2  # this generation's run is the second
    exploiterRun(r, "x-2", resets=True)
    assert r.runsSinceReset(ToySide.runner, Role.exploiter, 3) == 1
    exploiterRun(r, "chaser-x-3", resets=False, side=ToySide.chaser)  # the other side doesn't count
    exploiterRun(r, "x-4", resets=False)
    exploiterRun(r, "x-5", resets=False)
    unfinished = r.openGeneration()
    r.startResponse(unfinished.id, ToySide.runner, Role.exploiter, None, "base.pt")  # training: not a run yet
    assert r.runsSinceReset(ToySide.runner, Role.exploiter, unfinished.id) == 3
    assert present(r.lastRun(ToySide.runner, Role.exploiter)).run == "x-5"
    assert r.runsSinceReset(ToySide.chaser, Role.exploiter, unfinished.id) == 2


def test_registry_a_finished_run_without_a_verdict_is_an_error(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    exploiterRun(r, "x-1", resets=None)
    with pytest.raises(ValueError, match="x-1 has no verdict"):
        r.runsSinceReset(ToySide.runner, Role.exploiter, 2)


def test_registry_keeps_a_main_exploiters_probe_and_judgement(tmp_path):
    path = paths.registryPath(tmp_path)
    r = Registry(path)
    generation = r.openGeneration()
    response = r.startResponse(generation.id, ToySide.chaser, Role.exploiter, None, "base.pt")
    assert r.verdict(response.id) is None
    r.recordProbe(response.id, mixRate=0.85, probeRate=0.2, curriculum=True)
    r.recordProbe(response.id, mixRate=0.85, probeRate=0.3, curriculum=True)  # a run that starts over probes again
    r.recordJudgement(response.id, joins=True, resets=True, checkRate=0.95, exploited=True)
    r.close()
    v = present(Registry(path).verdict(response.id))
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
    runner = r.addPlayer(ToySide.runner, PlayerKind.bot, "greedy")
    chaser = r.addPlayer(ToySide.chaser, PlayerKind.bot, "tracker")
    other = r.addPlayer(ToySide.chaser, PlayerKind.bot, "random")
    r.setEquilibrium(
        Equilibrium(
            weights={ToySide.runner: {runner.id: 1.0}, ToySide.chaser: {chaser.id: 0.25, other.id: 0.75}},
            ratings={ToySide.runner: {runner.id: 0.3}, ToySide.chaser: {chaser.id: 0.6, other.id: 0.7}},
            value=0.3,
        )
    )
    r.close()
    r = Registry(paths.registryPath(tmp_path))
    assert [(p.name, p.weight, p.rating) for p in r.players()] == [
        ("greedy", 1.0, 0.3),
        ("tracker", 0.25, 0.6),
        ("random", 0.75, 0.7),
    ]


def test_registry_retire_takes_a_player_out_of_the_population(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    p = r.addPlayer(ToySide.chaser, PlayerKind.network, "old", path="old.pt")
    r.retire(p.id)
    assert not r.player(p.id).active and r.players(ToySide.chaser) == []
    assert [q.id for q in r.players(ToySide.chaser, activeOnly=False)] == [p.id]


def test_registry_flags(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert not r.flag("bootstrapped")
    r.setFlag("bootstrapped")
    r.setFlag("bootstrapped")  # setting it again is harmless
    assert r.flag("bootstrapped") and not r.flag("other")


def test_registry_persists_across_reopening(tmp_path):
    path = paths.registryPath(tmp_path / "sub")
    r = Registry(path)
    runner = r.addPlayer(ToySide.runner, PlayerKind.network, "j", path="j.pt")
    chaser = r.addPlayer(ToySide.chaser, PlayerKind.bot, "random")
    r.addMatch(runner.id, chaser.id, 10, 6, 1, 7)
    r.retire(chaser.id)
    champion = addChampion(r, ToySide.runner, "run-1")
    unfinished = r.openGeneration()
    r.setFlag("bootstrapped")
    r.close()
    r = Registry(path)
    assert r.player(runner.id).games == 10 and not r.player(chaser.id).active and r.matchCount() == 1
    assert present(r.latestChampion(ToySide.runner)).id == champion.id and r.flag("bootstrapped")
    assert [g.finished is None for g in r.generations()] == [False, True]
    assert r.openGeneration().id == unfinished.id

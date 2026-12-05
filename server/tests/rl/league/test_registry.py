"""The league's records in sqlite (registry.py, models/)."""

from typing import Any, cast

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

pytest.importorskip("tianshou")  # needs the train group

from rl.side import Side
from tests.present import present
from tests.rl.league.helpers import addChampion
from tests.rl.league.old_models import OldBase, OldMatch, OldPlayer
from training import paths
from training.league.equilibrium import Equilibrium
from training.league.models import BestResponse, PlayerKind, Role
from training.league.registry import Registry


def test_registry_players_are_unique_per_side_and_a_failed_insert_rolls_back(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    r.addPlayer(Side.jack, PlayerKind.bot, "random")
    r.addPlayer(Side.police, PlayerKind.bot, "random")  # the same name on the other side
    with pytest.raises(IntegrityError):
        r.addPlayer(Side.jack, PlayerKind.network, "random", path="x.pt")
    assert [p.name for p in r.players(activeOnly=False)] == ["random", "random"]
    r.addPlayer(Side.jack, PlayerKind.bot, "evasive")  # still usable after the failed insert
    assert [p.name for p in r.players(Side.jack)] == ["random", "evasive"]


def test_registry_adds_and_gets_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    bot = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    # the kind's value, not the member: addPlayer coerces it
    net = r.addPlayer(Side.police, cast(Any, "network"), "run-1", path="run-1/best.pt")
    child = r.addPlayer(Side.police, PlayerKind.network, "run-2", path="run-2/best.pt", parent=net.id, generation=3)
    assert r.player(bot.id) is bot and bot.side == "jack" and bot.kind == PlayerKind.bot
    assert (bot.games, bot.active, bot.path, bot.parentId, bot.generation) == (0, True, None, None, None)
    assert (bot.rating, bot.weight) == (0.0, 0.0)
    assert net.side == "police" and child.parentId == net.id and child.generation == 3
    assert bot.spec == "evasive" and child.spec == "run-2/best.pt"
    assert [p.id for p in r.players()] == [bot.id, net.id, child.id]
    assert [p.id for p in r.players(Side.police)] == [net.id, child.id]


def test_registry_add_match_adds_the_games_to_both_players(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    jack = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    police = r.addPlayer(Side.police, PlayerKind.bot, "heuristic")
    other = r.addPlayer(Side.police, PlayerKind.bot, "random")
    assert r.matchCount() == 0 and not r.hasMatch(jack.id, police.id)
    r.addMatch(jack.id, police.id, games=10, firstWins=7, metricHits=2, seed=123)
    r.addMatch(jack.id, police.id, games=4, firstWins=0, metricHits=4, seed=124)
    assert r.matchCount() == 2 and r.hasMatch(jack.id, police.id) and not r.hasMatch(jack.id, other.id)
    assert [(m.firstId, m.secondId, m.games, m.firstWins, m.metricHits, m.seed) for m in r.matches()] == [
        (jack.id, police.id, 10, 7, 2, 123),
        (jack.id, police.id, 4, 0, 4, 124),
    ]
    assert [m.seed for m in r.matches()[1:]] == [124]
    assert (r.player(jack.id).games, r.player(police.id).games, r.player(other.id).games) == (14, 14, 0)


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
    parent = r.addPlayer(Side.jack, PlayerKind.network, "parent", path="parent.pt")
    generation = r.openGeneration()
    started = r.startResponse(generation.id, Side.jack, Role.main, None, "base-jack.pt")
    again = r.startResponse(generation.id, Side.jack, Role.main, parent.id, "parent.pt")  # after a crash
    assert again.id == started.id and (again.parentId, again.init) == (parent.id, "parent.pt")
    police = r.startResponse(generation.id, Side.police, Role.main, None, "plain-police.pt")
    assert police.id != started.id
    assert [(b.side, b.init) for b in r.responses()] == [(Side.jack, "parent.pt"), (Side.police, "plain-police.pt")]
    assert [b.id for b in r.responses(Side.police)] == [police.id]
    assert (
        present(r.response(generation.id, Side.jack)).run is None and r.response(generation.id + 1, Side.jack) is None
    )


def test_registry_keeps_one_response_per_generation_side_and_role(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.openGeneration()
    main = r.startResponse(generation.id, Side.jack, Role.main, None, "base-jack.pt")
    exploiter = r.startResponse(generation.id, Side.jack, Role.exploiter, None, "base-jack.pt")
    assert exploiter.id != main.id and (main.role, exploiter.role) == (Role.main, Role.exploiter)
    assert present(r.response(generation.id, Side.jack)).id == main.id  # the main by default
    assert present(r.response(generation.id, Side.jack, Role.exploiter)).id == exploiter.id
    assert r.response(generation.id, Side.police, Role.exploiter) is None
    assert [b.id for b in r.responses(Side.jack, Role.exploiter)] == [exploiter.id]
    assert [b.id for b in r.responses(role=Role.main)] == [main.id]
    with pytest.raises(IntegrityError):  # the table itself allows only one
        r.session.add(BestResponse(generationId=generation.id, side=Side.jack, role=Role.main, init="x.pt"))
        r._commit()
    assert len(r.responses()) == 2


def test_registry_finish_response_records_the_run(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    generation = r.openGeneration()
    response = r.startResponse(generation.id, Side.police, Role.main, None, "plain-police.pt")
    assert response.trained is None
    r.finishResponse(response.id, "run-7", "run-7/best.pt", 0.61, 0.2)
    done = present(r.response(generation.id, Side.police))
    assert (done.run, done.path, done.lastRate, done.randomRate) == ("run-7", "run-7/best.pt", 0.61, 0.2)
    assert done.trained is not None and done.championId is None


def test_registry_add_champion_joins_the_population_and_records_it(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    parent = r.addPlayer(Side.jack, PlayerKind.network, "parent", path="parent.pt")
    generation = r.openGeneration()
    response = r.startResponse(generation.id, Side.jack, Role.exploiter, parent.id, "parent.pt")
    r.finishResponse(response.id, "run-1", "run-1/best.pt", 0.6, 0.1)
    champion = r.addChampion(present(r.response(generation.id, Side.jack, Role.exploiter)))
    assert present(r.response(generation.id, Side.jack, Role.exploiter)).championId == champion.id
    assert (champion.side, champion.kind, champion.name, champion.path) == (
        Side.jack,
        PlayerKind.network,
        "run-1",
        "run-1/best.pt",
    )
    assert (champion.parentId, champion.generation, champion.active) == (parent.id, generation.id, True)
    assert champion.role == Role.exploiter and parent.role is None  # added players (bots, imports): no role
    r.close()
    reopened = Registry(paths.registryPath(tmp_path))
    assert present(reopened.response(generation.id, Side.jack, Role.exploiter)).championId == champion.id  # committed
    assert reopened.player(champion.id).role == Role.exploiter


def test_registry_latest_champion_is_the_roles_snapshot_from_the_most_recent_generation(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert r.latestChampion(Side.jack) is None
    first = addChampion(r, Side.jack, "jack-1")
    police = addChampion(r, Side.police, "police-2")
    second = addChampion(r, Side.jack, "jack-3")
    exploiter = addChampion(r, Side.jack, "jack-exploiter-4", role=Role.exploiter)
    assert present(r.latestChampion(Side.jack)).id == second.id != first.id  # the main by default
    assert present(r.latestChampion(Side.jack, Role.main)).id == second.id
    assert present(r.latestChampion(Side.jack, Role.exploiter)).id == exploiter.id
    assert (
        present(r.latestChampion(Side.police)).id == police.id and r.latestChampion(Side.police, Role.exploiter) is None
    )
    unfinished = r.openGeneration()
    r.startResponse(unfinished.id, Side.jack, Role.main, second.id, present(second.path))  # training, no snapshot yet
    assert present(r.latestChampion(Side.jack)).id == second.id


def exploiterRun(r: Registry, run: str, resets: bool | None, side: Side = Side.jack) -> int:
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
    assert r.runsSinceReset(Side.jack, Role.exploiter, 1) == 1 and r.lastRun(Side.jack, Role.exploiter) is None
    exploiterRun(r, "x-1", resets=False)
    assert r.runsSinceReset(Side.jack, Role.exploiter, 2) == 2  # this generation's run is the second
    exploiterRun(r, "x-2", resets=True)
    assert r.runsSinceReset(Side.jack, Role.exploiter, 3) == 1
    exploiterRun(r, "police-x-3", resets=False, side=Side.police)  # the other side doesn't count
    exploiterRun(r, "x-4", resets=False)
    exploiterRun(r, "x-5", resets=False)
    unfinished = r.openGeneration()
    r.startResponse(unfinished.id, Side.jack, Role.exploiter, None, "base.pt")  # training: not a run yet
    assert r.runsSinceReset(Side.jack, Role.exploiter, unfinished.id) == 3
    assert present(r.lastRun(Side.jack, Role.exploiter)).run == "x-5"
    assert r.runsSinceReset(Side.police, Role.exploiter, unfinished.id) == 2


def test_registry_a_finished_run_without_a_verdict_is_an_error(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    exploiterRun(r, "x-1", resets=None)
    with pytest.raises(ValueError, match="x-1 has no verdict"):
        r.runsSinceReset(Side.jack, Role.exploiter, 2)


def test_registry_keeps_a_main_exploiters_probe_and_judgement(tmp_path):
    path = paths.registryPath(tmp_path)
    r = Registry(path)
    generation = r.openGeneration()
    response = r.startResponse(generation.id, Side.police, Role.exploiter, None, "base.pt")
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
    jack = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    police = r.addPlayer(Side.police, PlayerKind.bot, "heuristic")
    other = r.addPlayer(Side.police, PlayerKind.bot, "random")
    r.setEquilibrium(
        Equilibrium(
            weights={Side.jack: {jack.id: 1.0}, Side.police: {police.id: 0.25, other.id: 0.75}},
            ratings={Side.jack: {jack.id: 0.3}, Side.police: {police.id: 0.6, other.id: 0.7}},
            value=0.3,
        )
    )
    r.close()
    r = Registry(paths.registryPath(tmp_path))
    assert [(p.name, p.weight, p.rating) for p in r.players()] == [
        ("evasive", 1.0, 0.3),
        ("heuristic", 0.25, 0.6),
        ("random", 0.75, 0.7),
    ]


def test_registry_retire_takes_a_player_out_of_the_population(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    p = r.addPlayer(Side.police, PlayerKind.network, "old", path="old.pt")
    r.retire(p.id)
    assert not r.player(p.id).active and r.players(Side.police) == []
    assert [q.id for q in r.players(Side.police, activeOnly=False)] == [p.id]


def test_registry_flags(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    assert not r.flag("bootstrapped")
    r.setFlag("bootstrapped")
    r.setFlag("bootstrapped")  # setting it again is harmless
    assert r.flag("bootstrapped") and not r.flag("other")


def test_registry_persists_across_reopening(tmp_path):
    path = paths.registryPath(tmp_path / "sub")
    r = Registry(path)
    jack = r.addPlayer(Side.jack, PlayerKind.network, "j", path="j.pt")
    police = r.addPlayer(Side.police, PlayerKind.bot, "random")
    r.addMatch(jack.id, police.id, 10, 6, 1, 7)
    r.retire(police.id)
    champion = addChampion(r, Side.jack, "run-1")
    unfinished = r.openGeneration()
    r.setFlag("bootstrapped")
    r.close()
    r = Registry(path)
    assert r.player(jack.id).games == 10 and not r.player(police.id).active and r.matchCount() == 1
    assert present(r.latestChampion(Side.jack)).id == champion.id and r.flag("bootstrapped")
    assert [g.finished is None for g in r.generations()] == [False, True]
    assert r.openGeneration().id == unfinished.id


def test_a_registry_written_by_the_old_models_opens_and_reads_the_same(tmp_path):
    """A running league's registry has the players' side as an enum and the
    matches' columns named after Jack and the police: it must resume on the new models."""
    path = paths.registryPath(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}")
    OldBase.metadata.create_all(engine)
    with Session(engine) as session:
        jack = OldPlayer(side=Side.jack, kind=PlayerKind.bot, name="evasive", games=10)
        police = OldPlayer(side=Side.police, kind=PlayerKind.network, name="run-1", path="run-1/last.pt", games=10)
        session.add_all([jack, police])
        session.flush()
        session.add(OldMatch(jackId=jack.id, policeId=police.id, games=10, jackWins=7, arrests=2, seed=101_002))
        session.commit()
        ids = (jack.id, police.id)
    engine.dispose()
    with Registry(path) as r:
        assert [(p.side, p.name) for p in r.players(Side.jack)] == [("jack", "evasive")]
        assert [(p.side, p.spec) for p in r.players(Side.police)] == [("police", "run-1/last.pt")]
        [match] = r.matches()
        assert (match.firstId, match.secondId, match.games, match.firstWins, match.metricHits) == (*ids, 10, 7, 2)
        assert r.hasMatch(*ids) and match.seed == 101_002
        r.addMatch(*ids, games=4, firstWins=1, metricHits=3, seed=101_012)  # the league goes on writing
        assert r.player(ids[0]).games == 14
    engine = create_engine(f"sqlite:///{path}")
    with Session(engine) as session:
        old = session.scalars(select(OldMatch).order_by(OldMatch.id)).all()
        assert [(m.jackWins, m.arrests) for m in old] == [(7, 2), (1, 3)]  # in the old columns
    engine.dispose()

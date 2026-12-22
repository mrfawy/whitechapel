"""A new league: each population's pool (bots by name, checkpoints) and their first matches (League.bootstrap)."""

import pytest
import torch

from packages.train.tests.league.fakes import FakeMatches
from packages.train.tests.league.helpers import (
    GAME,
    POOLS,
    POPULATIONS,
    networks,
    newLeague,
    penniesScore,
    saveCheckpoint,
    weightsNow,
)
from whitechapel.agents import makePolicy
from whitechapel.agents.paths import portable
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, RUNNERS
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.league import match_seeds
from whitechapel.train.league.models import Milestone, PlayerKind
from whitechapel.train.matches import matches
from whitechapel.train.population_roles import PopulationRoles


def test_bootstrap_adds_each_populations_pool_and_only_it(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    r = lg.registry
    for players in POPULATIONS:
        assert [p.name for p in r.players.all(players)] == POOLS[players]
        assert all(p.kind == PlayerKind.bot and p.path is None for p in r.players.all(players))
    assert r.generations.passed(Milestone.bootstrapped)


def test_a_pool_is_the_configs_registered_but_unlisted_policies_stay_out(tmp_path):
    roles = {RUNNERS.name: PopulationRoles(pool=("greedy",)), CHASERS.name: PopulationRoles(pool=("tracker", "random"))}
    lg = newLeague(tmp_path, roles=roles)
    lg.bootstrap()
    assert [p.name for p in lg.registry.players.all(RUNNERS)] == ["greedy"]  # random is registered, not listed
    assert [p.name for p in lg.registry.players.all(CHASERS)] == ["tracker", "random"]


def test_a_pool_refuses_a_name_nothing_registered_and_a_checkpoint_of_the_other_population(tmp_path):
    with pytest.raises(ValueError, match="no runner policy 'nope'"):
        newLeague(tmp_path / "a", roles={RUNNERS.name: PopulationRoles(pool=("nope",))}).bootstrap()
    chaser = str(saveCheckpoint(tmp_path / "seeds" / "chaser.pt", CHASERS))
    with pytest.raises(ValueError, match="is player.chaser's, not player.runner's"):
        newLeague(tmp_path / "b", roles={RUNNERS.name: PopulationRoles(pool=(chaser,))}).bootstrap()


def test_bootstrap_plays_every_pair_once_and_solves(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    r = lg.registry
    runners, chasers = r.players.all(RUNNERS), r.players.all(CHASERS)
    assert len(lg.fakeMatches.calls) == r.matches.count() == len(runners) * len(chasers) == 6
    assert sorted(lg.fakeMatches.calls) == sorted((a.spec, b.spec) for a in runners for b in chasers)
    assert len({m.seed for m in r.matches.all()}) == r.matches.count()  # every pairing its own games
    assert all(a.games == 10 * len(chasers) for a in runners) and all(b.games == 10 * len(runners) for b in chasers)
    # the pennies equilibrium, stored as weights and ratings
    assert weightsNow(r, RUNNERS) == pytest.approx({"greedy": 0.4, "random": 0.6})
    assert weightsNow(r, CHASERS) == pytest.approx({"greedy": 0.7, "random": 0.3, "tracker": 0.0})
    assert {p.name: p.rating for p in runners} == pytest.approx({"greedy": 0.48, "random": 0.48})
    assert {p.name: p.rating for p in chasers} == pytest.approx({"greedy": 0.52, "random": 0.52, "tracker": 0.0})


def test_a_cell_plays_a_batch_at_a_time_until_its_win_rate_is_precise(tmp_path):
    lg = newLeague(tmp_path, cellBatch=10, cellPrecision=0.22, cellCap=40)
    lg.bootstrap()
    r = lg.registry
    games = {(m.firstId, m.secondId): [] for m in r.matches.all()}
    for m in r.matches.all():
        games[(m.firstId, m.secondId)].append((m.seed - match_seeds.matchSeed(m.firstId, m.secondId), m.games))
    names = {p.id: p.name for p in r.players.all()}
    played = {(names[first], names[second]): batches for (first, second), batches in games.items()}
    # the pennies table: a lopsided pair (90%, or the tracker that never catches) is precise after a batch,
    # a closer one plays another, going on from its seeds
    assert played == {
        ("greedy", "random"): [(0, 10)],
        ("greedy", "greedy"): [(0, 10), (10, 10)],
        ("greedy", "tracker"): [(0, 10)],
        ("random", "random"): [(0, 10), (10, 10)],
        ("random", "greedy"): [(0, 10), (10, 10)],
        ("random", "tracker"): [(0, 10)],
    }


def test_bootstrap_copies_the_imports_into_the_league_with_their_population_and_name(tmp_path):
    runnerImport = saveCheckpoint(tmp_path / "seeds" / "runner-run-a" / "best.pt", RUNNERS)
    chaserImport = saveCheckpoint(tmp_path / "seeds" / "chaser-seed.pt", CHASERS)
    lg = newLeague(tmp_path, imports=[str(runnerImport), str(chaserImport)])
    lg.bootstrap()
    r = lg.registry
    [runner] = networks(r, RUNNERS)
    [chaser] = networks(r, CHASERS)
    imports = tmp_path / "league" / "imports"
    assert (runner.name, runner.path, runner.generation) == (
        "import-runner-run-a",
        portable(imports / "import-runner-run-a.pt"),
        None,
    )
    assert (chaser.name, chaser.path) == ("import-chaser-seed", portable(imports / "import-chaser-seed.pt"))
    assert (imports / "import-runner-run-a.pt").read_bytes() == runnerImport.read_bytes()
    assert r.matches.has(runner.id, chaser.id) and r.matches.count() == 3 * 4
    assert (runner.spec, chaser.spec) in lg.fakeMatches.calls  # played from the league's copies


def test_bootstrap_twice_does_nothing(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    before = [(p.id, p.name, p.rating, p.weight, p.games) for p in lg.registry.players.all(activeOnly=False)]
    lg.bootstrap()
    lg.registry.close()
    again = newLeague(tmp_path, play=lg.fakeMatches)
    again.bootstrap()
    after = [(p.id, p.name, p.rating, p.weight, p.games) for p in again.registry.players.all(activeOnly=False)]
    assert after == before and again.registry.matches.count() == len(lg.fakeMatches.calls) == 6


def test_bootstrap_resumes_after_a_crashed_match(tmp_path):
    crashing = FakeMatches(penniesScore, failAt=lambda job, played: played == 4)
    lg = newLeague(tmp_path, play=crashing)
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.bootstrap()
    assert lg.registry.matches.count() == 4 and not lg.registry.generations.passed(Milestone.bootstrapped)
    lg.registry.close()

    lg = newLeague(tmp_path)
    lg.bootstrap()
    r = lg.registry
    assert len(lg.fakeMatches.calls) == 2  # only the pairs that hadn't met
    assert r.matches.count() == 6 and len(r.players.all(activeOnly=False)) == 5  # no bot added twice
    assert r.generations.passed(Milestone.bootstrapped)


def test_imports_of_another_network_shape_play_alongside_the_leagues_networks(tmp_path):
    twoLayers = saveCheckpoint(tmp_path / "seeds" / "old-runner" / "best.pt", RUNNERS, hidden=8, layers=2)
    baseChaser = saveCheckpoint(tmp_path / "warmup" / "chaser.pt", CHASERS, hidden=8, layers=3)
    lg = newLeague(tmp_path, imports=[str(twoLayers)], bases={CHASERS.name: str(baseChaser)})
    lg.run(generations=1)
    r = lg.registry
    imported = next(p for p in networks(r, RUNNERS) if p.name == "import-old-runner")
    chaserMain = present(r.players.latestChampion(CHASERS))
    assert torch.load(present(imported.path))["layers"] == 2
    assert torch.load(present(chaserMain.path))["layers"] == 3  # a copy of the chaser base network
    assert r.matches.has(imported.id, chaserMain.id)
    # the league's matches were scripted: one real game between the two shapes
    result = matches.play(
        GAME, makePolicy(GAME, ToySide.runner, imported.spec), makePolicy(GAME, ToySide.chaser, chaserMain.spec), 1, 3
    )
    assert result.games == 1

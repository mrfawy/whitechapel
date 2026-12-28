"""A new league: each side's pool (bots by name, checkpoints) and their first matches (League.bootstrap)."""

import pytest
import torch

from packages.train.tests.league.fakes import FakeMatches
from packages.train.tests.league.helpers import (
    GAME,
    POOLS,
    networks,
    newLeague,
    penniesScore,
    saveCheckpoint,
)
from thoth.agents import makePolicy
from thoth.agents.paths import portable
from thoth.core.testing.present import present
from thoth.train.league.league_ratings import LeagueRatings
from thoth.train.league.models import Milestone, PlayerKind
from thoth.train.matches import matches
from thoth.train.side_roles import SideRoles
from toychase.toy_side import ToySide


def test_bootstrap_adds_each_sides_pool_and_only_it(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    r = lg.registry
    for side in ToySide:
        assert [p.name for p in r.population.players(side)] == POOLS[side]
        assert all(p.kind == PlayerKind.bot and p.path is None for p in r.population.players(side))
    assert r.generations.passed(Milestone.bootstrapped)


def test_a_pool_is_the_configs_registered_but_unlisted_policies_stay_out(tmp_path):
    roles = {"runner": SideRoles(pool=("greedy",)), "chaser": SideRoles(pool=("tracker", "random"))}
    lg = newLeague(tmp_path, roles=roles)
    lg.bootstrap()
    assert [p.name for p in lg.registry.population.players(ToySide.runner)] == [
        "greedy"
    ]  # random is registered, not listed
    assert [p.name for p in lg.registry.population.players(ToySide.chaser)] == ["tracker", "random"]


def test_a_pool_refuses_a_name_nothing_registered_and_a_checkpoint_of_the_other_side(tmp_path):
    with pytest.raises(ValueError, match="no runner policy 'nope'"):
        newLeague(tmp_path / "a", roles={"runner": SideRoles(pool=("nope",))}).bootstrap()
    chaser = str(saveCheckpoint(tmp_path / "seeds" / "chaser.pt", ToySide.chaser))
    with pytest.raises(ValueError, match="plays chaser, not toy's runner: it can't be in the runner pool"):
        newLeague(tmp_path / "b", roles={"runner": SideRoles(pool=(chaser,))}).bootstrap()


def test_bootstrap_plays_every_pair_once(tmp_path):
    lg = newLeague(tmp_path, evalGames=10)
    lg.bootstrap()
    r = lg.registry
    runners, chasers = r.population.players(ToySide.runner), r.population.players(ToySide.chaser)
    assert len(lg.fakeMatches.calls) == r.matches.count() == len(runners) * len(chasers) == 6
    assert sorted(lg.fakeMatches.calls) == sorted((a.spec, b.spec) for a in runners for b in chasers)
    assert len({m.seed for m in r.matches.all()}) == r.matches.count()  # every pairing its own games
    assert all(a.games == 10 * len(chasers) for a in runners) and all(b.games == 10 * len(runners) for b in chasers)


def test_the_bootstrap_rates_every_pool_player_the_first_pinned_at_zero(tmp_path):
    lg = newLeague(tmp_path, evalGames=10)
    lg.bootstrap()
    r = lg.registry
    ratings = LeagueRatings.of(r, ToySide.runner)
    runners, chasers = r.population.players(ToySide.runner), r.population.players(ToySide.chaser)
    rated = {(p.side, p.name): present(ratings.rating(p)).value for p in runners + chasers}
    assert rated[(ToySide.runner, runners[0].name)] == 0.0
    # the tracker catches no one: the chaser rated lowest
    assert min(rated, key=rated.__getitem__) == (ToySide.chaser, "tracker")


def test_bootstrap_copies_the_imports_into_the_league_with_their_side_and_name(tmp_path):
    runnerImport = saveCheckpoint(tmp_path / "seeds" / "runner-run-a" / "best.pt", ToySide.runner)
    chaserImport = saveCheckpoint(tmp_path / "seeds" / "chaser-seed.pt", ToySide.chaser)
    lg = newLeague(tmp_path, imports=[str(runnerImport), str(chaserImport)])
    lg.bootstrap()
    r = lg.registry
    [runner] = networks(r, ToySide.runner)
    [chaser] = networks(r, ToySide.chaser)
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
    before = [(p.id, p.name, p.games) for p in lg.registry.population.players()]
    lg.bootstrap()
    lg.registry.close()
    again = newLeague(tmp_path, play=lg.fakeMatches)
    again.bootstrap()
    after = [(p.id, p.name, p.games) for p in again.registry.population.players()]
    assert after == before and again.registry.matches.count() == len(lg.fakeMatches.calls) == 6


def test_bootstrap_resumes_after_a_crashed_match(tmp_path):
    crashing = FakeMatches(penniesScore, failAt=lambda runner, chaser, played: played == 4)
    lg = newLeague(tmp_path, play=crashing)
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.bootstrap()
    assert lg.registry.matches.count() == 4 and not lg.registry.generations.passed(Milestone.bootstrapped)
    lg.registry.close()

    lg = newLeague(tmp_path)
    lg.bootstrap()
    r = lg.registry
    assert len(lg.fakeMatches.calls) == 2  # only the pairs that hadn't met
    assert r.matches.count() == 6 and len(r.population.players()) == 5  # no bot added twice
    assert r.generations.passed(Milestone.bootstrapped)


def test_imports_of_another_network_shape_play_alongside_the_leagues_networks(tmp_path):
    twoLayers = saveCheckpoint(tmp_path / "seeds" / "old-runner" / "best.pt", ToySide.runner, hidden=8, layers=2)
    baseChaser = saveCheckpoint(tmp_path / "warmup" / "chaser.pt", ToySide.chaser, hidden=8, layers=3)
    lg = newLeague(tmp_path, imports=[str(twoLayers)], bases={"chaser": str(baseChaser)})
    lg.run(generations=1)
    r = lg.registry
    imported = next(p for p in networks(r, ToySide.runner) if p.name == "import-old-runner")
    chaserMain = present(r.population.latestChampion(ToySide.chaser))
    assert torch.load(present(imported.path))["layers"] == 2
    assert torch.load(present(chaserMain.path))["layers"] == 3  # a copy of the chaser base network
    assert r.matches.has(imported.id, chaserMain.id)
    # the league's matches were scripted: one real game between the two shapes
    result = matches.play(
        GAME, makePolicy(GAME, ToySide.runner, imported.spec), makePolicy(GAME, ToySide.chaser, chaserMain.spec), 1, 3
    )
    assert result.games == 1

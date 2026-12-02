"""A new league: the bots, the imports and their first matches (League.bootstrap)."""

from pathlib import Path

import pytest

pytest.importorskip("tianshou")  # needs the train group

import torch

from rl.paths import SERVER, portable
from rl.policies import make, names
from rl.side import Side
from tests.present import present
from tests.rl.league.fakes import FakeMatches
from tests.rl.league.helpers import networks, newLeague, penniesScore, saveCheckpoint, weightsNow
from training.league import matches
from training.league.league import League
from training.league.models import PlayerKind


def test_bootstrap_adds_every_bot_of_both_sides(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    r = lg.registry
    for side in Side:
        assert [p.name for p in r.players(side)] == names(side)
        assert all(p.kind == PlayerKind.bot and p.path is None for p in r.players(side))
    assert r.flag("bootstrapped")


def test_bootstrap_plays_every_pair_once_and_solves(tmp_path):
    lg = newLeague(tmp_path, evalGames=10)
    lg.bootstrap()
    r = lg.registry
    jacks, police = r.players(Side.jack), r.players(Side.police)
    assert len(lg.fakeMatches.calls) == r.matchCount() == len(jacks) * len(police) == 8
    assert sorted(lg.fakeMatches.calls) == sorted((j.spec, p.spec) for j in jacks for p in police)
    assert len({m.seed for m in r.matches()}) == r.matchCount()  # every pairing its own games
    assert all(j.games == 10 * len(police) for j in jacks) and all(p.games == 10 * len(jacks) for p in police)
    # the pennies equilibrium, stored as weights and ratings
    assert weightsNow(r, Side.jack) == pytest.approx(
        {"evasive": 0.4, "random": 0.0, "shortest_path": 0.0, "wander": 0.6}
    )
    assert weightsNow(r, Side.police) == pytest.approx({"heuristic": 0.7, "random": 0.3})
    assert {p.name: p.rating for p in jacks} == pytest.approx(
        {"evasive": 0.48, "random": 0.0, "shortest_path": 0.0, "wander": 0.48}
    )
    assert {p.name: p.rating for p in police} == pytest.approx({"heuristic": 0.52, "random": 0.52})


def test_bootstrap_copies_the_imports_into_the_league_with_their_side_and_name(tmp_path):
    jackImport = saveCheckpoint(tmp_path / "seeds" / "jack-run-a" / "best.pt", Side.jack)
    policeImport = saveCheckpoint(tmp_path / "seeds" / "police-seed.pt", Side.police)
    lg = newLeague(tmp_path, imports=[str(jackImport), str(policeImport)])
    lg.bootstrap()
    r = lg.registry
    [jack] = networks(r, Side.jack)
    [police] = networks(r, Side.police)
    imports = tmp_path / "league" / "imports"
    assert (jack.name, jack.path, jack.generation) == (
        "import-jack-run-a",
        portable(imports / "import-jack-run-a.pt"),
        None,
    )
    assert (police.name, police.path) == ("import-police-seed", portable(imports / "import-police-seed.pt"))
    assert (imports / "import-jack-run-a.pt").read_bytes() == jackImport.read_bytes()
    assert r.hasMatch(jack.id, police.id) and r.matchCount() == 5 * 3
    assert (jack.spec, police.spec) in lg.fakeMatches.calls  # played from the league's copies


def test_an_imports_name_is_its_run_folder_or_its_file_name():
    assert League._importName(SERVER / "training" / "checkpoints" / "run-x" / "best.pt") == "import-run-x"
    assert League._importName(Path("runs/run-y/last.pt")) == "import-run-y"
    assert League._importName(Path("seeds/strong.pt")) == "import-strong"


def test_bootstrap_twice_does_nothing(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    before = [(p.id, p.name, p.rating, p.weight, p.games) for p in lg.registry.players(activeOnly=False)]
    lg.bootstrap()
    lg.registry.close()
    again = newLeague(tmp_path, play=lg.fakeMatches)
    again.bootstrap()
    after = [(p.id, p.name, p.rating, p.weight, p.games) for p in again.registry.players(activeOnly=False)]
    assert after == before and again.registry.matchCount() == len(lg.fakeMatches.calls) == 8


def test_bootstrap_resumes_after_a_crashed_match(tmp_path):
    crashing = FakeMatches(penniesScore, failAt=lambda jack, police, played: played == 5)
    lg = newLeague(tmp_path, play=crashing)
    with pytest.raises(RuntimeError, match="match crashed"):
        lg.bootstrap()
    assert lg.registry.matchCount() == 5 and not lg.registry.flag("bootstrapped")
    lg.registry.close()

    lg = newLeague(tmp_path)
    lg.bootstrap()
    r = lg.registry
    assert len(lg.fakeMatches.calls) == 3  # only the pairs that hadn't met
    assert r.matchCount() == 8 and len(r.players(activeOnly=False)) == 6  # no bot added twice
    assert r.flag("bootstrapped")


def test_imports_of_another_network_shape_play_alongside_the_leagues_networks(tmp_path):
    twoLayers = saveCheckpoint(tmp_path / "seeds" / "old-jack" / "best.pt", Side.jack, hidden=8, layers=2)
    basePolice = saveCheckpoint(tmp_path / "warmup" / "police.pt", Side.police, hidden=8, layers=3)
    lg = newLeague(tmp_path, imports=[str(twoLayers)], basePolice=str(basePolice))
    lg.run(generations=1)
    r = lg.registry
    imported = next(p for p in networks(r, Side.jack) if p.name == "import-old-jack")
    policeMain = present(r.latestChampion(Side.police))
    assert torch.load(present(imported.path))["layers"] == 2
    assert torch.load(present(policeMain.path))["layers"] == 3  # a copy of the police base network
    assert r.hasMatch(imported.id, policeMain.id)
    # the league's matches were scripted: one real game between the two shapes
    result = matches.play(make(Side.jack, imported.spec), make(Side.police, policeMain.spec), games=1, seed=3)
    assert result.games == 1

"""Where a league's sides start (train/league/population.py): each side's base,
a checkpoint or a new network of its shape, made once in the league's folder;
a base that can't be is refused when the league starts."""

import pytest
import torch

from packages.train.tests.league.helpers import callsOf, newLeague, saveCheckpoint
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.train.league.models import Role
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE
from toychase.toy_side import ToySide

NEW = {side.value: "new" for side in ToySide}
SHAPES = {"runner": NetworkSpec.of("mlp", hidden=16), "chaser": NetworkSpec.of("gnn", layers=1, hidden=8)}


def test_a_league_from_new_bases_starts_each_side_from_a_new_network_of_its_shape(tmp_path):
    lg = newLeague(tmp_path, bases=NEW, networks=SHAPES)
    lg.run(generations=1)
    for side in ToySide:
        base = tmp_path / "league" / "base" / f"{side.value}.pt"
        assert (Checkpoint.load(base).side, Checkpoint.load(base).network) == (side.value, SHAPES[side.value])
    assert {call.config.start for call in callsOf(lg.fakeTrainer, Role.main)} == {
        str(tmp_path / "league" / "base" / f"{side.value}.pt") for side in ToySide
    }


def test_new_bases_are_drawn_from_the_leagues_seed(tmp_path):
    def baseWeights(folder: str, seed: int) -> dict:
        lg = newLeague(tmp_path, bases=NEW, networks=SHAPES, seed=seed, location=tmp_path / folder)
        lg.population.addBases()
        lg.registry.close()
        return Checkpoint.load(tmp_path / folder / "base" / "runner.pt").actor

    same, again, other = baseWeights("a", 1), baseWeights("b", 1), baseWeights("c", 2)
    assert all(torch.equal(same[name], again[name]) for name in same)
    assert not all(torch.equal(same[name], other[name]) for name in same)


def test_a_checkpoint_base_is_copied_as_it_is(tmp_path):
    chaser = saveCheckpoint(tmp_path / "earlier" / "chaser.pt", ToySide.chaser, layers=3)
    lg = newLeague(tmp_path, bases={"runner": "new", "chaser": str(chaser)})
    lg.population.addBases()
    assert (tmp_path / "league" / "base" / "chaser.pt").read_bytes() == chaser.read_bytes()


def test_a_base_that_doesnt_exist_is_refused_before_the_league_plays(tmp_path):
    lg = newLeague(tmp_path, bases={"runner": str(tmp_path / "gone.pt"), "chaser": "new"})
    with pytest.raises(ValueError, match="no checkpoint at"):
        lg.run(generations=1)
    assert lg.registry.matches.count() == 0 and not lg.fakeMatches.calls


def test_a_base_of_another_side_is_refused(tmp_path):
    chaser = saveCheckpoint(tmp_path / "earlier" / "chaser.pt", ToySide.chaser)
    lg = newLeague(tmp_path, bases={"runner": str(chaser), "chaser": "new"})
    with pytest.raises(ValueError, match="plays chaser, not toy's runner: it can't be the runner base"):
        lg.run(generations=1)


def test_a_base_of_another_game_is_refused(tmp_path):
    cross = tmp_path / "tictactoe" / "cross.pt"
    Checkpoint.new(TICTACTOE, TicTacToeSide.cross, NetworkSpec.of("mlp", hidden=8), {}).save(cross)
    lg = newLeague(tmp_path, bases={"runner": "new", "chaser": str(cross)})
    with pytest.raises(ValueError, match="plays cross, not toy's chaser"):
        lg.run(generations=1)


def test_a_league_without_a_base_is_refused(tmp_path):
    lg = newLeague(tmp_path, bases={"runner": None, "chaser": "new"})
    with pytest.raises(ValueError, match="names no runner base"):
        lg.run(generations=1)

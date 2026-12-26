import pytest

from thoth.agents.agent_side import agentSide
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide


def test_a_checkpoint_plays_its_own_side(tmp_path):
    path = tmp_path / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    assert agentSide(GAME, str(path)) == ToySide.chaser


def test_a_bot_plays_the_one_population_with_a_bot_of_its_name():
    assert agentSide(GAME, "tracker") == ToySide.chaser
    assert agentSide(TICTACTOE, "random") == TicTacToeSide.cross  # a symmetric game's one population


def test_a_name_both_populations_have_needs_the_side_and_an_unknown_one_is_refused():
    with pytest.raises(ValueError, match="random is a bot of runner and chaser: say which with --side"):
        agentSide(GAME, "random")
    assert agentSide(GAME, "random", "runner") == ToySide.runner
    with pytest.raises(ValueError, match="nobody: no checkpoint, and no bot of toy by that name"):
        agentSide(GAME, "nobody")

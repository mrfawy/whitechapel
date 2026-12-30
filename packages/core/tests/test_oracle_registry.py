"""The oracles (core/oracle_registry.py): a seat's perfect player, apart from the
scripted policies. The toy games' stand in: the chase's chaser has one and its
runner none, and tic-tac-toe's seats share one."""

import pytest

from thoth.core.oracle_registry import ORACLES, OracleRegistry
from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy
from thoth.core.testing.present import present
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy_side import ToySide


class Stand(ScriptedPolicy):
    def act(self, env, rng) -> int:
        return 0


class Other(Stand):
    pass


def test_a_seats_oracle_is_made_for_it_and_a_seat_without_one_has_none():
    chaser = present(ORACLES.oracle(ToySide.chaser))
    assert chaser.side == ToySide.chaser and ORACLES.nameFor(ToySide.chaser) == "stand-in"
    assert ORACLES.oracle(ToySide.runner) is None and ORACLES.nameFor(ToySide.runner) is None


def test_the_seats_of_a_symmetric_game_can_share_one_oracle():
    assert ORACLES.nameFor(TicTacToeSide.cross) == ORACLES.nameFor(TicTacToeSide.nought) == "minimax"


def test_a_seat_has_one_oracle_at_most():
    registry = OracleRegistry()
    registry.register(ToySide.runner, "first")(Stand)
    with pytest.raises(ValueError, match="runner has an oracle already: one oracle a seat"):
        registry.register(ToySide.runner, "second")(Other)


def test_an_oracle_is_no_scripted_policy_so_no_config_can_name_one():
    assert "stand-in" not in POLICIES.names(ToySide.chaser)
    with pytest.raises(ValueError, match="no chaser policy 'stand-in'"):
        POLICIES.make(ToySide.chaser, "stand-in")

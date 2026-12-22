"""The turn-based env's rewards (core/turn_based_env.py): the outcome, the
game's event rewards, and potential-based shaping that restarts where the game says."""

from typing import Any

import pytest

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.observation_keys import SHAPING
from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.count_game import CountGame
from whitechapel.core.testing.count_side import CountSide


def playToEnd(env: CountGame) -> tuple[dict[CountSide, list[dict]], dict[CountSide, float]]:
    """Each side's infos after each step, and its total reward, the game played to its end."""
    env.reset(seed=0)
    infos: dict[CountSide, list[dict]] = {side: [] for side in CountSide}
    totals = dict.fromkeys(CountSide, 0.0)
    while not all(env.terminations.values()):
        env.step(0)
        for side in CountSide:
            infos[side].append(dict(env.infos[side]))
            totals[side] += env.rewards[side]
    return infos, totals


def test_an_event_reward_is_paid_to_both_sides_and_named_in_their_infos():
    infos, _ = playToEnd(CountGame())
    assert [i.get("event_reward") for i in infos[CountSide.first]] == [None, 0.5, None, None]
    assert [i.get("event_reward") for i in infos[CountSide.second]] == [None, -0.5, None, None]
    assert infos[CountSide.first][-1]["outcome_reward"] == 1.0  # the outcome is added to, not replaced


def test_shaping_restarts_where_the_game_says_so_and_adds_up_per_stretch():
    # the first side decides at counts 0 and 2 (phi 0 and 0.2); its stretch ends at 2, so the jump from the first
    # stretch to the second pays nothing, and each stretch's shaping adds up to minus its first potential
    _, totals = playToEnd(CountGame())
    outcome, event = 1.0, 0.5
    assert totals[CountSide.first] == pytest.approx(outcome + event - 0.0 - 0.2)
    assert totals[CountSide.second] == pytest.approx(-outcome - event)


class DrawnCountGame(CountGame):
    """The same count, ending in a draw."""

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        return (EpisodeEnd(None), {}) if self.count == self.END else None


def test_a_draw_pays_neither_side_an_outcome():
    env = DrawnCountGame()
    env.reset(seed=0)
    for _ in steps(CountGame.END + 1):
        if all(env.terminations.values()):
            break
        env.step(0)
    assert env.infos[CountSide.first]["outcome_reward"] == env.infos[CountSide.second]["outcome_reward"] == 0.0


def test_a_potential_is_one_part_unless_the_game_splits_it():
    env = CountGame()
    env.reset(seed=0)
    env.step(0)
    env.step(0)
    assert env.potentialParts(CountSide.first) == {SHAPING: pytest.approx(env.potential(CountSide.first))}
    assert env.potentialParts(CountSide.first)[SHAPING] == pytest.approx(0.2)

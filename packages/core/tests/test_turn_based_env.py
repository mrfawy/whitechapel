"""The turn-based env's rewards (core/turn_based_env.py): the outcome, the
game's event rewards, and potential-based shaping that restarts where the game says."""

import pytest

from packages.core.tests.count_game import CountGame, CountSide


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

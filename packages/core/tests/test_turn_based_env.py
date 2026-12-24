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


def test_shaping_never_adds_to_a_game_it_totals_its_outcome_and_events():
    _, totals = playToEnd(CountGame())
    outcome, event = 1.0, 0.5
    assert totals[CountSide.first] == pytest.approx(outcome + event)
    assert totals[CountSide.second] == pytest.approx(-outcome - event)


class LongerCount(CountGame):
    """The count game to 6: the first side decides at 2 and 4 in its second stretch."""

    END = 6


def test_shaping_pays_each_step_at_once_and_the_stretchs_end_takes_it_back():
    # the first side's second stretch: phi 0.2 at its decision at 2, 0.4 at 4: +0.2 for the step between them;
    # at the game's end its potential returns to 0.2, where the stretch began: -0.2, so the stretch adds up to zero
    infos, totals = playToEnd(LongerCount())
    shaping = [i["shaping"] for i in infos[CountSide.first] if "shaping" in i]
    assert shaping == pytest.approx([0.0, 0.2, -0.2])
    assert totals[CountSide.first] == pytest.approx(1.0 + 0.5)


def test_the_jump_between_stretches_pays_nothing():
    # the first side decides at 0 (phi 0) in the first stretch, at 2 (phi 0.2) in the second: nothing is paid for it
    infos, _ = playToEnd(CountGame())
    assert all(i.get("shaping", 0.0) == 0.0 for i in infos[CountSide.first])


def test_a_game_has_the_seed_of_its_reset_or_the_next_of_the_envs_stream_the_last_seeded_reset_started():
    def seeds(env: CountGame) -> list[int]:
        env.reset(seed=3)
        drawn = [env.gameSeed()]
        for _ in range(3):
            env.reset()
            drawn.append(env.gameSeed())
        return drawn

    first = seeds(CountGame())
    assert first[0] == 3 and seeds(CountGame()) == first and len(set(first[1:])) == 3


def test_an_env_has_no_seed_before_its_first_game():
    with pytest.raises(RuntimeError, match="reset"):
        CountGame().gameSeed()

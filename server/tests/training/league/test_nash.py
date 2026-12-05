"""The Nash equilibrium of the meta-game (training/league/nash.py)."""

import numpy as np
import pytest

pytest.importorskip("tianshou")  # needs the train group

from tests.training.league.helpers import PENNIES_TABLE, ROCK_PAPER_SCISSORS
from training.league import nash


def test_nash_of_rock_paper_scissors_is_uniform_with_value_one_half():
    runnerMix, chaserMix, value = nash.solve(ROCK_PAPER_SCISSORS)
    assert runnerMix == pytest.approx([1 / 3] * 3)
    assert chaserMix == pytest.approx([1 / 3] * 3)
    assert value == pytest.approx(0.5)


def test_nash_of_matching_pennies_mixes_by_the_payoffs():
    runnerMix, chaserMix, value = nash.solve(PENNIES_TABLE)
    assert runnerMix == pytest.approx([0.4, 0.6])
    assert chaserMix == pytest.approx([0.3, 0.7])
    assert value == pytest.approx(0.48)


def test_nash_gives_a_dominated_row_and_column_no_weight():
    wins = [
        [0.8, 0.6],  # runner 0 beats runner 1 against every chaser
        [0.3, 0.2],
    ]  # chaser 1 beats chaser 0 against every runner
    runnerMix, chaserMix, value = nash.solve(wins)
    assert runnerMix == pytest.approx([1.0, 0.0])
    assert chaserMix == pytest.approx([0.0, 1.0])
    assert value == pytest.approx(0.6)


def test_nash_ignores_a_dominated_row_added_to_rock_paper_scissors():
    runnerMix, chaserMix, value = nash.solve(ROCK_PAPER_SCISSORS + [[0.4, 0.4, 0.4]])
    assert runnerMix == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0])
    assert chaserMix == pytest.approx([1 / 3] * 3)
    assert value == pytest.approx(0.5)


@pytest.mark.parametrize("seed, shape", [(0, (3, 5)), (1, (4, 2)), (2, (6, 6)), (3, (1, 4)), (4, (5, 1))])
def test_nash_mixes_are_distributions(seed, shape):
    wins = np.random.default_rng(seed).random(shape)
    runnerMix, chaserMix, value = nash.solve(wins)
    assert runnerMix.shape == (shape[0],) and chaserMix.shape == (shape[1],)
    assert (runnerMix >= 0).all() and (chaserMix >= 0).all()
    assert runnerMix.sum() == pytest.approx(1.0) and chaserMix.sum() == pytest.approx(1.0)
    assert 0.0 <= value <= 1.0


@pytest.mark.parametrize("seed, shape", [(10, (3, 5)), (11, (4, 4)), (12, (7, 3))])
def test_nash_value_is_the_saddle_point_of_both_mixes(seed, shape):
    """The runner's maximin equals the chaser's minimax (von Neumann): the runner's mix
    guarantees the value against every chaser player, the chaser's mix holds
    every runner to it, and the value is x · W · y."""
    wins = np.random.default_rng(seed).random(shape)
    runnerMix, chaserMix, value = nash.solve(wins)
    assert runnerMix @ wins @ chaserMix == pytest.approx(value, abs=1e-7)
    assert (runnerMix @ wins).min() == pytest.approx(value, abs=1e-7)  # the runner's guarantee
    assert (wins @ chaserMix).max() == pytest.approx(value, abs=1e-7)  # what the chaser concede


def test_nash_of_a_one_by_one_game():
    runnerMix, chaserMix, value = nash.solve([[0.7]])
    assert runnerMix == pytest.approx([1.0]) and chaserMix == pytest.approx([1.0])
    assert value == pytest.approx(0.7)


def test_nash_value_ignores_copies_of_a_row():
    _, _, value = nash.solve(PENNIES_TABLE)
    _, chaserMix, copied = nash.solve(PENNIES_TABLE + [PENNIES_TABLE[0], PENNIES_TABLE[0]])
    assert copied == pytest.approx(value)
    assert chaserMix == pytest.approx([0.3, 0.7])

"""The Nash equilibrium of the meta-game (training/league/nash.py)."""

import numpy as np
import pytest

pytest.importorskip("tianshou")  # needs the train group

from tests.rl.league.helpers import PENNIES_TABLE, ROCK_PAPER_SCISSORS
from training.league import nash


def test_nash_of_rock_paper_scissors_is_uniform_with_value_one_half():
    jackMix, policeMix, value = nash.solve(ROCK_PAPER_SCISSORS)
    assert jackMix == pytest.approx([1 / 3] * 3)
    assert policeMix == pytest.approx([1 / 3] * 3)
    assert value == pytest.approx(0.5)


def test_nash_of_matching_pennies_mixes_by_the_payoffs():
    jackMix, policeMix, value = nash.solve(PENNIES_TABLE)
    assert jackMix == pytest.approx([0.4, 0.6])
    assert policeMix == pytest.approx([0.3, 0.7])
    assert value == pytest.approx(0.48)


def test_nash_gives_a_dominated_row_and_column_no_weight():
    wins = [
        [0.8, 0.6],  # Jack 0 beats Jack 1 against every police player
        [0.3, 0.2],
    ]  # police 1 beats police 0 against every Jack
    jackMix, policeMix, value = nash.solve(wins)
    assert jackMix == pytest.approx([1.0, 0.0])
    assert policeMix == pytest.approx([0.0, 1.0])
    assert value == pytest.approx(0.6)


def test_nash_ignores_a_dominated_row_added_to_rock_paper_scissors():
    jackMix, policeMix, value = nash.solve(ROCK_PAPER_SCISSORS + [[0.4, 0.4, 0.4]])
    assert jackMix == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0])
    assert policeMix == pytest.approx([1 / 3] * 3)
    assert value == pytest.approx(0.5)


@pytest.mark.parametrize("seed, shape", [(0, (3, 5)), (1, (4, 2)), (2, (6, 6)), (3, (1, 4)), (4, (5, 1))])
def test_nash_mixes_are_distributions(seed, shape):
    wins = np.random.default_rng(seed).random(shape)
    jackMix, policeMix, value = nash.solve(wins)
    assert jackMix.shape == (shape[0],) and policeMix.shape == (shape[1],)
    assert (jackMix >= 0).all() and (policeMix >= 0).all()
    assert jackMix.sum() == pytest.approx(1.0) and policeMix.sum() == pytest.approx(1.0)
    assert 0.0 <= value <= 1.0


@pytest.mark.parametrize("seed, shape", [(10, (3, 5)), (11, (4, 4)), (12, (7, 3))])
def test_nash_value_is_the_saddle_point_of_both_mixes(seed, shape):
    """Jack's maximin equals the police's minimax (von Neumann): Jack's mix
    guarantees the value against every police player, the police's mix holds
    every Jack to it, and the value is x · W · y."""
    wins = np.random.default_rng(seed).random(shape)
    jackMix, policeMix, value = nash.solve(wins)
    assert jackMix @ wins @ policeMix == pytest.approx(value, abs=1e-7)
    assert (jackMix @ wins).min() == pytest.approx(value, abs=1e-7)  # Jack's guarantee
    assert (wins @ policeMix).max() == pytest.approx(value, abs=1e-7)  # what the police concede


def test_nash_of_a_one_by_one_game():
    jackMix, policeMix, value = nash.solve([[0.7]])
    assert jackMix == pytest.approx([1.0]) and policeMix == pytest.approx([1.0])
    assert value == pytest.approx(0.7)


def test_nash_value_ignores_copies_of_a_row():
    _, _, value = nash.solve(PENNIES_TABLE)
    _, policeMix, copied = nash.solve(PENNIES_TABLE + [PENNIES_TABLE[0], PENNIES_TABLE[0]])
    assert copied == pytest.approx(value)
    assert policeMix == pytest.approx([0.3, 0.7])

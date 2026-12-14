"""Win rates with their noise (train/estimate.py, train/win_record.py): one
"beyond noise", NOISE_Z standard errors, everywhere."""

import pytest

from whitechapel.train.estimate import NOISE_Z, Estimate
from whitechapel.train.win_record import WinRecord


def test_a_win_record_is_a_rate_with_its_binomial_variance():
    record = WinRecord(wins=6, games=10) + WinRecord(wins=2, games=10)
    assert record == WinRecord(8, 20) and record.rate == 0.4
    assert record.estimate().value == 0.4 and record.estimate().variance == pytest.approx(0.4 * 0.6 / 20)
    assert WinRecord(0, 0).rate == 0.0 and WinRecord(0, 0).estimate().variance == 0.0


def test_clearly_above_means_the_difference_exceeds_its_margin():
    a, b = Estimate(0.7, 0.01), Estimate(0.5, 0.01)
    assert a.minus(b).value == pytest.approx(0.2) and a.minus(b).variance == pytest.approx(0.02)
    assert a.minus(b).margin == pytest.approx(NOISE_Z * 0.02**0.5)
    assert not a.clearlyAbove(b)  # 0.2 < 2 * 0.141
    assert Estimate(0.9, 0.001).clearlyAbove(b)


def test_the_mean_of_independent_estimates_shrinks_their_variance():
    mean = Estimate.mean([Estimate(0.4, 0.04), Estimate(0.6, 0.04)])
    assert (mean.value, mean.variance) == (pytest.approx(0.5), pytest.approx(0.02))

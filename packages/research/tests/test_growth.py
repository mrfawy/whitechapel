"""A constraint that grows with the study's level (research/growth.py):
its start at level 0, times its growth for each level, never past its cap."""

import pytest

from thoth.research.growth import Growth


def test_a_growing_value_multiplies_by_its_growth_each_level_up_to_its_cap():
    budget = Growth(500_000, 1.5, 2_000_000)
    assert [budget.at(level) for level in range(6)] == [500_000, 750_000, 1_125_000, 1_687_500, 2_000_000, 2_000_000]


def test_a_growing_value_is_a_whole_number():
    assert Growth(10, 1.25, 100).at(1) == 12


def test_a_growing_value_written_wrong_is_refused():
    with pytest.raises(ValueError, match="never shrinks"):
        Growth(100, 0.9, 200)
    with pytest.raises(ValueError, match="cap, 50, is below its start, 100"):
        Growth(100, 1.5, 50)
    with pytest.raises(ValueError, match=r"a growing value is \{ start, growth, cap \}, not \{ start, growth \}"):
        Growth.of({"start": 100, "growth": 1.5})

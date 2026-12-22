"""The two stopping rules every evaluation game is played by (train/matches/):
the precision rule (one player's rate) and the paired rule (two players on the
same games)."""

import pytest

from whitechapel.train.matches.cell_records import CellRecords
from whitechapel.train.matches.difference import Difference
from whitechapel.train.matches.paired_rule import PairedRule
from whitechapel.train.matches.precision_rule import PrecisionRule
from whitechapel.train.win_record import WinRecord


def cells(*records: WinRecord) -> tuple[CellRecords, ...]:
    """Each player's records in one cell (one opponent, one seat)."""
    return tuple(CellRecords((r,)) for r in records)


def gamesToPrecision(rule: PrecisionRule, rate: float) -> int:
    """How many games a player of this win rate plays under the rule, its wins exact."""
    record = WinRecord(0, 0)
    while games := rule.more(record):
        played = record.games + games
        record = WinRecord(round(rate * played), played)
    return record.games


def test_the_precision_rule_plays_a_lopsided_pair_less_than_an_even_one():
    rule = PrecisionRule(batch=10, precision=0.22, cap=40)  # the league's cells
    assert [gamesToPrecision(rule, rate) for rate in (0.0, 0.1, 0.9, 1.0)] == [10, 10, 10, 10]
    assert [gamesToPrecision(rule, rate) for rate in (0.2, 0.5, 0.6, 0.8)] == [20, 20, 20, 20]
    support = PrecisionRule(batch=10, precision=0.13, cap=100)  # the league's pairs in the Nash mix
    assert [gamesToPrecision(support, rate) for rate in (0.5, 0.7, 0.8, 0.9)] == [60, 50, 40, 30]


def test_the_precision_rules_noise_stays_sound_when_every_game_is_won():
    rule = PrecisionRule(batch=5, precision=0.1, cap=100)
    assert WinRecord(5, 5).noise() > 0.1  # two standard errors would say 0 after one batch
    assert gamesToPrecision(rule, 1.0) == 20


def test_the_precision_rule_stops_at_its_cap_and_says_why():
    rule = PrecisionRule(batch=10, precision=0.01, cap=25)
    assert gamesToPrecision(rule, 0.5) == 25  # the last batch only up to the cap
    answer = rule.judged(cells(WinRecord(12, 25)))
    assert answer is not None and answer.stopped == "the cap"
    assert (answer.difference, answer.incumbent) == (Difference.level, None)  # alone, nothing to differ from
    precise = PrecisionRule(batch=10, precision=0.2, cap=25).judged(cells(WinRecord(10, 10)))
    assert precise is not None and precise.stopped == "precise enough"
    assert rule.judged(cells(WinRecord(0, 0))) is None  # nothing played, nothing said


def test_the_paired_rule_calls_a_difference_beyond_the_noise():
    rule = PairedRule(batch=40, margin=0.05, cap=400)
    better = rule.judged(cells(WinRecord(36, 40), WinRecord(12, 40)))
    worse = rule.judged(cells(WinRecord(12, 40), WinRecord(36, 40)))
    assert better is not None and better.difference == Difference.better
    assert worse is not None and worse.difference == Difference.worse
    assert rule.judged(cells(WinRecord(20, 40), WinRecord(21, 40))) is None  # play on
    assert rule.judged(cells(WinRecord(0, 0), WinRecord(0, 0))) is None


@pytest.mark.parametrize(("batch", "cap"), [(0, 10), (10, 0)])
def test_a_rule_plays_at_least_one_game_a_batch_and_in_all(batch, cap):
    with pytest.raises(ValueError):
        PrecisionRule(batch, 0.1, cap)
    with pytest.raises(ValueError):
        PairedRule(batch, 0.05, cap)


def test_each_rule_judges_its_own_number_of_players():
    with pytest.raises(ValueError):
        PrecisionRule(10, 0.1, 10).judged(cells(WinRecord(1, 2), WinRecord(1, 2)))
    with pytest.raises(ValueError):
        PairedRule().judged(cells(WinRecord(1, 2)))


def test_two_players_who_won_every_game_of_one_batch_are_not_yet_level():
    rule = PairedRule(batch=40, margin=0.05, cap=400)
    assert rule.judged(cells(WinRecord(40, 40), WinRecord(40, 40))) is None  # a gap of several points is still possible


def test_the_noise_is_counted_opponent_by_opponent():
    # a gap of 5.75 points over four opponents the players beat at very different rates: cell by cell the noise is
    # about 5.3 points, so the gap is beyond it; pooled into one rate it would read as 6.5 points, and play on
    candidate = CellRecords((WinRecord(98, 100), WinRecord(95, 100), WinRecord(60, 100), WinRecord(35, 100)))
    incumbent = CellRecords((WinRecord(95, 100), WinRecord(90, 100), WinRecord(52, 100), WinRecord(28, 100)))
    answer = PairedRule(batch=40, margin=0.05, cap=800).judged((candidate, incumbent))
    assert answer is not None and answer.difference == Difference.better and answer.noise < 0.055
    assert candidate.noise() < candidate.total.noise()


def test_one_cell_has_the_noise_of_its_own_rate():
    assert CellRecords((WinRecord(30, 50),)).noise() == WinRecord(30, 50).noise()

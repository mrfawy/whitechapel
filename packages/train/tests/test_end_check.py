"""A training run's end check (train/end_check.py): the start and the end network
on the same games against the training opponents and a fixed pool."""

from pathlib import Path

import pytest

from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.end_check import BETTER, LEVEL, WORSE, endCheck, rateAgainst, verdictOf
from whitechapel.train.opponent_pool import OpponentPool
from whitechapel.train.tally import Tally
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_result import TrainResult


def resultOf(start: str, last: str) -> TrainResult:
    """A finished run whose networks are bots: the check plays any policy spec."""
    curve = ((0, 0.2), (1000, 0.6), (2000, 0.5))
    return TrainResult("run-a", Path(last), Path(last), 0.6, 0.1, 0.3, 0.5, curve, start=Path(start))


CONFIG = TrainConfig(side=ToySide.runner, evalEpisodes=40, envs=1, init="seed.pt")


def test_a_rate_against_a_pool_weighs_each_members_rate_by_its_share():
    tallies = {"a": Tally(100, {"runner": 80}), "b": Tally(50, {"runner": 10})}
    rate, variance = rateAgainst(tallies, OpponentPool.of(["a", "b"], [3, 1]), "win", ToySide.runner)
    assert rate == pytest.approx(0.75 * 0.8 + 0.25 * 0.2)
    assert variance == pytest.approx(0.75**2 * 0.8 * 0.2 / 100 + 0.25**2 * 0.2 * 0.8 / 50)


def test_a_gain_counts_only_beyond_two_standard_errors():
    assert verdictOf(0.21, 0.01) == BETTER  # noise 0.2
    assert verdictOf(0.19, 0.01) == LEVEL
    assert verdictOf(-0.21, 0.01) == WORSE


def test_the_check_says_whether_the_end_network_got_better_and_against_whom_it_got_worse():
    pool = OpponentPool.of(["random", "greedy"], [3, 1])
    better = endCheck(GAME, CONFIG, pool, ["tracker"], resultOf(start="random", last="greedy"))
    lines = better.splitlines()
    assert lines[0] == "run run-a: runner against random 75%, greedy 25%, from seed.pt"
    assert lines[1] == (
        "training curve, 40 games an evaluation: 20% at the start, best 60% at 1000 decisions, "
        "last 50% at 2000 decisions"
    )
    assert lines[2].startswith("end check, 40 whole games per opponent")
    assert [line.split()[0] for line in lines[4:6]] == ["training", "tracker"]
    assert lines[-1] == (
        "verdict: better against its training opponents beyond noise; no fixed-pool opponent worse beyond noise"
    )
    worse = endCheck(GAME, CONFIG, pool, ["tracker"], resultOf(start="greedy", last="random"))
    assert worse.splitlines()[-1] == (
        "verdict: not better against its training opponents beyond noise; worse beyond noise against tracker"
    )


def test_the_check_needs_the_network_the_run_started_from():
    result = TrainResult("run-a", Path("a.pt"), Path("a.pt"), 0.5, 0.1, 0.3, 0.5)
    with pytest.raises(ValueError, match="no start.pt"):
        endCheck(GAME, CONFIG, OpponentPool.of(["random"]), [], result)

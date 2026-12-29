"""A benchmark version's mix (train/benchmark/active_mix.py): each population's
best member, the one of the highest worst match; each member weighted by a
softmax of its rating, at the benchmark's temperature; and the bar, the best's
own score against the mix it measures an agent against."""

import dataclasses
import math

import pytest

from thoth.core.testing.present import present
from thoth.train.benchmark.active_mix import ActiveMix
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.ratings import Ratings
from thoth.train.win_record import WinRecord
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

GAMES = 10
# a symmetric game's members, each pair's wins of 10 games: a beats b and c always but loses to d;
# d beats everyone, none by much; c never beats d
SYMMETRIC = Benchmark("tictactoe", {"cross": ("a", "b", "c", "d")}, games=GAMES)
WINS = {("a", "b"): 10, ("a", "c"): 10, ("a", "d"): 4, ("b", "c"): 5, ("b", "d"): 1, ("c", "d"): 0}
# a two-sided game whose best chaser, c1, catches every runner in every game
TWO_SIDED = Benchmark("toy", {"runner": ("r1", "r2"), "chaser": ("c1", "c2")}, games=GAMES)
RUNNER_WINS = {("r1", "c1"): 0, ("r2", "c1"): 0, ("r1", "c2"): 5, ("r2", "c2"): 10}


def cross(agent: str) -> Contestant:
    return Contestant("cross", agent)


@pytest.fixture
def symmetric(benchmarksInTmp):
    """The symmetric benchmark's store, its members' table played."""
    with BenchmarkStore(SYMMETRIC) as store:
        for (player, opponent), wins in WINS.items():
            store.addMatches(cross(player), [(cross(opponent), WinRecord(wins, GAMES))])
        yield store


@pytest.fixture
def twoSided(benchmarksInTmp):
    """The two-sided benchmark's store, its members' table played."""
    with BenchmarkStore(TWO_SIDED) as store:
        for (runner, chaser), wins in RUNNER_WINS.items():
            store.addMatches(Contestant("runner", runner), [(Contestant("chaser", chaser), WinRecord(wins, GAMES))])
        yield store


def solved(game, store: BenchmarkStore) -> ActiveMix:
    """The store's latest version with its mix solved from its table."""
    store.solve(store.latest().number, ActiveMix.of(game, store).ratedMixes())
    return ActiveMix.of(game, store)


def test_the_best_member_is_the_one_of_the_highest_worst_match_not_of_the_most_wins(symmetric):
    mix = ActiveMix.of(TICTACTOE, symmetric)
    assert mix.worstMatch(cross("a")) == pytest.approx(0.4) and mix.worstMatch(cross("d")) == pytest.approx(0.6)
    assert mix.best(TicTacToeSide.cross) == cross("d")  # a wins more of its games, but d is beaten by no one


def test_of_two_members_alike_in_their_worst_match_the_best_is_the_one_of_more_wins(twoSided):
    assert ActiveMix.of(GAME, twoSided).best(ToySide.runner) == Contestant("runner", "r2")


def test_the_mix_is_a_softmax_of_the_members_ratings(symmetric):
    # measurements of many games: each member's share of them in whole games is its softmax weight to 1e-5
    mix = ActiveMix.of(TICTACTOE, symmetric)
    weights = dataclasses.replace(mix, benchmark=dataclasses.replace(SYMMETRIC, games=100_000)).ratedMixes()["cross"]
    ratings = {agent: present(Ratings.of(TICTACTOE, symmetric).rating(cross(agent))).value for agent in weights}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
    for agent in ("a", "b", "c"):  # each member's share to d's: e to the power of their ratings' gap over 400
        assert weights[agent] / weights["d"] == pytest.approx(math.exp((ratings[agent] - ratings["d"]) / 400), rel=1e-2)


def test_a_members_weight_is_its_share_of_a_measurements_games_so_one_too_weak_for_a_game_is_no_opponent(symmetric):
    # a cold softmax: c, which never beats d, has a softmax share of 0.2% (b 0.3%), too little for one of 10 games
    mix = ActiveMix.of(TICTACTOE, symmetric)
    cold = dataclasses.replace(mix, benchmark=dataclasses.replace(SYMMETRIC, temperature=100.0))
    weights = cold.ratedMixes()["cross"]
    assert weights["c"] == 0.0
    assert all((weight * GAMES).is_integer() for weight in weights.values()) and sum(weights.values()) == 1.0
    opponents = dataclasses.replace(cold, mixes=cold.ratedMixes()).opponents(TicTacToeSide.cross)
    assert "c" not in {opponent.spec for opponent in opponents}


def test_a_higher_temperature_spreads_the_mix_towards_every_member_alike(symmetric):
    sharp = ActiveMix.of(TICTACTOE, symmetric)
    spread = dataclasses.replace(sharp, benchmark=dataclasses.replace(SYMMETRIC, temperature=4000.0))
    top = max(sharp.ratedMixes()["cross"].items(), key=lambda item: item[1])[0]
    assert spread.ratedMixes()["cross"][top] < sharp.ratedMixes()["cross"][top]
    assert max(spread.ratedMixes()["cross"].values()) - min(spread.ratedMixes()["cross"].values()) < 0.1


def test_the_bar_is_the_best_members_own_score_against_the_mix(symmetric):
    mix = solved(TICTACTOE, symmetric)
    rates = {"a": 0.6, "b": 0.9, "c": 1.0, "d": 0.5}  # d's, the best's, against each member and itself
    bar = sum(weight * rates[agent] for agent, weight in mix.weights(TicTacToeSide.cross).items())
    assert mix.bar(TicTacToeSide.cross) == pytest.approx(bar, abs=1e-3)
    assert mix.bar(TicTacToeSide.nought) == pytest.approx(bar, abs=1e-3)


def test_a_two_sided_games_mixes_weigh_each_side_by_its_ratings_on_one_scale(twoSided):
    mix = solved(GAME, twoSided)
    assert mix.weights(ToySide.chaser)["c1"] > mix.weights(ToySide.chaser)["c2"]  # c1 catches every runner
    assert mix.weights(ToySide.runner)["r2"] > mix.weights(ToySide.runner)["r1"]  # r2 escapes c2 more


def test_a_mix_kept_from_before_reads_its_bar_from_its_own_weights(symmetric):
    symmetric.solve(0, {"cross": {"a": 0.0, "b": 0.0, "c": 0.0, "d": 1.0}})  # one member alone: d
    assert ActiveMix.of(TICTACTOE, symmetric).bar(TicTacToeSide.cross) == pytest.approx(0.5)

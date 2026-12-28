"""A benchmark version's mix (train/benchmark/active_mix.py): each population's
best member, the one of the highest worst match; each member weighted by its
win rate against the rival population's best; and the bar, the best's own
score against the mix it measures an agent against."""

import pytest

from thoth.train.benchmark.active_mix import ActiveMix
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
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
    store.solve(store.latest().number, ActiveMix.of(game, store).hardnessMixes())
    return ActiveMix.of(game, store)


def test_the_best_member_is_the_one_of_the_highest_worst_match_not_of_the_most_wins(symmetric):
    mix = ActiveMix.of(TICTACTOE, symmetric)
    assert mix.worstMatch(cross("a")) == pytest.approx(0.4) and mix.worstMatch(cross("d")) == pytest.approx(0.6)
    assert mix.best(TicTacToeSide.cross) == cross("d")  # a wins more of its games, but d is beaten by no one


def test_of_two_members_alike_in_their_worst_match_the_best_is_the_one_of_more_wins(twoSided):
    assert ActiveMix.of(GAME, twoSided).best(ToySide.runner) == Contestant("runner", "r2")


def test_each_member_weighs_its_win_rate_against_the_best_and_one_it_never_beats_nothing(symmetric):
    assert ActiveMix.of(TICTACTOE, symmetric).hardnessMixes() == {"cross": {"a": 0.4, "b": 0.1, "c": 0.0, "d": 0.5}}


def test_the_bar_is_the_best_members_own_score_against_the_mix(symmetric):
    bar = 0.4 * 0.6 + 0.1 * 0.9 + 0.0 * 1.0 + 0.5 * 0.5  # d's rates against a, b, c and itself, by their weights
    mix = solved(TICTACTOE, symmetric)
    assert mix.bar(TicTacToeSide.cross) == pytest.approx(bar) and mix.bar(TicTacToeSide.nought) == pytest.approx(bar)


def test_a_population_that_never_beats_the_rivals_best_is_measured_as_its_own_best_alone(twoSided):
    mix = solved(GAME, twoSided)
    assert mix.weights(ToySide.runner) == {"r1": 0.0, "r2": 1.0}
    assert mix.weights(ToySide.chaser) == {"c1": 1.0, "c2": 0.0}  # their rates against r2: always, never
    assert mix.bar(ToySide.chaser) == pytest.approx(1.0) and mix.bar(ToySide.runner) == pytest.approx(0.0)


def test_a_mix_kept_from_before_reads_its_bar_from_its_own_weights(symmetric):
    symmetric.solve(0, {"cross": {"a": 0.0, "b": 0.0, "c": 0.0, "d": 1.0}})  # one member alone: d
    assert ActiveMix.of(TICTACTOE, symmetric).bar(TicTacToeSide.cross) == pytest.approx(0.5)

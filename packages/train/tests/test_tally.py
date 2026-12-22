"""Finished games counted (train/tally.py): a match's result and a training run's evaluation."""

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.metrics import WIN
from whitechapel.toy.toy_game import CATCH
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.tally import Tally


def test_a_tally_counts_games_wins_by_side_and_the_games_own_metrics():
    tally = Tally()
    tally.add(EpisodeEnd(ToySide.runner))
    tally.add(EpisodeEnd(ToySide.chaser, frozenset({CATCH})))
    assert (tally.games, tally.wins, tally.hits) == (2, {"runner": 1, "chaser": 1}, {CATCH: 1})
    assert tally.winsOf(ToySide.runner) == tally.winsOf(ToySide.chaser) == 1


def test_a_tallys_rates_are_a_sides_wins_or_the_share_of_games_that_met_a_metric():
    tally = Tally(games=4, wins={"runner": 1, "chaser": 3}, hits={CATCH: 2})
    assert tally.rate(WIN, ToySide.runner) == 0.25 and tally.rate(WIN, ToySide.chaser) == 0.75
    assert tally.rate(CATCH, ToySide.chaser) == tally.rate(CATCH, ToySide.runner) == 0.5  # either side's view
    assert Tally().rate(WIN, ToySide.runner) == 0.0 and Tally().winsOf(ToySide.chaser) == 0  # before any game


def test_tallies_add_up_as_the_test_envs_are_summed():
    one = Tally(games=2, wins={"runner": 2})
    other = Tally(games=3, wins={"chaser": 3}, hits={CATCH: 1})
    total = sum([one, other], Tally())
    assert total == Tally(games=5, wins={"runner": 2, "chaser": 3}, hits={CATCH: 1})
    assert (one.games, other.games) == (2, 3)  # the parts unchanged


def test_a_draw_counts_half_a_win_for_each_side():
    tally = Tally()
    tally.add(EpisodeEnd(ToySide.runner))
    tally.add(EpisodeEnd(None))
    assert (tally.games, tally.draws) == (2, 1)
    assert tally.winsOf(ToySide.runner) == 1.5 and tally.winsOf(ToySide.chaser) == 0.5
    assert tally.rate(WIN, ToySide.runner) == 0.75

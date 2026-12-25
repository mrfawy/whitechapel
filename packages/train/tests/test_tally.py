"""Finished games counted (train/tally.py): a match's result and a training run's evaluation."""

from thoth.core.episode_end import EpisodeEnd
from thoth.core.metrics import WIN
from thoth.train.tally import Tally
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy_game import CATCH
from toychase.toy_side import ToySide

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought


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


def test_a_draw_is_counted_apart_and_as_half_a_win_for_either_side():
    tally = Tally()
    for end in (EpisodeEnd(None), EpisodeEnd(CROSS), EpisodeEnd(None), EpisodeEnd(NOUGHT)):
        tally.add(end)
    assert (tally.games, tally.wins, tally.draws) == (4, {"cross": 1, "nought": 1}, 2)
    assert tally.rate(WIN, CROSS) == tally.rate(WIN, NOUGHT) == 0.5 and tally.record(WIN, CROSS).wins == 2
    assert (tally + tally).draws == 4


def test_a_tally_from_the_other_seat_counts_the_seats_wins_as_the_sides():
    tally = Tally(games=5, wins={"cross": 1, "nought": 3}, draws=1)
    seen = tally.seenFrom(NOUGHT, CROSS)  # cross's player played nought
    assert seen == Tally(games=5, wins={"cross": 3, "nought": 1}, draws=1)
    assert tally.seenFrom(CROSS, CROSS) == tally

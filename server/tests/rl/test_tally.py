"""Finished games counted (training/tally.py): a match's result and a training run's evaluation."""

from core.episode_end import EpisodeEnd
from core.metrics import WIN
from rl.side import Side
from rl.whitechapel_game import ARREST
from training.tally import Tally


def test_a_tally_counts_games_wins_by_side_and_the_games_own_metrics():
    tally = Tally()
    tally.add(EpisodeEnd(Side.jack))
    tally.add(EpisodeEnd(Side.police, frozenset({ARREST})))
    assert (tally.games, tally.wins, tally.hits) == (2, {"jack": 1, "police": 1}, {ARREST: 1})
    assert tally.winsOf(Side.jack) == tally.winsOf(Side.police) == 1


def test_a_tallys_rates_are_a_sides_wins_or_the_share_of_games_that_met_a_metric():
    tally = Tally(games=4, wins={"jack": 1, "police": 3}, hits={ARREST: 2})
    assert tally.rate(WIN, Side.jack) == 0.25 and tally.rate(WIN, Side.police) == 0.75
    assert tally.rate(ARREST, Side.police) == tally.rate(ARREST, Side.jack) == 0.5  # either side's view
    assert Tally().rate(WIN, Side.jack) == 0.0 and Tally().winsOf(Side.police) == 0  # before any game


def test_tallies_add_up_as_the_test_envs_are_summed():
    one = Tally(games=2, wins={"jack": 2})
    other = Tally(games=3, wins={"police": 3}, hits={ARREST: 1})
    total = sum([one, other], Tally())
    assert total == Tally(games=5, wins={"jack": 2, "police": 3}, hits={ARREST: 1})
    assert (one.games, other.games) == (2, 3)  # the parts unchanged

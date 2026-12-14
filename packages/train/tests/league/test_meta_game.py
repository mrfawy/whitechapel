"""The meta-game: the table of match results, its equilibrium and Nash-averaged ratings (meta_game.py)."""

import numpy as np
import pytest

from packages.train.tests.league.helpers import PENNIES_TABLE, matchesOf, metaGameOf, transientPlayers
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.league import nash
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import MIN_WEIGHT, inMix
from whitechapel.train.league.models import Match


def test_meta_game_aggregates_every_match_of_a_pair():
    runners, chasers = transientPlayers(ToySide.runner, 1, 1), transientPlayers(ToySide.chaser, 2, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=7, metricHits=0, seed=1),
        Match(firstId=1, secondId=10, games=4, firstWins=0, metricHits=4, seed=2),
        Match(firstId=1, secondId=11, games=5, firstWins=5, metricHits=0, seed=3),
    ]
    table = MetaGame.of(runners, chasers, played)
    assert table.rows == runners and table.columns == chasers
    assert table.wins == pytest.approx(np.array([[7 / 14, 1.0]]))


def test_a_new_best_response_gains_what_it_wins_beyond_its_sides_mix():
    a, b, new = transientPlayers(ToySide.runner, 3, 1)
    x, y, chaser = transientPlayers(ToySide.chaser, 3, 10)
    wins = [
        [0.6, 0.2, 0.1],  # a
        [0.3, 0.5, 0.3],  # b
        [0.8, 0.6, 0.5],
    ]  # new: 0.7 against the chaser mix
    table = MetaGame.of([a, b, new], [x, y, chaser], matchesOf([a, b, new], [x, y, chaser], wins))
    mix = {a.id: 0.5, b.id: 0.5, new.id: 0.0, x.id: 0.5, y.id: 0.5, chaser.id: 0.0}
    # the runner's mix wins 0.4 against the chaser mix: the new runner gains 0.7 - 0.4
    assert table.gain(new, mix) == pytest.approx(0.3)
    # the new chaser holds the runner's mix to 0.2 (win 0.8); the chaser mix wins 0.6
    assert table.gain(chaser, mix) == pytest.approx(0.2)
    assert table.gain(a, mix) == pytest.approx(0.0)  # a member of the mix gains nothing on it


def test_meta_game_ignores_matches_of_players_outside_it():
    runners, chasers = transientPlayers(ToySide.runner, 1, 1), transientPlayers(ToySide.chaser, 1, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1),
        Match(firstId=1, secondId=99, games=10, firstWins=10, metricHits=0, seed=2),
    ]  # a retired player
    assert MetaGame.of(runners, chasers, played).wins.tolist() == [[0.3]]


def test_meta_game_needs_every_pair_to_have_played():
    runners, chasers = transientPlayers(ToySide.runner, 2, 1), transientPlayers(ToySide.chaser, 1, 10)
    played = [Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1)]
    with pytest.raises(ValueError, match="runner-1 and chaser-0 haven't played"):
        MetaGame.of(runners, chasers, played)


def test_meta_game_solve_gives_nash_averaging_ratings_by_player_id():
    wins = PENNIES_TABLE + [[0.1, 0.1]]  # a third, weak runner
    table = metaGameOf(wins)
    equilibrium = table.solve()
    runnerMix, chaserMix, value = nash.solve(table.wins)
    assert equilibrium.value == pytest.approx(value) == pytest.approx(0.48)
    assert equilibrium.weights[ToySide.runner] == pytest.approx({1: 0.4, 2: 0.6, 3: 0.0})
    assert equilibrium.weights[ToySide.chaser] == pytest.approx({100: 0.3, 101: 0.7})
    # the runner's rating: its win rate against the chaser mix; the chaser's: theirs against the runner's mix
    assert list(equilibrium.ratings[ToySide.runner].values()) == pytest.approx(list(table.wins @ chaserMix))
    assert list(equilibrium.ratings[ToySide.chaser].values()) == pytest.approx(list(1.0 - runnerMix @ table.wins))
    assert equilibrium.ratings[ToySide.runner] == pytest.approx({1: 0.48, 2: 0.48, 3: 0.1})
    assert equilibrium.ratings[ToySide.chaser] == pytest.approx({100: 0.52, 101: 0.52})


def test_meta_game_ratings_ignore_copies_of_a_weak_player():
    """Nash averaging, unlike Elo: beating a weak player, or copies of it, earns nothing."""
    before = metaGameOf(PENNIES_TABLE + [[0.1, 0.1]]).solve()
    after = metaGameOf(PENNIES_TABLE + [[0.1, 0.1], [0.1, 0.1], [0.1, 0.1]]).solve()  # two copies of runner 3
    assert after.value == pytest.approx(before.value)
    for side in ToySide:
        for id, rating in before.ratings[side].items():
            assert after.ratings[side][id] == pytest.approx(rating)
            assert after.weights[side][id] == pytest.approx(before.weights[side][id])
    assert after.weights[ToySide.runner][4] == pytest.approx(0.0) and after.weights[ToySide.runner][5] == pytest.approx(
        0.0
    )


def test_meta_game_ratings_ignore_copies_of_a_weak_chaser_player():
    before = metaGameOf([[0.9, 0.3, 0.95], [0.2, 0.6, 0.9]]).solve()  # chaser 102 loses to everyone
    after = metaGameOf([[0.9, 0.3, 0.95, 0.95], [0.2, 0.6, 0.9, 0.9]]).solve()
    for side in ToySide:
        for id, rating in before.ratings[side].items():
            assert after.ratings[side][id] == pytest.approx(rating)
    assert after.weights[ToySide.chaser][103] == pytest.approx(0.0)


def test_meta_game_win_rate_is_the_players_own_share_on_either_side():
    table = metaGameOf(PENNIES_TABLE)
    [greedyRunner, randomRunner], [randomChaser, greedyChaser] = table.rows, table.columns
    assert table.winRate(greedyRunner, randomChaser) == pytest.approx(0.9)
    assert table.winRate(randomRunner, greedyChaser) == pytest.approx(0.6)
    assert table.winRate(randomChaser, greedyRunner) == pytest.approx(0.1)  # the chaser's share: 1 - the runner's
    assert table.winRate(greedyChaser, greedyRunner) == pytest.approx(0.7)
    assert table.winRate(greedyChaser, randomRunner) == pytest.approx(0.4)


def test_meta_game_worst_case_is_the_lowest_win_rate_against_any_opponent():
    table = metaGameOf(PENNIES_TABLE)
    [greedyRunner, randomRunner], [randomChaser, greedyChaser] = table.rows, table.columns
    assert table.worstCase(greedyRunner) == pytest.approx(0.3)  # against the greedy chaser
    assert table.worstCase(randomRunner) == pytest.approx(0.2)  # against the random chaser
    assert table.worstCase(randomChaser) == pytest.approx(0.1)  # against the greedy runner
    assert table.worstCase(greedyChaser) == pytest.approx(0.4)  # against the random runner


def test_a_weight_at_or_below_min_weight_is_outside_the_mix_everywhere():
    assert not inMix(MIN_WEIGHT) and inMix(2 * MIN_WEIGHT)
    (a,) = transientPlayers(ToySide.runner, 1, 1)
    x, y = transientPlayers(ToySide.chaser, 2, 10)
    table = MetaGame.of([a], [x, y], matchesOf([a], [x, y], [[1.0, 0.0]]))
    # a solver's 1e-9 on y leaves it out, as pruning and the mixes leave it out
    assert table.payoff(a, {x.id: 1.0, y.id: 1e-9}) == pytest.approx(1.0)

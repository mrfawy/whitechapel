"""The meta-game: the table of match results, its equilibrium and Nash-averaged ratings (meta_game.py)."""

import numpy as np
import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.side import Side
from tests.rl.league.helpers import PENNIES_TABLE, matchesOf, metaGameOf, transientPlayers
from training.league import nash
from training.league.meta_game import MetaGame
from training.league.models import Match


def test_meta_game_aggregates_every_match_of_a_pair():
    jacks, police = transientPlayers(Side.jack, 1, 1), transientPlayers(Side.police, 2, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=7, metricHits=0, seed=1),
        Match(firstId=1, secondId=10, games=4, firstWins=0, metricHits=4, seed=2),
        Match(firstId=1, secondId=11, games=5, firstWins=5, metricHits=0, seed=3),
    ]
    table = MetaGame.of(jacks, police, played)
    assert table.rows == jacks and table.columns == police
    assert table.wins == pytest.approx(np.array([[7 / 14, 1.0]]))


def test_a_new_best_response_gains_what_it_wins_beyond_its_sides_mix():
    a, b, new = transientPlayers(Side.jack, 3, 1)
    x, y, cop = transientPlayers(Side.police, 3, 10)
    wins = [
        [0.6, 0.2, 0.1],  # a
        [0.3, 0.5, 0.3],  # b
        [0.8, 0.6, 0.5],
    ]  # new: 0.7 against the police mix
    table = MetaGame.of([a, b, new], [x, y, cop], matchesOf([a, b, new], [x, y, cop], wins))
    mix = {a.id: 0.5, b.id: 0.5, new.id: 0.0, x.id: 0.5, y.id: 0.5, cop.id: 0.0}
    # Jack's mix wins 0.4 against the police mix: the new Jack gains 0.7 - 0.4
    assert table.gain(new, mix) == pytest.approx(0.3)
    # the new police hold Jack's mix to 0.2 (win 0.8); the police mix wins 0.6
    assert table.gain(cop, mix) == pytest.approx(0.2)
    assert table.gain(a, mix) == pytest.approx(0.0)  # a member of the mix gains nothing on it


def test_meta_game_ignores_matches_of_players_outside_it():
    jacks, police = transientPlayers(Side.jack, 1, 1), transientPlayers(Side.police, 1, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1),
        Match(firstId=1, secondId=99, games=10, firstWins=10, metricHits=0, seed=2),
    ]  # a retired player
    assert MetaGame.of(jacks, police, played).wins.tolist() == [[0.3]]


def test_meta_game_needs_every_pair_to_have_played():
    jacks, police = transientPlayers(Side.jack, 2, 1), transientPlayers(Side.police, 1, 10)
    played = [Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1)]
    with pytest.raises(ValueError, match="jack-1 and police-0 haven't played"):
        MetaGame.of(jacks, police, played)


def test_meta_game_solve_gives_nash_averaging_ratings_by_player_id():
    wins = PENNIES_TABLE + [[0.1, 0.1]]  # a third, weak Jack
    table = metaGameOf(wins)
    equilibrium = table.solve()
    jackMix, policeMix, value = nash.solve(table.wins)
    assert equilibrium.value == pytest.approx(value) == pytest.approx(0.48)
    assert equilibrium.weights[Side.jack] == pytest.approx({1: 0.4, 2: 0.6, 3: 0.0})
    assert equilibrium.weights[Side.police] == pytest.approx({100: 0.3, 101: 0.7})
    # Jack's rating: his win rate against the police mix; the police's: theirs against Jack's mix
    assert list(equilibrium.ratings[Side.jack].values()) == pytest.approx(list(table.wins @ policeMix))
    assert list(equilibrium.ratings[Side.police].values()) == pytest.approx(list(1.0 - jackMix @ table.wins))
    assert equilibrium.ratings[Side.jack] == pytest.approx({1: 0.48, 2: 0.48, 3: 0.1})
    assert equilibrium.ratings[Side.police] == pytest.approx({100: 0.52, 101: 0.52})


def test_meta_game_ratings_ignore_copies_of_a_weak_player():
    """Nash averaging, unlike Elo: beating a weak player, or copies of it, earns nothing."""
    before = metaGameOf(PENNIES_TABLE + [[0.1, 0.1]]).solve()
    after = metaGameOf(PENNIES_TABLE + [[0.1, 0.1], [0.1, 0.1], [0.1, 0.1]]).solve()  # two copies of Jack 3
    assert after.value == pytest.approx(before.value)
    for side in Side:
        for id, rating in before.ratings[side].items():
            assert after.ratings[side][id] == pytest.approx(rating)
            assert after.weights[side][id] == pytest.approx(before.weights[side][id])
    assert after.weights[Side.jack][4] == pytest.approx(0.0) and after.weights[Side.jack][5] == pytest.approx(0.0)


def test_meta_game_ratings_ignore_copies_of_a_weak_police_player():
    before = metaGameOf([[0.9, 0.3, 0.95], [0.2, 0.6, 0.9]]).solve()  # police 102 loses to everyone
    after = metaGameOf([[0.9, 0.3, 0.95, 0.95], [0.2, 0.6, 0.9, 0.9]]).solve()
    for side in Side:
        for id, rating in before.ratings[side].items():
            assert after.ratings[side][id] == pytest.approx(rating)
    assert after.weights[Side.police][103] == pytest.approx(0.0)


def test_meta_game_win_rate_is_the_players_own_share_on_either_side():
    table = metaGameOf(PENNIES_TABLE)
    [evasive, wander], [randomPolice, heuristicPolice] = table.rows, table.columns
    assert table.winRate(evasive, randomPolice) == pytest.approx(0.9)
    assert table.winRate(wander, heuristicPolice) == pytest.approx(0.6)
    assert table.winRate(randomPolice, evasive) == pytest.approx(0.1)  # the police's share: 1 - Jack's
    assert table.winRate(heuristicPolice, evasive) == pytest.approx(0.7)
    assert table.winRate(heuristicPolice, wander) == pytest.approx(0.4)


def test_meta_game_worst_case_is_the_lowest_win_rate_against_any_opponent():
    table = metaGameOf(PENNIES_TABLE)
    [evasive, wander], [randomPolice, heuristicPolice] = table.rows, table.columns
    assert table.worstCase(evasive) == pytest.approx(0.3)  # against the heuristic police
    assert table.worstCase(wander) == pytest.approx(0.2)  # against the random police
    assert table.worstCase(randomPolice) == pytest.approx(0.1)  # against evasive
    assert table.worstCase(heuristicPolice) == pytest.approx(0.4)  # against wander

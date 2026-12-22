"""The meta-game: the table of match results, its equilibrium and Nash-averaged ratings (meta_game.py)."""

import numpy as np
import pytest

from packages.train.tests.league.helpers import (
    PENNIES_TABLE,
    ROCK_PAPER_SCISSORS,
    matchesOf,
    metaGameOf,
    transientPlayers,
)
from whitechapel.toy.toy import CHASERS, PLAYERS, RUNNERS
from whitechapel.train import nash
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import MIN_WEIGHT, inMix
from whitechapel.train.league.models import Match, Player, PlayerKind


def test_meta_game_aggregates_every_match_of_a_pair():
    runners, chasers = transientPlayers(RUNNERS, 1, 1), transientPlayers(CHASERS, 2, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=7, metricHits=0, seed=1),
        Match(firstId=1, secondId=10, games=4, firstWins=0, metricHits=4, seed=2),
        Match(firstId=1, secondId=11, games=5, firstWins=5, metricHits=0, seed=3),
    ]
    table = MetaGame.of(runners, chasers, played)
    assert table.rows == runners and table.columns == chasers
    assert table.wins == pytest.approx(np.array([[7 / 14, 1.0]]))


def test_a_new_best_response_gains_what_it_wins_beyond_its_populations_mix():
    a, b, new = transientPlayers(RUNNERS, 3, 1)
    x, y, chaser = transientPlayers(CHASERS, 3, 10)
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
    runners, chasers = transientPlayers(RUNNERS, 1, 1), transientPlayers(CHASERS, 1, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1),
        Match(firstId=1, secondId=99, games=10, firstWins=10, metricHits=0, seed=2),
    ]  # a retired player
    assert MetaGame.of(runners, chasers, played).wins.tolist() == [[0.3]]


def test_meta_game_needs_every_pair_to_have_played():
    runners, chasers = transientPlayers(RUNNERS, 2, 1), transientPlayers(CHASERS, 1, 10)
    played = [Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1)]
    with pytest.raises(ValueError, match="player.runner-1 and player.chaser-0 haven't played"):
        MetaGame.of(runners, chasers, played)


def test_meta_game_solve_gives_nash_averaging_ratings_by_player_id():
    wins = PENNIES_TABLE + [[0.1, 0.1]]  # a third, weak runner
    table = metaGameOf(wins)
    equilibrium = table.solve()
    runnerMix, chaserMix, value = nash.solve(table.wins)
    assert equilibrium.value == pytest.approx(value) == pytest.approx(0.48)
    assert equilibrium.of(RUNNERS).weights == pytest.approx({1: 0.4, 2: 0.6, 3: 0.0})
    assert equilibrium.of(CHASERS).weights == pytest.approx({100: 0.3, 101: 0.7})
    # the runner's rating: its win rate against the chaser mix; the chaser's: theirs against the runner's mix
    assert list(equilibrium.of(RUNNERS).ratings.values()) == pytest.approx(list(table.wins @ chaserMix))
    assert list(equilibrium.of(CHASERS).ratings.values()) == pytest.approx(list(1.0 - runnerMix @ table.wins))
    assert equilibrium.of(RUNNERS).ratings == pytest.approx({1: 0.48, 2: 0.48, 3: 0.1})
    assert equilibrium.of(CHASERS).ratings == pytest.approx({100: 0.52, 101: 0.52})


def test_meta_game_ratings_ignore_copies_of_a_weak_player():
    """Nash averaging, unlike Elo: beating a weak player, or copies of it, earns nothing."""
    before = metaGameOf(PENNIES_TABLE + [[0.1, 0.1]]).solve()
    after = metaGameOf(PENNIES_TABLE + [[0.1, 0.1], [0.1, 0.1], [0.1, 0.1]]).solve()  # two copies of runner 3
    assert after.value == pytest.approx(before.value)
    for players in (RUNNERS, CHASERS):
        for id, rating in before.of(players).ratings.items():
            assert after.of(players).ratings[id] == pytest.approx(rating)
            assert after.of(players).weights[id] == pytest.approx(before.of(players).weights[id])
    assert after.of(RUNNERS).weights[4] == pytest.approx(0.0) and after.of(RUNNERS).weights[5] == pytest.approx(0.0)


def test_meta_game_ratings_ignore_copies_of_a_weak_chaser_player():
    before = metaGameOf([[0.9, 0.3, 0.95], [0.2, 0.6, 0.9]]).solve()  # chaser 102 loses to everyone
    after = metaGameOf([[0.9, 0.3, 0.95, 0.95], [0.2, 0.6, 0.9, 0.9]]).solve()
    for players in (RUNNERS, CHASERS):
        for id, rating in before.of(players).ratings.items():
            assert after.of(players).ratings[id] == pytest.approx(rating)
    assert after.of(CHASERS).weights[103] == pytest.approx(0.0)


def test_meta_game_win_rate_is_the_players_own_share_from_either_seat():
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
    (a,) = transientPlayers(RUNNERS, 1, 1)
    x, y = transientPlayers(CHASERS, 2, 10)
    table = MetaGame.of([a], [x, y], matchesOf([a], [x, y], [[1.0, 0.0]]))
    # a solver's 1e-9 on y leaves it out, as pruning and the mixes leave it out
    assert table.payoff(a, {x.id: 1.0, y.id: 1e-9}) == pytest.approx(1.0)


def test_a_symmetric_meta_game_is_square_with_one_half_on_its_diagonal_and_one_mix():
    players = transientPlayers(PLAYERS, 3, firstId=1)  # rock, paper, scissors: one population
    played = [m for m in matchesOf(players, players, ROCK_PAPER_SCISSORS) if m.firstId != m.secondId]
    table = MetaGame.of(players, players, played)
    assert table.symmetric and table.wins == pytest.approx(np.array(ROCK_PAPER_SCISSORS))
    equilibrium = table.solve()
    assert list(equilibrium.weights) == list(equilibrium.ratings) == [PLAYERS.name]
    assert equilibrium.of(PLAYERS).weights == pytest.approx({1: 1 / 3, 2: 1 / 3, 3: 1 / 3})
    assert equilibrium.of(PLAYERS).ratings == pytest.approx({1: 0.5, 2: 0.5, 3: 0.5})
    assert equilibrium.value == pytest.approx(0.5)
    assert table.worstCase(players[0]) == pytest.approx(0.0)  # against scissors' counter, never itself


def test_a_symmetric_meta_game_adds_up_both_seats_of_a_pair():
    a, b = transientPlayers(PLAYERS, 2, firstId=1)
    played = [
        Match(firstId=a.id, secondId=b.id, games=10, firstWins=8, metricHits=0, seed=1),  # a first: 80%
        Match(firstId=b.id, secondId=a.id, games=10, firstWins=6, metricHits=0, seed=1),  # b first: a 40%
    ]
    table = MetaGame.of([a, b], [a, b], played)
    assert table.winRate(a, b) == pytest.approx(0.6) and table.winRate(b, a) == pytest.approx(0.4)
    assert table.wins == pytest.approx(np.array([[0.5, 0.6], [0.4, 0.5]]))


def test_a_symmetric_tables_lone_player_has_a_worst_case_of_one_half():
    lone = Player(id=1, population="player", kind=PlayerKind.bot, name="random")
    table = MetaGame.of([lone], [lone], [])
    assert table.worstCase(lone) == 0.5 and table.wins.tolist() == [[0.5]]

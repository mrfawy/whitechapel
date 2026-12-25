"""Who plays which seat (core/seats.py): a two-sided game's players their side,
a symmetric game's either seat, as one population."""

from collections import Counter

from thoth.core.seats import learnerSeat, playsAs, populationOf, populations, rivalOf, seatsOf
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought


def test_a_two_sided_games_player_plays_its_side_against_the_other_sides_population():
    assert seatsOf(GAME, ToySide.chaser) == (ToySide.chaser,)
    assert all(learnerSeat(GAME, ToySide.chaser, seed) == ToySide.chaser for seed in range(20))
    assert populations(GAME) == (ToySide.runner, ToySide.chaser) and rivalOf(GAME, ToySide.runner) == ToySide.chaser
    assert playsAs(GAME, "chaser", ToySide.chaser) and not playsAs(GAME, "runner", ToySide.chaser)
    assert populationOf(GAME, ToySide.chaser) == ToySide.chaser


def test_a_symmetric_games_player_plays_either_seat_against_its_own_population():
    assert seatsOf(TICTACTOE, CROSS) == (CROSS, NOUGHT)
    assert populations(TICTACTOE) == (CROSS,) and rivalOf(TICTACTOE, CROSS) == CROSS
    assert playsAs(TICTACTOE, "cross", NOUGHT) and playsAs(TICTACTOE, "nought", CROSS)
    assert not playsAs(TICTACTOE, "runner", CROSS)
    assert populationOf(TICTACTOE, NOUGHT) == CROSS == populationOf(TICTACTOE, CROSS)


def test_a_learners_seat_is_drawn_evenly_from_each_games_seed():
    seats = Counter(learnerSeat(TICTACTOE, CROSS, seed) for seed in range(400))
    assert 160 <= seats[CROSS] <= 240 and seats[CROSS] + seats[NOUGHT] == 400
    assert [learnerSeat(TICTACTOE, CROSS, seed) for seed in range(10)] == [
        learnerSeat(TICTACTOE, CROSS, seed) for seed in range(10)
    ]  # the game's seed decides it

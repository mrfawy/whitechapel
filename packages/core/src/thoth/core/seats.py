"""Who plays which seat. In a two-sided game each player plays its side, and
each side trains a population of its own against the other's. In a symmetric
game (`Game.symmetric`) the seats are alike: one player plays either seat, so
a run trains one player for both, and a league one population against itself.
Every place that pairs players with seats asks here, so a two-sided game is
never touched by the symmetric case."""

import numpy as np

from thoth.core.game import Game
from thoth.core.side import Side

SEAT_STREAM = 2  # a learner's seat in a game: its own random stream of the game's seed


def seatsOf(game: Game, side: Side) -> tuple[Side, ...]:
    """The seats a player of `side` plays: its side, or in a symmetric game every seat."""
    return tuple(game.sides) if game.symmetric else (side,)


def learnerSeat(game: Game, side: Side, seed: int) -> Side:
    """The seat a learner of `side` takes in the game of `seed`: its side, or in
    a symmetric game either seat, drawn evenly from the game's seed (a stream
    of its own, so the game's other draws stay as they are)."""
    seats = seatsOf(game, side)
    if len(seats) == 1:
        return side
    return seats[int(np.random.default_rng([seed, SEAT_STREAM]).integers(len(seats)))]


def populations(game: Game) -> tuple[Side, ...]:
    """The sides that keep a population of players: both, or in a symmetric
    game one, its first seat, whose players play either seat."""
    return game.sides[:1] if game.symmetric else tuple(game.sides)


def populationOf(game: Game, side: Side) -> Side:
    """The population a player of `side` belongs to: its side's, or in a
    symmetric game the one population, its first seat's."""
    return game.sides[0] if game.symmetric else side


def rivalOf(game: Game, side: Side) -> Side:
    """The population a side's players play against: the other side's, or in a
    symmetric game their own."""
    return side if game.symmetric else side.opponent


def playsAs(game: Game, trained: str, side: Side) -> bool:
    """Whether a network trained as the side named `trained` plays `side`: its
    own side, or in a symmetric game any seat."""
    return trained in {seat.value for seat in seatsOf(game, side)}

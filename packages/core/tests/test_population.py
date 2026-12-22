"""Populations: who plays which seat, and whom they play against."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import pytest

from whitechapel.core.game import Game
from whitechapel.core.population import Population, population, populationOf, populationsOf


class Seat(str, Enum):
    first = "first"
    second = "second"

    @property
    def opponent(self) -> "Seat":
        return Seat.second if self is Seat.first else Seat.first


@dataclass(frozen=True)
class SeatsOnly:
    """Just what populations read of a game: its name, seats and symmetry."""

    symmetric: bool
    name: str = "seats"
    sides: tuple[Seat, Seat] = (Seat.first, Seat.second)


def gameOf(*, symmetric: bool) -> Game:
    return cast(Any, SeatsOnly(symmetric))  # only the three attributes populations read


def test_an_asymmetric_game_has_a_population_per_seat_named_after_it():
    assert populationsOf(gameOf(symmetric=False)) == (
        Population("player.first", (Seat.first,)),
        Population("player.second", (Seat.second,)),
    )


def test_a_symmetric_game_has_one_population_for_both_seats():
    assert populationsOf(gameOf(symmetric=True)) == (Population("player", (Seat.first, Seat.second)),)


def test_an_asymmetric_population_plays_against_the_other_one():
    game = gameOf(symmetric=False)
    assert populationOf(game, Seat.first).opponents(game) == populationOf(game, Seat.second)


def test_a_symmetric_population_plays_against_itself():
    game = gameOf(symmetric=True)
    players = population(game, "player")
    assert players.opponents(game) == players
    assert players.plays(Seat.first) and players.plays(Seat.second)


def test_a_population_the_game_doesnt_have_says_so():
    with pytest.raises(ValueError, match="player.third"):
        population(gameOf(symmetric=False), "player.third")

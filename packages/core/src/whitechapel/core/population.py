from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.core.side import Side

PLAYER = "player"  # every population's name: "player", or "player.<seat>" when it plays one seat


@dataclass(frozen=True)
class Population:
    """A group of players the league trains, rates and mixes, and the seats they
    play. An asymmetric game has one per seat ("player.jack", "player.police");
    a symmetric game one for both seats ("player"). A seat is what the game's
    rules know (`Side`); everything above the game works in populations
    (doc/universal-trainer.md, "Symmetric games")."""

    name: str
    seats: tuple[Side, ...]

    def opponents(self, game: Game) -> "Population":
        """Whom its players train against and are rated against: the other
        population in an asymmetric game, itself in a symmetric one (self-play)."""
        return populationOf(game, self.seats[0].opponent)

    def plays(self, seat: Side) -> bool:
        return seat in self.seats


def populationsOf(game: Game) -> tuple[Population, ...]:
    """The game's populations, in the order of its seats."""
    if game.symmetric:
        return (Population(PLAYER, tuple(game.sides)),)
    return tuple(Population(f"{PLAYER}.{seat.value}", (seat,)) for seat in game.sides)


def populationOf(game: Game, seat: Side) -> Population:
    """The population that plays `seat`."""
    return next(p for p in populationsOf(game) if p.plays(seat))


def population(game: Game, name: str) -> Population:
    """A population by its name; ValueError for a name the game doesn't have."""
    for candidate in populationsOf(game):
        if candidate.name == name:
            return candidate
    names = [p.name for p in populationsOf(game)]
    raise ValueError(f"{game.name} has no population {name!r}; it has {names}")

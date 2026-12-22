"""What each population copies in the warm-up (doc/rl-review.md R6.6)."""

from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imports import playerName
from whitechapel.train.population_roles import PopulationRoles


def warmUpStage(game: Game, population: Population, roles: dict[str, PopulationRoles]) -> ImitationStage:
    """The population's warm-up stage: a new network copies its teacher, from
    its games against its opponents' pool (from every seat it plays), recorded as
    the game says (`Game.warmUp`). One teacher a population: copying two would
    blend their moves into a play that switches plans mid-game."""
    other = population.opponents(game).name
    mine, opponents = roles.get(population.name, PopulationRoles()), roles.get(other, PopulationRoles()).pool
    teacher = mine.teacher
    if teacher is None:
        raise ValueError(f"the warm-up needs a {population.name} teacher: set teacher in the [{population.name}] table")
    if not opponents:
        raise ValueError(
            f"the {population.name} teacher plays the {other} pool, and it has none: set pool in the [{other}] table"
        )
    recording = game.warmUp(population.seats[0])
    return ImitationStage(
        f"imitate-{playerName(teacher)}",
        teacher,
        opponents,
        recording.decisions,
        keep=recording.keep,
        maxRounds=mine.teacherMaxRounds,
    )

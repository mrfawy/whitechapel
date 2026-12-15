"""What each side copies in the warm-up (doc/rl-review.md R6.6)."""

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imports import playerName
from whitechapel.train.side_roles import SideRoles


def warmUpStage(game: Game, side: Side, roles: dict[str, SideRoles]) -> ImitationStage:
    """The side's warm-up stage: a new network copies the side's teacher, from
    its games against the other side's pool, recorded as the game says
    (`Game.warmUp`). One teacher a side: copying two would blend their moves
    into a play that switches plans mid-game."""
    mine, opponents = roles.get(side.value, SideRoles()), roles.get(side.opponent.value, SideRoles()).pool
    teacher = mine.teacher
    if teacher is None:
        raise ValueError(f"the warm-up needs a {side.value} teacher: set teacher in the [{side.value}] table")
    if not opponents:
        raise ValueError(
            f"the {side.value} teacher plays the {side.opponent.value} pool, and it has none: "
            f"set pool in the [{side.opponent.value}] table"
        )
    recording = game.warmUp(side)
    return ImitationStage(
        f"imitate-{playerName(teacher)}",
        teacher,
        opponents,
        recording.decisions,
        keep=recording.keep,
        maxRounds=mine.teacherMaxRounds,
    )

"""What each side copies in the warm-up (doc/rl-review.md R6.6)."""

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.imitation.imitation_stage import ImitationStage


def warmUpStage(game: Game, side: Side) -> ImitationStage:
    """The side's warm-up stage: a new network copies the teacher the game names
    (`Game.warmUp`), against the opponents it names. The game knows its sensible
    bots; how a network copies one is the trainer's."""
    warmUp = game.warmUp(side)
    return ImitationStage(
        f"imitate-{warmUp.teacher}", warmUp.teacher, warmUp.opponents, warmUp.decisions, keep=warmUp.keep
    )

from dataclasses import dataclass


@dataclass(frozen=True)
class ImitationStage:
    """A warm-up stage that copies the side's teacher, a scripted policy or a
    network (doc/rl-review.md R6.6), as AlphaStar's agents start from a network
    trained on human games: a new network learns the `teacher`'s moves from its
    games against the other side's `opponents` (its pool, in turn), and its
    critic learns those games' returns. It passes once the network wins `passShare` of what the
    teacher wins against the same opponents.

    decisions: the teacher's decisions recorded; keep: the share of them
    recorded (the police make ~200 a game, each much like the last, and their
    observations are large); epochs: passes over the recording; evalGames:
    games against each opponent, for the network and for the teacher."""

    name: str
    teacher: str
    opponents: tuple[str, ...]
    decisions: int
    keep: float = 1.0
    epochs: int = 8
    evalGames: int = 100
    passShare: float = 0.8

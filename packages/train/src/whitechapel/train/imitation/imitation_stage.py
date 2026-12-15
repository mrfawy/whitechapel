from dataclasses import dataclass


@dataclass(frozen=True)
class ImitationStage:
    """A warm-up stage that copies the side's teacher, a scripted policy or a
    network (doc/rl-review.md R6.6, doc/imitation-learning.md), as AlphaStar's
    agents start from a network trained on human games: a new network learns
    the `teacher`'s moves against the other side's `opponents` (its pool, in
    turn), and its critic learns the returns of the games played. It passes
    once the network wins `passShare` of what the teacher wins against the same
    opponents.

    maxRounds: 1 records the teacher's own games (behavioural cloning); each
    round after it (DAgger) records the network's own games, labelled with what
    the teacher would do, and trains on everything so far, so the network
    learns on the positions it reaches itself, which a teacher that sees what
    the side can't (a privileged one) never shows it. maxRounds and maxEpochs
    are caps (early stopping, imitate.learn): the rounds and each round's
    epochs stop sooner once they gain nothing beyond noise. decisions: the decisions
    recorded each round; keep: the share of them recorded (the police make ~290
    a game, each much like the last, and their observations are large);
    maxEpochs: the most passes over the recording each round; evalGames: games against
    each opponent, for the network and for the teacher."""

    name: str
    teacher: str
    opponents: tuple[str, ...]
    decisions: int
    keep: float = 1.0
    maxEpochs: int = 8  # at most: a round stops sooner once its epochs gain nothing beyond noise
    evalGames: int = 100
    passShare: float = 0.8
    maxRounds: int = 1  # at most: from round 3 on, the rounds stop once one gains nothing beyond noise

    def __post_init__(self):
        if self.maxRounds < 1 or self.maxEpochs < 1:
            raise ValueError(
                f"an imitation has at least one round and one epoch, not {self.maxRounds} and {self.maxEpochs}"
            )

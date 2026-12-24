from dataclasses import dataclass

from whitechapel.train.imports import playerName


@dataclass(frozen=True)
class ImitationStage:
    """What an imitate run copies, and how much (doc/imitation-learning.md), as
    AlphaStar's agents start from a network trained on human games: a new
    network learns the `teacher`'s moves (a scripted policy or a network)
    against `opponents` (the run's training opponents, in turn), and its critic
    learns the returns of the games played.

    maxRounds: 1 records the teacher's own games (behavioural cloning); each
    round after it (DAgger) records the network's own games, labelled with what
    the teacher would do, and trains on everything so far, so the network
    learns on the positions it reaches itself, not only on the teacher's.
    maxRounds and maxEpochs are caps (early stopping, imitate.learn): the
    rounds and each round's epochs stop sooner once they gain nothing beyond
    noise. decisions: the decisions recorded each round; keep: the share of
    them recorded (the police make ~290 a game, each much like the last, and
    their observations are large); both are the game's (`Game.warmUp`).
    maxEpochs: the most passes over the recording each round."""

    name: str
    teacher: str
    opponents: tuple[str, ...]
    decisions: int
    keep: float = 1.0
    maxEpochs: int = 8  # at most: a round stops sooner once its epochs gain nothing beyond noise
    maxRounds: int = 1  # at most: from round 3 on, the rounds stop once one gains nothing beyond noise

    def __post_init__(self):
        if self.maxRounds < 1 or self.maxEpochs < 1:
            raise ValueError(
                f"an imitation has at least one round and one epoch, not {self.maxRounds} and {self.maxEpochs}"
            )

    @staticmethod
    def nameOf(teacher: str) -> str:
        """A stage's name, after its teacher: imitate-greedy, imitate-import-fast1-police."""
        return f"imitate-{playerName(teacher)}"

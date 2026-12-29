from dataclasses import dataclass

from thoth.train.imports import playerName
from thoth.train.patience import PATIENCE


@dataclass(frozen=True)
class ImitationStage:
    """What an imitate run copies, and how much, as
    AlphaStar's agents start from a network trained on human games: a new
    network learns the `teacher`'s moves (a scripted policy or a network)
    against `opponents` (the run's training opponents, in turn), and its critic
    learns the returns of the games played.

    The first round records the teacher's own games (behavioural cloning);
    each round after it (DAgger) records the network's own games, labelled
    with what the teacher would do, and trains on everything so far, so the
    network learns on the positions it reaches itself, not only on the
    teacher's. patience: the rounds stop once this many in a row gain nothing
    beyond noise in their evaluations (imitate.learn). decisions: the decisions recorded each round; keep: the share of
    them recorded (the police make ~290 a game, each much like the last, and
    their observations are large); both are the game's (`Game.warmUp`).
    maxEpochs: the most passes over the recording each round, a cap: its
    epochs stop sooner once they gain nothing beyond noise."""

    name: str
    teacher: str
    opponents: tuple[str, ...]
    decisions: int
    keep: float = 1.0
    maxEpochs: int = 8  # at most: a round stops sooner once its epochs gain nothing beyond noise
    patience: int = PATIENCE  # rounds in a row without a gain beyond noise, after which they stop

    def __post_init__(self):
        if self.patience < 1 or self.maxEpochs < 1:
            raise ValueError(
                f"an imitation's rounds stop on a patience of at least 1 and train at least one epoch, "
                f"not {self.patience} and {self.maxEpochs}"
            )

    @staticmethod
    def nameOf(teacher: str) -> str:
        """A stage's name, after its teacher: imitate-greedy, imitate-import-fast1-police."""
        return f"imitate-{playerName(teacher)}"

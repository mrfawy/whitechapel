from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class CriticOptions:
    """The `critic` probe's settings: whether it trains a fresh critic too, and how."""

    fresh: bool = option(
        default=False,
        helpText="also train a new critic of the run's critic's shape on half the trace's games (every other one) "
        "and compare its explained share with the run's critic's on the other half",
    )
    epochs: int = option(default=20, helpText="fresh: passes over its half of the positions")
    learningRate: float = option(default=1e-3, helpText="fresh: Adam's learning rate")
    seed: int = option(default=0, helpText="fresh: its first weights and the order it sees the positions in")

    def __post_init__(self):
        if self.epochs < 1 or self.learningRate <= 0:
            raise ValueError(
                f"a fresh critic trains 1 epoch or more at a positive rate, not {self.epochs} at {self.learningRate}"
            )

from dataclasses import dataclass
from pathlib import Path

from whitechapel.agents.spec import isCheckpoint

LABEL_PARTS = 3  # a checkpoint's label: its path's last parts, as <league>/deploy/<side> or <checkpoints>/<run>/best
WEIGHT_MARK = ":"  # spec[:weight] on a command line or in a config file


@dataclass(frozen=True)
class WeightedOpponent:
    """One of a run's opponents: its spec (a bot's name, or a checkpoint's path:
    agents.makePolicy) and its weight, the share of the games it plays against
    the run's other opponents (normalised: weights of 1 each are an even mix)."""

    spec: str
    weight: float = 1.0

    def __post_init__(self):
        if not self.spec or self.weight < 0:
            raise ValueError(f"an opponent needs a spec and a weight of at least 0, not {self.spec!r}, {self.weight}")

    @classmethod
    def parse(cls, text: str) -> "WeightedOpponent":
        """`spec` or `spec:weight`, as a command line or a config file gives an opponent."""
        spec, mark, weight = text.rpartition(WEIGHT_MARK)
        if not mark:
            return cls(text)
        try:
            return cls(spec, float(weight))
        except ValueError as e:
            raise ValueError(f"an opponent is spec or spec:weight, not {text!r}: {e}") from e

    @property
    def label(self) -> str:
        """The opponent in a run's logs and TensorBoard tags: a bot by its name, a
        checkpoint by the last parts of its path (training/leagues/fast4/deploy/jack.pt:
        fast4-deploy-jack)."""
        if not isCheckpoint(self.spec):
            return self.spec
        return "-".join(Path(self.spec).with_suffix("").parts[-LABEL_PARTS:])

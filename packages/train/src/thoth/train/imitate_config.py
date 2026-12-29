from dataclasses import dataclass
from typing import ClassVar

from thoth.core.option import option
from thoth.train.patience import PATIENCE


@dataclass(frozen=True)
class ImitateConfig:
    """What an imitate run copies: its `teacher`, a
    policy spec (a registered name, or a checkpoint .pt), in rounds: the first
    copies the teacher's own games; each after it the network's own games,
    which the teacher labels (DAgger). The rounds go on until `patience` rounds
    in a row gain nothing beyond noise in their evaluations over the last that
    did, as a PPO run's evaluations stop it (train/patience.py). A run config's
    `[<side>.imitate]` table."""

    table: ClassVar[str] = "imitate"  # its table after the side (side_options.py)

    teacher: str | None = option(
        default=None, helpText="what {side}'s network copies (imitate): a policy name or a checkpoint .pt"
    )
    patience: int = option(
        default=PATIENCE,
        helpText="{side}'s rounds stop once this many in a row gain nothing beyond noise in their evaluations "
        "over the last that did (the first round copies the teacher's own games, each after it the network's "
        "own, which the teacher labels: DAgger)",
    )

    def __post_init__(self):
        if self.patience < 1:
            raise ValueError(f"an imitation's rounds stop on a patience of at least 1, not {self.patience}")

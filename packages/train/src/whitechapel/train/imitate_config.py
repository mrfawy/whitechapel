from dataclasses import dataclass
from typing import ClassVar

from whitechapel.core.option import option


@dataclass(frozen=True)
class ImitateConfig:
    """What an imitate run copies (doc/imitation-learning.md): its `teacher`, a
    policy spec (a registered name, or a checkpoint .pt), in up to `maxRounds`
    rounds: 1 copies the teacher's own games; with more, each round after it is
    on the network's own games, which the teacher labels (DAgger). A cap: the
    rounds stop sooner once one gains nothing beyond noise. A run config's
    `[<side>.imitate]` table, and a league's, whose warm-up is an imitate run
    (a network selection's warm-ups copy the run config's)."""

    table: ClassVar[str] = "imitate"  # its table after the side (side_options.py)

    teacher: str | None = option(
        default=None, helpText="what {side}'s network copies (imitate): a policy name or a checkpoint .pt"
    )
    maxRounds: int = option(
        default=1,
        helpText="the most rounds {side} copies its teacher in: 1 from its own games; with more, each round after "
        "it from the network's own games, which the teacher labels (DAgger); the rounds stop sooner once one "
        "gains nothing beyond noise",
    )

    def __post_init__(self):
        if self.maxRounds < 1:
            raise ValueError(f"an imitation has at least one round, not {self.maxRounds}")

from dataclasses import dataclass
from typing import ClassVar

from thoth.core.option import option

# a run gains ~7 points beyond noise (400 games) or stops, within `patience` evaluations: 3 keeps a gain of
# ~2.3 points an evaluation (a police main's 14 over 900k at 150k apart) and stops a flat one halfway
PATIENCE = 3


@dataclass(frozen=True)
class PPOPatience:
    """A run config's patience (`[<side>.ppo] patience`), beside the schedule it
    fills (ppo_schedule.py). A league's runs have none: each trains its role's
    whole budget between two snapshots, so a league side has no such key."""

    table: ClassVar[str] = "ppo"  # its table, PPOConfig's (side_options.py)

    patience: int = option(
        default=PATIENCE,
        helpText="stop once this many evaluations in a row gain nothing beyond noise over the last gain "
        "(0: the whole budget)",
    )

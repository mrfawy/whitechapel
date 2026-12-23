from typing import ClassVar, Protocol


class SideTable(Protocol):
    """A config each side of a league has its own of (side_options.py): PPO's
    settings, the auxiliary step's. `table` names it after the side: the
    options' prefix (--police-ppo-...) and the config file's table ([police.ppo])."""

    table: ClassVar[str]

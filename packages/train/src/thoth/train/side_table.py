from typing import ClassVar, Protocol


class SideTable(Protocol):
    """A config each side has its own of in a run config, a league or a network
    selection (side_options.py): PPO's settings and schedule, the auxiliary
    step's, an imitation's. `table` names it after the side: the options'
    prefix (--police-ppo-...) and the config file's table ([police.ppo])."""

    table: ClassVar[str]

"""Connect Four's representations, registered for either seat by name as this
module imports them: it is what the package names in the
"thoth.actor_representations" and "thoth.critic_representations" entry points
(core/representation_registry.py)."""

from connectfour import (
    connect_four_representation,
    endgame_representation,
    tactics_representation,
    threats_representation,
)

__all__ = [
    "connect_four_representation",
    "endgame_representation",
    "tactics_representation",
    "threats_representation",
]

"""The toy games' representations, registered by side and name as this module
imports them (core/representation_registry.py): each game's own, its
"default", and the runner's "moves" (runner_moves_representation.py). It is
what the toy names in the "thoth.actor_representations" and
"thoth.critic_representations" entry points. The runner sees all it could
know, so its critic reads the actor's observation alone."""

from thoth.core.actor_observation_critic import ActorObservationCritic
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import CRITIC_REPRESENTATIONS
from toychase import (
    chaser_critic,
    chaser_representation,
    runner_moves_representation,
    runner_representation,
    tictactoe_representation,
)
from toychase.toy_side import ToySide

__all__ = [
    "chaser_critic",
    "chaser_representation",
    "runner_moves_representation",
    "runner_representation",
    "tictactoe_representation",
]

CRITIC_REPRESENTATIONS.register(ToySide.runner, DEFAULT_REPRESENTATION)(ActorObservationCritic)

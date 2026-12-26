"""Whitechapel's representations, registered by side and name as this package
imports them (core/representation_registry.py): each side's own, its
"default" (JackRepresentation, PoliceRepresentation; the police's critic,
PoliceCritic, adds the hidden truth). It is what Whitechapel names in the
"thoth.actor_representations" and "thoth.critic_representations" entry
points. Jack sees all he could know, so his critic reads his observation
alone. Each reads only its side's view (env/rl/views/)."""

from thoth.core.actor_observation_critic import ActorObservationCritic
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import CRITIC_REPRESENTATIONS
from whitechapel.env.rl.representations import jack_representation, police_critic, police_representation
from whitechapel.env.rl.side import Side

__all__ = ["jack_representation", "police_critic", "police_representation"]

CRITIC_REPRESENTATIONS.register(Side.jack, DEFAULT_REPRESENTATION)(ActorObservationCritic)

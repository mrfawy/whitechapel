from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
from gymnasium import spaces

from thoth.core.graph_actor_representation import GraphActorRepresentation
from thoth.core.graph_critic_representation import GraphCriticRepresentation
from thoth.core.graph_spec import GraphSpec
from thoth.core.observation_keys import ACTION_MASK, CRITIC, OBSERVATION
from thoth.core.observed import Observed
from thoth.core.representation_names import RepresentationNames
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS, CRITIC_REPRESENTATIONS
from thoth.core.side import Side
from thoth.core.viewed_game import ViewedGame


class RepresentedSide:
    """A side as its networks read it, through the representations a player
    names (core/actor_representation.py, core/critic_representation.py): the
    one place a game becomes a network's observation and a network's choice
    the game's action. The trainer's environment, the warm-up's recordings, a
    trained player and the probes all go through it.

    An observation is {OBSERVATION: the actor's, ACTION_MASK: its choices'};
    in training it also has CRITIC, the critic's own parts, when it has some.
    The critic network reads every part of the critic's space: a part the
    actor's observation has from there, so nothing is stored twice. A
    representation made for `side` reads from either seat of a symmetric game."""

    def __init__(self, side: Side, names: RepresentationNames = RepresentationNames()):
        self.side, self.names = side, names
        self.actor = ACTOR_REPRESENTATIONS.make(side, names.actor)
        self.critic = CRITIC_REPRESENTATIONS.make(side, names.critic)
        actorParts = self.actor.observationSpace()
        criticParts = self.critic.space(actorParts)
        self.criticOwnSpace = spaces.Dict(
            {key: part for key, part in criticParts.spaces.items() if key not in actorParts.spaces}
        )  # the critic's parts the actor's observation hasn't
        mask = spaces.Box(0, 1, (self.actor.actionCount(),), np.int8)
        self.actorSpace = spaces.Dict({OBSERVATION: actorParts, ACTION_MASK: mask})
        # what the trainer collects: the actor's observation, and the critic's own parts
        own = {CRITIC: self.criticOwnSpace} if self.criticOwnSpace.spaces else {}
        self.trainingSpace = spaces.Dict({**self.actorSpace.spaces, **own})
        self.criticSpace = spaces.Dict({OBSERVATION: criticParts})  # as the critic network reads it

    @property
    def reads(self) -> frozenset[str]:
        """The game's optional parts its actor needs running."""
        return self.actor.reads

    @property
    def actionCount(self) -> int:
        return self.actor.actionCount()

    def actorGraph(self) -> GraphSpec | None:
        """The actor network's graph, with the critic's auxiliary targets (the
        heads learn them in training); None: the actor's observation isn't a graph."""
        actor = self._ownActorGraph()
        critic = self.criticGraph()
        if actor is None or critic is None:
            return actor
        return withTargets(actor, critic)

    def criticGraph(self) -> GraphSpec | None:
        """The critic network's graph: its representation's, or the actor's."""
        actor = self._ownActorGraph()
        if isinstance(self.critic, GraphCriticRepresentation):
            return self.critic.graph(actor)
        return actor

    def observed(self, game: ViewedGame[Any], seat: Side) -> Observed:
        """The actor's observation at `seat` and its choices there (none when the seat isn't to move)."""
        view = game.sideView(seat)
        choices = self.actor.actions(view, game.legalActions() if game.isToMove(seat) else [])
        mask = np.zeros(self.actor.actionCount(), np.int8)
        mask[list(choices)] = 1
        return Observed({OBSERVATION: self.actor.observation(view), ACTION_MASK: mask}, choices)

    def trainingObserved(self, env: Any, seat: Side) -> Observed:
        """`observed` in the game's environment `env` (core/turn_based_env.py), with
        the critic's own parts (CRITIC), which only training reads."""
        observed = self.observed(env, seat)
        own = self.critic.observation(env, observed.observation[OBSERVATION])
        if not own:
            return observed
        return Observed({**observed.observation, CRITIC: own}, observed.choices)

    def _ownActorGraph(self) -> GraphSpec | None:
        return self.actor.graph() if isinstance(self.actor, GraphActorRepresentation) else None


@cache
def withTargets(actor: GraphSpec, critic: GraphSpec) -> GraphSpec:
    """The actor's graph with the critic's auxiliary targets, and the privileged
    fields they name (the heads' truth, which the actor network never reads);
    the same object for the same two graphs (the networks cache by it)."""
    if not critic.auxiliary:
        return actor
    return replace(actor, privileged=critic.privileged, auxiliary=critic.auxiliary)

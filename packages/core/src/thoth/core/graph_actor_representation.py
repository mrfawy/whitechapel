from typing import Protocol, runtime_checkable

from thoth.core.actor_representation import ActorRepresentation
from thoth.core.graph_spec import GraphSpec


@runtime_checkable
class GraphActorRepresentation(ActorRepresentation, Protocol):
    """An actor's representation whose observation is a graph, for the graph
    networks (Whitechapel's, the toy chase's): its nodes, their links and the
    actions scored per node."""

    def graph(self) -> GraphSpec:
        """Its observation as a graph; the same object every time (the networks cache by it)."""
        ...

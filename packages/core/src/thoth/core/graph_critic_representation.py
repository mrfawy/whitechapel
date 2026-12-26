from typing import Protocol, runtime_checkable

from thoth.core.critic_representation import CriticRepresentation
from thoth.core.graph_spec import GraphSpec


@runtime_checkable
class GraphCriticRepresentation(CriticRepresentation, Protocol):
    """A critic's representation read as a graph: the graph critic's nodes and
    links, the fields of its PRIVILEGED part per node of the first type
    (GraphSpec.privileged), and the hidden facts the actor may learn to
    predict in training (GraphSpec.auxiliary), whose truth is in that part."""

    def graph(self, actorGraph: GraphSpec | None) -> GraphSpec:
        """The critic's graph, given the actor's (None: the actor's observation
        isn't a graph); the same object for the same actor's graph."""
        ...

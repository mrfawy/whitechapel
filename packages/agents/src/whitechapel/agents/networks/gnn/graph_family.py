from typing import Any, ClassVar

from gymnasium import spaces
from torch import nn

from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.graph_actor import GraphActor
from whitechapel.agents.networks.gnn.graph_critic import GraphCritic
from whitechapel.agents.networks.gnn.graph_shape import SMALL_HEAD_LAYERS, GraphShape
from whitechapel.core.graph_spec import GraphSpec


class GraphFamily:
    """The graph networks (doc/rl-review.md R3): GraphActor and GraphCritic over
    the game's observation graph, their nodes combining their neighbours by the
    kind's `aggregation`."""

    shape: ClassVar[type] = GraphShape
    aggregation: ClassVar[Aggregation]

    def shapeName(self, shape: GraphShape) -> str:
        return f"{shape.layers}x{shape.hidden}{_headName(shape)}"

    def shapeLabel(self, shape: GraphShape) -> str:
        return f"{shape.layers}{_headName(shape)}"

    def record(self, shape: GraphShape) -> dict[str, Any]:
        return {"hidden": shape.hidden, "layers": shape.layers, "head": shape.headWidth, "headLayers": shape.headLayers}

    def shapeFrom(self, record: dict[str, Any]) -> GraphShape:
        """ "head" (the heads' width) came after fast2's checkpoints, which have the
        small heads, and "headLayers" after the police size experiment's, whose
        heads have 2 layers; fast1's picks, every league's import, are of that age."""
        width = record.get("head", 0)
        layers = record.get("headLayers", SMALL_HEAD_LAYERS) if width else SMALL_HEAD_LAYERS
        return GraphShape(record["layers"], record["hidden"], width, layers)

    def actor(
        self, shape: GraphShape, observationSpace: spaces.Dict, actions: int, graph: GraphSpec | None
    ) -> nn.Module:
        return GraphActor(observationSpace, _needed(graph), actions, shape, self.aggregation)

    def critic(self, shape: GraphShape, observationSpace: spaces.Dict, graph: GraphSpec | None) -> nn.Module:
        return GraphCritic(observationSpace, _needed(graph), shape, self.aggregation)


def _headName(shape: GraphShape) -> str:
    """ "h128" for heads 128 wide, "h128x3" for heads of 3 layers; nothing for the small heads."""
    if not shape.headWidth:
        return ""
    return f"h{shape.headWidth}" + (f"x{shape.headLayers}" if shape.headLayers != SMALL_HEAD_LAYERS else "")


def _needed(graph: GraphSpec | None) -> GraphSpec:
    if graph is None:
        raise ValueError("a graph network needs the game's observations as a graph")
    return graph

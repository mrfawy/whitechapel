"""Whitechapel's observations as graphs (core.graph_spec.GraphSpec), for the
graph networks (doc/rl-review.md R3).

Nodes are the 195 spots and 234 crossings (spot idx i -> node i, crossing idx j
-> node S + j). Messages travel along three kinds of link:
  board   spot-crossing and crossing-crossing (the printed map)
  jack    spot to spot, Jack's normal moves
  police  crossing to crossing, police moves (1 or 2 crossings)
Actions are scored where they point: Jack's 3 per spot (normal, alley, coach,
JACK_MOVE_KINDS) and declare / stay silent from the pooled nodes; the police's
1 per crossing (move) and 2 per spot (search, arrest), the encoding's order.
The police critic also reads the privileged truth (Jack's spot and hideout)
as extra spot features, and the police's network may learn, in training, where
Jack is (an auxiliary target, doc/auxiliary-heads.md): per spot, from the
truth `jack_location`, correcting the belief."""

from functools import cache

import numpy as np

from whitechapel.core.auxiliary_target import AuxiliaryTarget
from whitechapel.core.graph_head import GraphHead
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.node_type import NodeType
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.rl.actions.jack_actions import JACK_DECISIONS, JACK_MOVE_KINDS
from whitechapel.env.rl.actions.police_actions import POLICE_SPOT_ACTIONS
from whitechapel.env.rl.observations.police_observation import POLICE_SPOT_FEATURES, PRIVILEGED_FIELDS
from whitechapel.env.rl.side import Side

# the names are in trained weights (spotIn, crossingHead, ...): never renamed
NODE_TYPES = (NodeType("spot", "spots"), NodeType("crossing", "crossings"))
HEADS = {
    Side.jack: (GraphHead("spot", len(JACK_MOVE_KINDS)),),
    Side.police: (GraphHead("crossing", 1), GraphHead("spot", len(POLICE_SPOT_ACTIONS))),
}
GLOBAL_ACTIONS = {Side.jack: len(JACK_DECISIONS), Side.police: 0}  # Jack declares or stays silent
# what each side's network may learn to predict: the police, Jack's spot, on top of their belief
# (the name is in trained weights: never renamed); Jack sees everything he could predict
AUXILIARY = {
    Side.jack: (),
    Side.police: (
        AuxiliaryTarget("jack_spot", "jack_location", "spot", POLICE_SPOT_FEATURES.index("location_belief")),
    ),
}


@cache
def graphSpec(side: Side) -> GraphSpec:
    """The side's graph; the same object every time (the networks cache by it)."""
    return GraphSpec(
        NODE_TYPES, links(), HEADS[side], GLOBAL_ACTIONS[side], tuple(PRIVILEGED_FIELDS), auxiliary=AUXILIARY[side]
    )


@cache
def links() -> tuple[np.ndarray, ...]:
    """The board's links per kind (board, jack, police) as node index pairs, no self-links."""
    graphFacade = GraphFacade()
    spots = len(graphFacade.spots())
    node = {s.id: s.idx for s in graphFacade.spots()}
    node.update({c.id: spots + c.idx for c in graphFacade.crossings()})
    graphs = (graphFacade.boardGraph(), graphFacade.jackGraph(), graphFacade.policeGraph())
    return tuple(
        np.array([[node[u], node[v]] for u, v in graph.edges if u != v], dtype=np.int64).T.reshape(2, -1)
        for graph in graphs
    )

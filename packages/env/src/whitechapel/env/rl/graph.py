"""Whitechapel's observations as graphs (core.graph_spec.GraphSpec), for the
graph networks.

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
Jack is (an auxiliary target): per spot, from the truth `jack_location`,
correcting the belief (env/rl/representations/police_critic.py)."""

from dataclasses import replace
from functools import cache

import numpy as np

from thoth.core.auxiliary_target import AuxiliaryTarget
from thoth.core.graph_head import GraphHead
from thoth.core.graph_spec import GraphSpec
from thoth.core.node_type import NodeType
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.rl.actions.jack_actions import JACK_DECISIONS, JACK_MOVE_KINDS
from whitechapel.env.rl.actions.police_actions import POLICE_SPOT_ACTIONS
from whitechapel.env.rl.observations.police_observation import POLICE_SPOT_FEATURES
from whitechapel.env.rl.side import Side

# the names are in trained weights (spotIn, crossingHead, ...): never renamed
NODE_TYPES = (NodeType("spot", "spots"), NodeType("crossing", "crossings"))
HEADS = {
    Side.jack: (GraphHead("spot", len(JACK_MOVE_KINDS)),),
    Side.police: (GraphHead("crossing", 1), GraphHead("spot", len(POLICE_SPOT_ACTIONS))),
}
GLOBAL_ACTIONS = {Side.jack: len(JACK_DECISIONS), Side.police: 0}  # Jack declares or stays silent
# the police critic's hidden truth, one value per spot (in trained weights: never reordered)
PRIVILEGED_FIELDS = (
    "jack_location",
    "hideout",
    "jack_distance",
    "hideout_distance",  # path length to Jack's spot / his hideout, / longest path
)
# what the police's network may learn to predict in training: Jack's spot, on top of their belief
# (the name is in trained weights: never renamed); Jack sees everything he could predict
JACK_SPOT = AuxiliaryTarget("jack_spot", "jack_location", "spot", POLICE_SPOT_FEATURES.index("location_belief"))


@cache
def actorGraph(side: Side) -> GraphSpec:
    """The side's own graph; the same object every time (the networks cache by it)."""
    return GraphSpec(NODE_TYPES, links(), HEADS[side], GLOBAL_ACTIONS[side])


@cache
def policeCriticGraph() -> GraphSpec:
    """The police critic's graph: theirs, with the hidden truth as extra spot
    features, and Jack's spot as a target their network may learn."""
    return replace(actorGraph(Side.police), privileged=PRIVILEGED_FIELDS, auxiliary=(JACK_SPOT,))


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

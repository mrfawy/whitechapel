"""Graph networks on the board (doc/rl-review.md R3), one class per file.

Nodes are the 195 spots and 234 crossings (spot idx i -> node i, crossing idx j ->
node S + j). Messages travel along three kinds of link, each with its own weights:
  board   spot-crossing and crossing-crossing (the printed map)
  jack    spot to spot, Jack's normal moves
  police  crossing to crossing, police moves (1 or 2 crossings)
`adjacency()` defines the links as row-normalised matrices (429 x 429). Under
1.4% of the entries are links, so the mean layer multiplies by them as sparse
matrices: a message step costs O(edges), not O(nodes^2), in plain PyTorch.
`edges()` gives the same links as edge lists for the attention layer, which
uses PyTorch Geometric's GATv2Conv.

GraphNet: per-node encoder (own features + the global features) followed by
`layers` message-passing layers (residual + layer norm), by `Aggregation`:
MessageLayer (the neighbours averaged, `--net gnn`) or AttentionLayer (GATv2,
`--net gat`). layers=0 is the plain per-node head: each node is scored from its
own features only.

GraphActor: one shared scorer per node type turns each node into the scores of
the actions that point at it, then the mask:
  Jack    3 per spot (normal, alley, coach) + declare / stay silent (pooled)
  Police  1 per crossing (move) + 2 per spot (search, arrest)
Both take a head width and depth (NetworkSpec.headWidth, headLayers): width 0
keeps the small heads, a width gives each scorer and the value `headLayers`
hidden layers of it.
GraphCritic: pooled nodes + globals -> value. The police critic also gets the
`privileged` truth (Jack's location and hideout) as extra spot features; the
actor never reads it.
"""

from agents.networks.gnn.adjacency import RELATIONS, adjacency, edges, neighbourMean
from agents.networks.gnn.aggregation import Aggregation
from agents.networks.gnn.attention_layer import AttentionLayer
from agents.networks.gnn.graph_actor import GraphActor
from agents.networks.gnn.graph_critic import GraphCritic
from agents.networks.gnn.graph_net import GraphNet
from agents.networks.gnn.message_layer import MessageLayer

__all__ = [
    "RELATIONS",
    "adjacency",
    "edges",
    "neighbourMean",
    "Aggregation",
    "AttentionLayer",
    "GraphActor",
    "GraphCritic",
    "GraphNet",
    "MessageLayer",
]

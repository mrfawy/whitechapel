"""Graph networks on the board (doc/rl-review.md R3), one class per file.

Nodes are the 195 spots and 234 crossings (spot idx i -> node i, crossing idx j ->
node S + j). Messages travel along three kinds of link, each with its own weights:
  board   spot-crossing and crossing-crossing (the printed map)
  jack    spot to spot, Jack's normal moves
  police  crossing to crossing, police moves (1 or 2 crossings)
`adjacency()` defines the links as row-normalised matrices (429 x 429). Under
1.4% of the entries are links, so the layers multiply by them as sparse
matrices: a message step costs O(edges), not O(nodes^2). Plain PyTorch, no
graph library.

GraphNet: per-node encoder (own features + the global features) followed by
`layers` message-passing layers (residual + layer norm). layers=0 is the plain
per-node head: each node is scored from its own features only.

GraphActor: one shared scorer per node type turns each node into the scores of
the actions that point at it, then the mask:
  Jack    3 per spot (normal, alley, coach) + declare / stay silent (pooled)
  Police  1 per crossing (move) + 2 per spot (search, arrest)
GraphCritic: pooled nodes + globals -> value. The police critic also gets the
`privileged` truth (Jack's location and hideout) as extra spot features; the
actor never reads it.
"""

from rl.networks.gnn.adjacency import RELATIONS, adjacency, neighbourMean
from rl.networks.gnn.graph_actor import GraphActor
from rl.networks.gnn.graph_critic import GraphCritic
from rl.networks.gnn.graph_net import GraphNet
from rl.networks.gnn.message_layer import MessageLayer

__all__ = ["RELATIONS", "adjacency", "neighbourMean", "GraphActor", "GraphCritic", "GraphNet", "MessageLayer"]

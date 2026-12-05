"""Graph networks over a side's observation graph (core.graph_spec.GraphSpec,
the game's: Whitechapel's is env/rl/graph.py; doc/rl-review.md R3), one class per file.

Nodes are the graph's node types in its order. Messages travel along each kind
of link (`GraphSpec.relations`) with its own weights. `adjacency()` makes the
links row-normalised matrices; they are sparse (Whitechapel: under 1.4% of
429 x 429), so the mean layer multiplies by them as sparse matrices: a message
step costs O(edges), not O(nodes^2), in plain PyTorch. `edges()` gives the
same links as edge lists for the attention layer, which uses PyTorch
Geometric's GATv2Conv.

GraphNet: per-node-type encoder (own features + the global features) followed
by `layers` message-passing layers (residual + layer norm), by `Aggregation`:
MessageLayer (the neighbours averaged, `--net gnn`) or AttentionLayer (GATv2,
`--net gat`). layers=0 is the plain per-node head: each node is scored from its
own features only.

GraphActor: one shared scorer per head turns each node into the scores of the
actions that point at it, the global actions come from the pooled nodes, then
the mask. Both take a head width and depth (NetworkSpec.headWidth, headLayers):
width 0 keeps the small heads, a width gives each scorer and the value
`headLayers` hidden layers of it.
GraphCritic: pooled nodes + globals -> value; it also gets the `privileged`
truth, where the side's observation has it, as extra features of the first
node type; the actor never reads it.
"""

from whitechapel.agents.networks.gnn.adjacency import adjacency, edges, neighbourMean
from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.attention_layer import AttentionLayer
from whitechapel.agents.networks.gnn.graph_actor import GraphActor
from whitechapel.agents.networks.gnn.graph_critic import GraphCritic
from whitechapel.agents.networks.gnn.graph_net import GraphNet
from whitechapel.agents.networks.gnn.message_layer import MessageLayer

__all__ = [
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

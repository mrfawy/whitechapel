import torch
from torch import nn

from whitechapel.agents.networks.gnn.adjacency import adjacency, edges
from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.attention_layer import AttentionLayer
from whitechapel.agents.networks.gnn.message_layer import MessageLayer
from whitechapel.core.graph_spec import GraphSpec

LAYERS = {Aggregation.mean: MessageLayer, Aggregation.attention: AttentionLayer}


class GraphNet(nn.Module):
    """Node features (+ globals) -> node embeddings (B, nodes, hidden), the node
    types in the graph's order.

    Each node type has its own encoder, `<name>In` (the name is in trained
    weights). aggregation: how a node combines its neighbours (Aggregation: the
    mean, or GATv2 attention). sizes: per node type its features and its nodes,
    then the global features (node_inputs.py's nodeSizes)."""

    def __init__(
        self,
        graph: GraphSpec,
        sizes: tuple[list[int], list[int], int],
        hidden: int,
        layers: int,
        aggregation: Aggregation = Aggregation.mean,
    ):
        super().__init__()
        features, counts, globalFeatures = sizes
        self.names = [t.name for t in graph.nodeTypes]
        self.counts = counts  # each node type's nodes, to split the embeddings by type
        nodes = sum(counts)
        A = adjacency(graph, nodes)
        # the links per relation, rebuilt from the graph, not saved: sparse
        # averaging matrices for the mean layer, edge lists for attention
        for r in range(len(graph.relations)):
            links = A[r].to_sparse() if aggregation == Aggregation.mean else edges(graph, nodes)[r]
            self.register_buffer(f"A{r}", links, persistent=False)
        self.relations = len(graph.relations)
        for name, size in zip(self.names, features, strict=True):
            setattr(self, f"{name}In", nn.Sequential(nn.Linear(size + globalFeatures, hidden), nn.ReLU()))
        self.layers = nn.ModuleList(LAYERS[aggregation](hidden, self.relations) for _ in range(layers))

    def forward(self, nodes: list[torch.Tensor], globals_: torch.Tensor) -> torch.Tensor:
        def withGlobals(x):
            return torch.cat([x, globals_[:, None, :].expand(-1, x.shape[1], -1)], dim=2)

        h = torch.cat(
            [getattr(self, f"{name}In")(withGlobals(x)) for name, x in zip(self.names, nodes, strict=True)], dim=1
        )
        links = [getattr(self, f"A{r}") for r in range(self.relations)]
        for layer in self.layers:
            h = layer(h, links)
        return h

    def byType(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """The embeddings split by node type, by its name."""
        return dict(zip(self.names, torch.split(h, self.counts, dim=1), strict=True))

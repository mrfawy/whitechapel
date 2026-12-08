"""A graph's links (core.graph_spec.GraphSpec.relations), for message passing."""

from functools import cache

import numpy as np
import torch

from whitechapel.core.graph_spec import GraphSpec


@cache
def adjacency(graph: GraphSpec, nodes: int) -> torch.Tensor:
    """A: (relations, nodes, nodes), both directions of every link, each row
    averaging over the neighbours. Self-links are left out: a node's own state
    has its own weights. Cached per graph (a game gives each side's once)."""
    A = np.zeros((len(graph.relations), nodes, nodes), np.float32)
    for r, (sources, targets) in enumerate(graph.relations):
        A[r, sources, targets] = A[r, targets, sources] = 1
        A[r] /= np.maximum(A[r].sum(axis=1, keepdims=True), 1)
    return torch.from_numpy(A)


def neighbourMean(A: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """For each node, the average of its neighbours' vectors: A @ h for a sparse
    (N, N) A and a batch h (B, N, H)."""
    B, N, H = h.shape
    x = h.transpose(0, 1).reshape(N, B * H)
    return torch.sparse.mm(A, x).reshape(N, B, H).transpose(0, 1)


@cache
def edges(graph: GraphSpec, nodes: int) -> tuple[torch.Tensor, ...]:
    """Per relation, the links as a (2, E) index tensor (source row 0, target
    row 1), both directions, no self-loops: what attention layers walk."""
    A = adjacency(graph, nodes)
    return tuple(torch.nonzero(A[r].t() > 0).t().contiguous() for r in range(len(graph.relations)))

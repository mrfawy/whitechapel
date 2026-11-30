"""The board's links, for message passing."""

from functools import lru_cache
from typing import Tuple

import numpy as np
import torch

from components.graph.GraphFacade import GraphFacade

RELATIONS = ("board", "jack", "police")


@lru_cache(maxsize=1)
def adjacency() -> Tuple[int, int, torch.Tensor]:
    """(S, C, A) with A: (relations, N, N), each row averaging over the neighbours.
    Spot idx i is node i, crossing idx j is node S + j."""
    gf = GraphFacade()
    S, C = len(gf.getAllSpots()), len(gf.getAllCrossings())
    node = {sid: i for i, sid in gf.gJack.idx_id.items()}
    node.update({cid: S + j for j, cid in gf.gPolice.idx_id.items()})
    graphs = {"board": gf.gBoard.gBoard, "jack": gf.gJack.gJack, "police": gf.gPolice.gPolice}
    A = np.zeros((len(RELATIONS), S + C, S + C), np.float32)
    for r, name in enumerate(RELATIONS):
        for u, v in graphs[name].edges:
            if u != v:  # self-loops: a node's own state has its own weights
                A[r, node[u], node[v]] = A[r, node[v], node[u]] = 1
        deg = A[r].sum(axis=1, keepdims=True)
        A[r] /= np.maximum(deg, 1)
    return S, C, torch.from_numpy(A)


def neighbourMean(A: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """For each node, the average of its neighbours' vectors: A @ h for a sparse
    (N, N) A and a batch h (B, N, H)."""
    B, N, H = h.shape
    x = h.transpose(0, 1).reshape(N, B * H)
    return torch.sparse.mm(A, x).reshape(N, B, H).transpose(0, 1)


@lru_cache(maxsize=1)
def edges() -> Tuple[torch.Tensor, ...]:
    """Per relation, the links as a (2, E) index tensor (source row 0, target
    row 1), both directions, no self-loops: what attention layers walk."""
    _, _, A = adjacency()
    return tuple(torch.nonzero(A[r].t() > 0).t().contiguous() for r in range(len(RELATIONS)))

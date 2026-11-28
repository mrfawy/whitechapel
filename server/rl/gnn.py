"""Graph networks on the board (doc/rl-review.md R3).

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

from functools import lru_cache
from typing import Any, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from torch import nn

from components.graph.GraphFacade import GraphFacade
from rl.common import Side
from rl.networks import MASKED, _t

RELATIONS = ("board", "jack", "police")


@lru_cache(maxsize=1)
def adjacency() -> Tuple[int, int, torch.Tensor]:
    """(S, C, A) with A: (relations, N, N), each row averaging over the neighbours."""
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


class MessageLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.own = nn.Linear(hidden, hidden)
        self.links = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in RELATIONS)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, links) -> torch.Tensor:
        m = self.own(h)
        for weights, A in zip(self.links, links):
            m = m + weights(neighbourMean(A, h))
        return h + torch.relu(self.norm(m))


class GraphNet(nn.Module):
    """Node features (+ globals) -> node embeddings (B, S + C, hidden)."""

    def __init__(self, spotFeatures: int, crossingFeatures: int, globalFeatures: int, hidden: int, layers: int):
        super().__init__()
        self.S, self.C, A = adjacency()
        # one sparse matrix per relation, rebuilt from the board, not saved
        for r in range(len(RELATIONS)):
            self.register_buffer(f"A{r}", A[r].to_sparse(), persistent=False)
        self.spotIn = nn.Sequential(nn.Linear(spotFeatures + globalFeatures, hidden), nn.ReLU())
        self.crossingIn = nn.Sequential(nn.Linear(crossingFeatures + globalFeatures, hidden), nn.ReLU())
        self.layers = nn.ModuleList(MessageLayer(hidden) for _ in range(layers))

    def forward(self, spots, crossings, globals_) -> torch.Tensor:
        def withGlobals(x):
            return torch.cat([x, globals_[:, None, :].expand(-1, x.shape[1], -1)], dim=2)

        h = torch.cat([self.spotIn(withGlobals(spots)), self.crossingIn(withGlobals(crossings))], dim=1)
        links = [getattr(self, f"A{r}") for r in range(len(RELATIONS))]
        for layer in self.layers:
            h = layer(h, links)
        return h


def _pool(h: torch.Tensor) -> torch.Tensor:
    return torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)


def _inputs(obs, privileged: bool):
    o = obs["observation"]
    spots, crossings, globals_ = _t(o["spots"]), _t(o["crossings"]), _t(o["globals"])
    if privileged and "privileged" in o:
        p = o["privileged"]
        spots = torch.cat([spots, _t(p["jack_location"])[..., None], _t(p["hideout"])[..., None]], dim=2)
    return spots, crossings, globals_


def _sizes(observationSpace, privileged: bool):
    o = observationSpace["observation"]
    spot = o["spots"].shape[1] + (2 if privileged and "privileged" in o.spaces else 0)
    return spot, o["crossings"].shape[1], o["globals"].shape[0]


class GraphActor(nn.Module):
    """obs -> masked logits, in the env's action order. Never reads `privileged`."""

    def __init__(self, observationSpace, side: Side, hidden: int = 64, layers: int = 0):
        super().__init__()
        self.side = Side(side)
        spot, crossing, glob = _sizes(observationSpace, privileged=False)
        self.net = GraphNet(spot, crossing, glob, hidden, layers)
        if self.side == Side.jack:
            self.spotHead = nn.Linear(hidden, 3)  # normal, alley, coach to this spot
            self.globalHead = nn.Sequential(nn.Linear(2 * hidden + glob, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        else:
            self.crossingHead = nn.Linear(hidden, 1)  # move to this crossing
            self.spotHead = nn.Linear(hidden, 2)  # search, arrest this spot

    def forward(self, obs, state: Optional[Any] = None, info: Optional[Any] = None):
        spots, crossings, globals_ = _inputs(obs, privileged=False)
        h = self.net(spots, crossings, globals_)
        S = self.net.S
        hs, hc = h[:, :S], h[:, S:]
        perSpot = self.spotHead(hs).transpose(1, 2).flatten(1)  # (B, k*S): action kind-major
        if self.side == Side.jack:
            logits = torch.cat([perSpot, self.globalHead(torch.cat([_pool(h), globals_], dim=1))], dim=1)
        else:
            logits = torch.cat([self.crossingHead(hc).squeeze(2), perSpot], dim=1)
        mask = _t(obs["action_mask"]) > 0
        return logits.masked_fill(~mask, MASKED), state


class GraphCritic(nn.Module):
    """obs -> value. The police critic also reads the privileged truth."""

    def __init__(self, observationSpace, hidden: int = 64, layers: int = 0):
        super().__init__()
        spot, crossing, glob = _sizes(observationSpace, privileged=True)
        self.net = GraphNet(spot, crossing, glob, hidden, layers)
        self.value = nn.Sequential(nn.Linear(2 * hidden + glob, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, obs, **kwargs):
        spots, crossings, globals_ = _inputs(obs, privileged=True)
        h = self.net(spots, crossings, globals_)
        return self.value(torch.cat([_pool(h), globals_], dim=1))

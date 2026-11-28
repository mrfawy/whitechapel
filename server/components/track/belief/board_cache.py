"""Board facts the belief tracker (and others) need often. The board never
changes, so each is computed once per process."""

from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from components.graph.GraphFacade import GraphFacade

_DIST: Optional[np.ndarray] = None  # spot-to-spot shortest path lengths, by spot idx
_ADJ: Dict[int, List[int]] = {}  # spot idx -> adjacent spot idxs (police ignored)
_ALLEY: Dict[int, List[int]] = {}  # spot idx -> alley destination idxs


def distances(gf: GraphFacade) -> np.ndarray:
    """Spot-to-spot shortest normal-move path lengths by spot idx (10,000: unreachable)."""
    global _DIST
    if _DIST is None:
        g = gf.gJack
        n = len(g.idx_id)
        d = np.full((n, n), 10_000, dtype=np.int32)
        for src, lengths in nx.all_pairs_shortest_path_length(g.gJack):
            for dst, l in lengths.items():
                d[g.id_idx[src], g.id_idx[dst]] = l
        _DIST = d
    return _DIST


def adjacent(gf: GraphFacade, u: int) -> List[int]:
    """Spots next to spot u, police ignored (a coach leg)."""
    if u not in _ADJ:
        _ADJ[u] = [v.idx for v in gf.getAdjSpots(gf.gJack.populateJackLoc(gf.gJack.idx_id[u]))]
    return _ADJ[u]


def alley(gf: GraphFacade, u: int) -> List[int]:
    """Where an alley move from spot u can go."""
    if u not in _ALLEY:
        _ALLEY[u] = [
            v.idx for v in gf.getAlleyDestinations(gf.gJack.populateJackLoc(gf.gJack.idx_id[u]))
        ]
    return _ALLEY[u]

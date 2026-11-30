"""Board facts the belief tracker (and others) need often. The board never
changes, so each is computed once per process."""

from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from components.graph.GraphFacade import GraphFacade

_DIST: Optional[np.ndarray] = None  # spot-to-spot shortest path lengths, by spot idx
_ADJ: Dict[int, List[int]] = {}  # spot idx -> adjacent spot idxs (police ignored)
_ALLEY: Dict[int, List[int]] = {}  # spot idx -> alley destination idxs
_CROSSING_DIST: Optional[np.ndarray] = None  # crossing idx x spot idx -> path length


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


def crossingDistances(gf: GraphFacade) -> np.ndarray:
    """Crossing-to-spot path lengths by idx: from the nearest spot next to the
    crossing (an officer there is 0 away from the spots around it). Two crossings
    lie mid-street with no spot next to them; they use the spots next to their
    neighbouring crossings."""
    global _CROSSING_DIST
    if _CROSSING_DIST is None:
        d = distances(gf)
        rows = []
        for c in sorted(gf.getAllCrossings(), key=lambda c: c.idx):
            near = gf.adjSpots(c) or [s for n in gf.getAdjCross(c) for s in gf.adjSpots(n)]
            rows.append(d[[s.idx for s in near]].min(axis=0))
        _CROSSING_DIST = np.stack(rows)
    return _CROSSING_DIST

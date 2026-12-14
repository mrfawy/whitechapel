"""The routes the police belief says Jack may have taken tonight, as the graph
the web client draws (its `navGraph`)."""

import networkx as nx

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.belief.police_belief import PoliceBelief


def routeGraph(belief: PoliceBelief) -> nx.DiGraph:
    """The spots on tonight's possible routes, with their board attributes, and
    the moves between them, each with the share of the belief that made it."""
    spots, moves = belief.paths()
    jack = loadBoard().gJack
    ids = [location.id for location in jack.getAllLocations()]  # by spot idx
    graph = nx.DiGraph()
    graph.add_nodes_from((ids[spot], jack.graph.nodes[ids[spot]]) for spot in spots)
    graph.add_weighted_edges_from((ids[u], ids[v], share) for u, v, share in moves)
    return graph

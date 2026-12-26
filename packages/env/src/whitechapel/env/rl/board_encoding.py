from functools import cache

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.rl.encoding import Encoding


@cache
def encoding() -> Encoding:
    """The board's actions and features, which every game shares; made once."""
    return Encoding(GraphFacade())

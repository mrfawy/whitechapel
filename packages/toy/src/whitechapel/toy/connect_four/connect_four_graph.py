"""The observation as a graph (core.graph_spec.GraphSpec): the 42 cells, then
the 7 columns. Two kinds of link: cells next to each other (in any of the eight
directions), and each cell to its column. A column scores dropping a disc there."""

from functools import cache

import numpy as np

from whitechapel.core.graph_head import GraphHead
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.node_type import NodeType
from whitechapel.toy.connect_four.connect_four_board import CELLS, COLUMNS, ROWS, cell, onBoard

NEIGHBOURS = ((1, 0), (0, 1), (1, 1), (1, -1))  # each link once: the other four directions are these reversed


@cache
def graphSpec() -> GraphSpec:
    """The graph, the same object every time (the networks cache by it); both seats share it."""
    nextTo = [
        (cell(c, r), cell(c + dc, r + dr))
        for c in range(COLUMNS)
        for r in range(ROWS)
        for dc, dr in NEIGHBOURS
        if onBoard(c + dc, r + dr)
    ]
    inColumn = [(cell(c, r), CELLS + c) for c in range(COLUMNS) for r in range(ROWS)]
    relations = (np.array(nextTo, np.int64).T, np.array(inColumn, np.int64).T)
    nodeTypes = (NodeType("cell", "cells"), NodeType("column", "columns"))
    return GraphSpec(nodeTypes, relations, (GraphHead("column", 1),))

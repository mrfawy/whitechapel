from enum import Enum


class Aggregation(str, Enum):
    """How a graph network's node combines its neighbours' messages."""

    mean = "mean"  # MessageLayer: each neighbour counts the same
    attention = "attention"  # AttentionLayer (GATv2): learned weights per neighbour

import networkx as nx


class PoliceGraph:
    def __init__(self, gPolice: nx.Graph):
        super(PoliceGraph, self).__init__()
        self.gPolice = gPolice

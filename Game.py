import networkx as nx


class Game:
    def __init__(self, id, graph: nx.Graph) -> None:
        self.id = id
        self.g = graph
        self.start = []
        self.paths = []
        self.clues = []

    def getBoardGraph(self):
        return self.g

    def addStartingSpot(startIdx):
        # self.paths.extend(updateCandidatePaths(self.g, [[startIdx]]))
        pass

    def getGraphAsJson(self, g: nx.Graph):
        nodes = [{"id": n, "type": g.nodes[n]['type'], "label":g.nodes[n]
                  ['label'], "x":float(g.nodes[n]['x']), "y":float(g.nodes[n]['y'])} for n in g.nodes]
        edges = [{"source": u, "target": v} for (u, v) in g.edges]
        path = [
            {"source": "n0", "target": "n6"},
            {"source": "n6", "target": "n1"},
            {"source": "n1", "target": "n4"},
            {"source": "n4", "target": "n18"},
            {"source": "n18", "target": "n53"}
        ]
        return {
            "nodes": nodes,
            "links": edges,
            "path": path

        }

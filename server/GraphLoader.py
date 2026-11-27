from pathlib import Path
import networkx as nx
import GraphTraversal as gt
from components.graph.BoardLocation import NodeType
import os


def mapNodeToidx(g):
    v_id = {}
    id_v = {}
    i = 0
    for v in g.nodes:
        v_id[v] = i
        id_v[i] = v
        i = i + 1
    return v_id, id_v


def nodetoIdx(g, label):
    v_id, _ = mapNodeToidx(g)
    return v_id[label]


def idxtoNode(g, idx):
    _, id_v = mapNodeToidx(g)
    return id_v[idx]


def idxtoNodeLabel(g, idx):
    return g.nodes[idxtoNode(g, idx)]["label"]


def loadGraph(
    graphPath=f"{Path(__file__).parent.resolve()}/board/board.graphml.gz",
    alleyPath=f"{Path(__file__).parent.resolve()}/board/alley.json",
):
    g = nx.read_graphml(graphPath)
    g = g.to_undirected()
    for v in g.nodes():
        g.nodes[v]["type"] = (
            NodeType.crossing if g.nodes[v]["shape_type"] == "diamond" else NodeType.spot
        )
        if g.nodes[v]["label"].startswith("x") or g.nodes[v]["label"].startswith("y"):
            g.nodes[v]["label"] = g.nodes[v]["label"][1:]
            g.nodes[v]["marked"] = True
        else:
            g.nodes[v]["marked"] = False

    edgePaths = readEdgePaths(graphPath)
    for u, v in g.edges:
        g[u][v]["capacity"] = 1
        g[u][v]["points"] = edgePaths[g[u][v]["id"]]["points"]
    label_id = {}
    id_label = {}
    for v in g.nodes():
        if g.nodes[v]["label"].strip():
            label_id[g.nodes[v]["label"]] = v
            id_label[v] = g.nodes[v]["label"]

    g.graph["label_id"] = label_id
    g.graph["id_label"] = id_label

    import json

    with open(alleyPath) as f:
        alleys = json.load(f)["alleys"]
        g.graph["alleys"] = [
            [
                g.graph["label_id"][str(n)] if str(n) in g.graph["label_id"] else "NA"
                for n in alley
            ]
            for alley in alleys
        ]

    return g


def calcPoliceGraph(g: nx.Graph):
    # equavlent graph from police, no spots
    # for each spot(S) edge(u_i,s) connect u_i, u_j with an edge , remove spot(S) and all its edges
    pg = g.copy()
    spots = []
    for n in pg.nodes:
        if pg.nodes[n]["type"] == NodeType.spot:
            neighbors = list(nx.neighbors(pg, n))
            for i in range(0, len(neighbors) - 1):
                for j in range(i + 1, len(neighbors)):
                    pg.add_edge(neighbors[i], neighbors[j], weight=0)
            spots.append(n)
    pg.remove_nodes_from(spots)

    # now all crossings 2 steps away should be connected as well as it still count as one police move
    twoStepEdges = []
    for n in pg.nodes:
        for u in list(nx.neighbors(pg, n)):
            for v in list(nx.neighbors(pg, u)):
                twoStepEdges.append((n, v))

    for u, v in twoStepEdges:
        pg.add_edge(u, v)

    for u, v in pg.edges:
        pg[u][v]["capacity"] = 1
        pg.edges[u, v]["points"] = []
    return pg


def calcJackGraph(g: nx.Graph):
    # find adjacent spot nodes and connect them directly, remove all crossing
    pg = g.copy()

    crossings = []
    for n in pg.nodes:
        if pg.nodes[n]["type"] != NodeType.spot:
            crossings.append(n)
        else:
            for adj in gt.findAdjacentSpots(pg, n):
                pg.add_edge(n, adj)

    pg.remove_nodes_from(crossings)

    for u, v in pg.edges:
        pg[u][v]["capacity"] = 1
        pg.edges[u, v]["points"] = []
    return pg


def getGraphAsJson(g: nx.Graph, ignorePoints=True):
    nodes = [
        {
            "id": n,
            "type": NodeType(g.nodes[n]["type"]).value,
            "label": g.nodes[n]["label"],
            "x": float(g.nodes[n]["x"]),
            "y": float(g.nodes[n]["y"]),
            "marked": g.nodes[n]["marked"],
        }
        for n in g.nodes
    ]
    edges = [
        {
            "source": u,
            "target": v,
            "points": [] if ignorePoints else g.edges[u, v]["points"],
        }
        for (u, v) in g.edges
    ]
    path = []
    return {"nodes": nodes, "links": edges, "path": path}


def getPathAsJson(path):
    return [{"source": u, "target": v} for u, v in nx.utils.pairwise(path)]


def readEdgePaths(gzxmlFilePath):
    import xml.etree.ElementTree as ET
    import gzip

    ns = {
        "y": "http://www.yworks.com/xml/graphml",
        "ns": "http://graphml.graphdrawing.org/xmlns",
    }

    with gzip.open(gzxmlFilePath) as f:
        tree = ET.parse(f)
        root = tree.getroot()
        graph = root.findall("ns:graph", ns)[0]
        edges = {}
        for edge in graph.findall("ns:edge", ns):
            id = edge.get("id")
            e = {}
            e["source"] = edge.get("source")
            e["target"] = edge.get("target")
            e["points"] = []
            path = edge.find(".//y:Path", ns)

            for point in path.findall(".//y:Point", ns):
                e["points"].append({"x": point.get("x"), "y": point.get("y")})

            edges[id] = e

    return edges

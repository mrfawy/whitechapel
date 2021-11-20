import networkx as nx
import GraphTraversal as gt
import os


def nodeLabeltoIdx(g, label):
    return [x for x in g.nodes() if g.nodes[x]['label'] == label][0]


def loadGraph(graphPath="./board/board.graphml.gz", alleyPath="./board/alley.json"):
    g = nx.read_graphml(graphPath)
    g = g.to_undirected()
    for v in g.nodes():
        g.nodes[v]['type'] = 'crossing' if g.nodes[v]['shape_type'] == 'diamond' else 'spot'
        if g.nodes[v]['label'].startswith("x") or g.nodes[v]['label'].startswith("y"):
            g.nodes[v]['label'] = g.nodes[v]['label'][1:]
            g.nodes[v]['marked'] = True
        else:
            g.nodes[v]['marked'] = False

    for u, v in g.edges:
        g[u][v]['capacity'] = 1
    label_id = {}
    id_label = {}
    for v in g.nodes():
        if g.nodes[v]['label'].strip():
            label_id[g.nodes[v]['label']] = v
            id_label[v] = g.nodes[v]['label']

    g.graph['label_id'] = label_id
    g.graph['id_label'] = id_label

    import json
    with open(alleyPath) as f:
        alleys = json.load(f)['alleys']
        g.graph['alleys'] = [[g.graph['label_id'][str(n)] if str(n) in g.graph['label_id'] else 'NA'
                              for n in alley] for alley in alleys]

    return g


def calcPoliceGraph(g: nx.Graph):
    # equavlent graph from police, no spots
    # for each spot(S) edge(u_i,s) connect u_i, u_j with an edge , remove spot(S) and all its edges
    pg = g.copy()
    for u, v in pg.edges:
        pg[u][v]['capacity'] = 1
    spots = []
    for n in pg.nodes:
        if(pg.nodes[n]['type'] == 'spot'):
            neighbors = list(nx.neighbors(pg, n))
            for i in range(0, len(neighbors)-1):
                for j in range(i+1, len(neighbors)):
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
    return pg


def calcJackGraph(g: nx.Graph):
    # find adjacent spot nodes and connect them directly, remove all crossing
    pg = g.copy()
    for u, v in pg.edges:
        pg[u][v]['capacity'] = 1

    crossings = []
    for n in pg.nodes:
        if(pg.nodes[n]['type'] != 'spot'):
            crossings.append(n)
        else:
            for adj in gt.findAdjacentSpots(pg, n):
                pg.add_edge(n, adj)

    pg.remove_nodes_from(crossings)
    return pg


def getGraphAsJson(g: nx.Graph):
    nodes = [{"id": n, "type": g.nodes[n]['type'], "label": g.nodes[n]
             ['label'], "x": float(g.nodes[n]['x']), "y": float(g.nodes[n]['y']),
             "marked":g.nodes[n]['marked']} for n in g.nodes]
    edges = [{"source": u, "target": v} for (u, v) in g.edges]
    path = []
    return {
        "nodes": nodes,
        "links": edges,
        "path": path

    }


def getPathAsJson(path):
    return [{"source": u, "target": v} for u, v in nx.utils.pairwise(path)]

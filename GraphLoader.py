import networkx as nx
import os


def loadGraph(graphPath="./board/board.graphml.gz", alleyPath="./board/alley.json"):
    g = nx.read_graphml(graphPath)
    g = g.to_undirected()
    for v in g.nodes():
        g.nodes[v]['type'] = 'crossing' if g.nodes[v]['shape_type'] == 'diamond' else 'spot'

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
        #g.graph['alleys']=[labelstoIds(label_id,alley) for alley in alleys]

    return g

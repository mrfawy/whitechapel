import matplotlib.pyplot as plt
import matplotlib
import networkx as nx
def plot(g):
    labels={}
    for v in g.nodes():
        labels[v]=g.nodes[v]['label']

    node_shape=["o" if g.nodes[x]['shape_type']=='ellipse' else "d" for x in g.nodes()]


    node_color=["#1f78b4" if g.nodes[x]['shape_type']=='ellipse' else "#000000" for x in g.nodes()]

    pos={}
    for v in g.nodes():
        pos[v]=[float(g.nodes[v]['x']),float(g.nodes[v]['y'])*-1]

    nx.draw_networkx(g,pos=pos,labels=labels,node_color=node_color)
    plt.show()

g=nx.read_graphml("./board/board.graphml.gz")
for v in g.nodes():
    print(g.nodes[v])

plot(g)

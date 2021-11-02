import matplotlib.pyplot as plt
import matplotlib
import networkx as nx
from collections import deque
def getLabels(g,nodes=None):
    if not nodes:
        nodes=g.nodes
    return [g.nodes[v]['label'] for v in nodes]

def plot(g):
    labels={}
    for v in g.nodes():
        labels[v]=g.nodes[v]['label']

    node_shape=["o" if g.nodes[x]['shape_type']=='ellipse' else "d" for x in g.nodes()]

    node_color=[nodeToColor(g,v) for v in g.nodes()]


    pos={}
    for v in g.nodes():
        pos[v]=[float(g.nodes[v]['x']),float(g.nodes[v]['y'])*-1]

    nx.draw_networkx(g,pos=None,labels=labels,node_color=node_color)
    plt.show()
def nodeToColor(g,nodeIdx):
    v=g.nodes[nodeIdx]
    if 'jack' in v:
        return "#FF78b4" 
    elif v['type']=="crossing":
        return "#000000"
    else:
        return "#1f78b4"

def nodeLabeltoIdx(g,label):
    return [x for x in g.nodes() if g.nodes[x]['label']==label][0]
def isCrossing(g,nodeIdx):
    return g.nodes[nodeIdx]['type']=='crossing'

def jackNextFrom(g,nodeIdx):
    q=deque()
    q.extend(list(nx.neighbors(g,nodeIdx)))

    visited=[nodeIdx]
    res=[]
    while q:
        x=q.popleft()
        visited.append(x)
        if isCrossing(g,x):
            adj=list(nx.neighbors(g,x))
            for v in adj:
                if v not in visited:
                    q.append(v)
        else :
            res.append(x)
    return res

g=nx.read_graphml("./board/board.graphml.gz")
for v in g.nodes():
    g.nodes[v]['type']='crossing' if g.nodes[v]['shape_type']=='diamond' else 'spot'

for v in g.nodes():
    print({v:g.nodes[v]})


reachable=jackNextFrom(g,nodeLabeltoIdx(g,'113'))
for v in reachable:
    g.nodes[v]['jack']=True
print(getLabels(g,reachable))

plot(g)


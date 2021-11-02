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

    nx.draw_networkx(g,pos=pos,labels=labels,node_color=node_color)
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

def updateCandidatePaths(g,paths):
    res=[]
    for p in paths:
        for v in jackNextFrom(g,p[-1]):
            res.append(p[:] + [v])
    return res



#count top spots that could have been visited in candidate paths
def calcCriticalSpots(paths,limit=1):
    res={}
    for p in paths:
        for v in p:
            if v in res:
                res[v]=res[v]+1
            else:
                res[v]=1
    return res


def getCandidateLastSpots(paths):
    return list(set([p[-1] for p in paths ]))

def searchSpot(nodeIdx,candidatePaths,hasClue=False):
    if hasClue:
        return [ p for p in candidatePaths if nodeIdx in p]
    #rempve all paths that has nodeIdx 
    else:
        return [ p for p in candidatePaths if nodeIdx not in p]



g=nx.read_graphml("./board/board.graphml.gz")
for v in g.nodes():
    g.nodes[v]['type']='crossing' if g.nodes[v]['shape_type']=='diamond' else 'spot'

for v in g.nodes():
    print({v:g.nodes[v]})


reachable=jackNextFrom(g,nodeLabeltoIdx(g,'113'))
#for v in reachable:
#    g.nodes[v]['jack']=True
print(getLabels(g,reachable))

one=nodeLabeltoIdx(g,'1')
paths=updateCandidatePaths(g,[[one]])
for i in range(3):
    paths=updateCandidatePaths(g,paths)
print(paths)
print("========================")
print(getLabels(g,getCandidateLastSpots(paths)))
print(calcCriticalSpots(paths))

for v in getCandidateLastSpots(paths):
    g.nodes[v]['jack']=True
plot(g)


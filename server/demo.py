import matplotlib.pyplot as plt
import networkx as nx
from networkx.algorithms.flow import shortest_augmenting_path
from Game import Game
import GraphLoader as gl
# game = Game("123", gl.loadGraph())

# game.startMove('I')
# game.addKill('n0')
# game.moveStep(isCoach=True)


# G = gl.calcJackGraph(gl.loadGraph())
G = gl.loadGraph()
for u, v in G.edges:
    G[u][v]['capacity'] = 1
# a = nx.minimum_cut(G, s, t)

# nx.draw(G, with_labels=True)

# plt.show()

# 3.16.4 K-node-cutsets
print(list(nx.all_node_cuts(G)))

s = 'n0'
t = 'n74'

print(nx.minimum_cut(G, s, t))
print("="*20)
print(nx.minimum_node_cut(G, s, t, flow_func=shortest_augmenting_path))
print("="*20)
print(nx.algorithms.connectivity.minimum_st_node_cut(G, s, t))
print("="*20)

print("XXXXXXX")
print(nx.minimum_edge_cut(G, s, t))
print("="*20)
print(nx.algorithms.connectivity.minimum_st_edge_cut(G, s, t))

# 3.16.7 Flow-based Minimum Cuts
# 3.16.8 Stoer-Wagner minimum cut
# 3.29.1 Maximum Flow: networkx.algorithms.flow.minimum_cut

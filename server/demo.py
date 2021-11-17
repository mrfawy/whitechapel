import matplotlib.pyplot as plt
import networkx as nx

G = nx.Graph()
G.add_edges_from([
    (1, 5), (1, 2),
    (5, 2), (5, 4),
    (2, 5), (2, 3),
    (4, 3), (4, 6)
])

H = nx.DiGraph(G)
nx.draw(H, with_labels=True)  # networkx draw()
plt.savefig("x.png")

print(list(nx.bfs_successors(H, 1)))

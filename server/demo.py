# import matplotlib.pyplot as plt
# import networkx as nx

# G = nx.Graph()
# G.add_edges_from([
#     (0, 1), (0, 2), (0, 3),
#     (1, 3),
#     (2, 3)
# ])

# H = nx.DiGraph(G)
# nx.draw(H, with_labels=True)  # networkx draw()
# plt.show()
# plt.savefig("x.png")

# # print(list(nx.bfs_successors(H, 1)))


# def countNumPathsPossiblAtKSteps(g: nx.DiGraph, u, k):
#     # A Dynamic programming based function to count walks from u to v with k edges
#     # REF:https://www.geeksforgeeks.org/count-possible-paths-source-destination-exactly-k-edges/

#     # v is node name in g , idx is just the iterator for the DP loop
#     idx_v = list(g.nodes)
#     v_idx = {}
#     for i in range(len(idx_v)):
#         v_idx[idx_v[i]] = i
#     V = len(idx_v)

#     # Table to be filled up using DP.  The value count[i][j][e] will store count of possible walks # from i to j with exactly k edges
#     count = [[[0 for k in range(k + 1)]
#               for i in range(V)]
#              for j in range(V)]

#     # Loop for number of edges from 0 to k
#     for e in range(0, k + 1):
#         # For Source
#         for i in range(V):
#             # For Desitination
#             for j in range(V):
#                 # From base cases
#                 if (e == 0 and i == j):
#                     count[i][j][e] = 1
#                 if (e == 1 and g.has_edge(idx_v[i], idx_v[j])):
#                     count[i][j][e] = 1

#                 # Go to adjacent only when number
#                 # of edges is more than 1
#                 if (e > 1):
#                     for a in nx.neighbors(g, idx_v[i]):
#                         count[i][j][e] += count[v_idx[a]][j][e - 1]

#     # return number of paths to each node v startting from u using k edges
#     res = {}
#     for n in g.nodes:
#         res[n] = count[v_idx[u]][v_idx[n]][k]
#     return res


# print(countNumPathsPossiblAtKSteps(H, 1, 3))

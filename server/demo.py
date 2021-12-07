import statistics as ss
import uuid
import pickle
import redis
import GraphLoader as gl
from Game import Game
import networkx as nx
r = redis.Redis()

g = gl.loadGraph()
gJack: nx.Graph = gl.calcJackGraph(g)
gPolice = gl.calcPoliceGraph(g)

dJack = [d for n, d in gJack.degree()]
dPolice = [d for n, d in gPolice.degree()]

print(f"jack:{ss.median(dJack)} , police:{ss.median(dPolice)}")

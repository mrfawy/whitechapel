import uuid
import pickle
import redis
import GraphLoader as gl
from Game import Game
r = redis.Redis()


v = len(gl.calcPoliceGraph(gl.loadGraph()).nodes)
print(v)
print(5**v)
"""
(n1,n2,n3,n4,n5) -> ()
"""

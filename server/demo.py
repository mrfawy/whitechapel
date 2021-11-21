import uuid
import pickle
import redis
import GraphLoader as gl
from Game import Game
r = redis.Redis()


id = f"game:{uuid.uuid4()}"
game = Game(id, gl.loadGraph())
game.addKill("n0")
game.moveStep()
game.advanceNight()

r.set(id, pickle.dumps(game))

gg: Game = pickle.loads(r.get(id))
print(gg.getGameSate())

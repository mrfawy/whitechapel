from Game import Game
import GraphLoader as gl
game = Game("123", gl.loadGraph())

game.startMove('I')
game.addKill('n0')
game.moveStep(isCoach=True)
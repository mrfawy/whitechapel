from Game import Game
import GraphLoader as gl
game = Game("123", gl.loadGraph())

game.advanceNight()

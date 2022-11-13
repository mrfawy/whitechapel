import networkx as nx
import GraphLoader as gl
from Game import Game
from GameStateType import GameStateType

def testInit():
    game = Game("id", gl.loadGraph(), policeCount=5)
    assert game.getGameSate()["turn"]=="jack"
    assert game.currentState.matches(GameStateType.START_MOVE_STATE)


def testAfterPlaceKill():
    game = Game("id", gl.loadGraph(), policeCount=5)
    assert game.currentState.matches(GameStateType.START_MOVE_STATE)

    game.currentState.startMove("V")
    assert game.currentState.isDone()
    game.changeState(game.currentState.getNextState())

    assert game.currentState.matches(GameStateType.CORPSE_ON_SIDE_WALK)
    game.currentState.placeKill("n40")
    assert "n40" in game.gJack.nodes
    assert "n40" in game.navGraph.nodes
    assert "n40" in game.kills
    assert game.currentState.isDone()


def testAfterPlacePolice():
    game = Game("id", gl.loadGraph(), policeCount=5)
    game.currentState.startMove("V")
    game.changeState(game.currentState.getNextState())

    game.currentState.placeKill("n40")
    game.changeState(game.currentState.getNextState())

    assert game.currentState.matches(GameStateType.ALARM_WHISTLES)
    policeStart= [ "n162", "n151", "n103", "n15", "n200", ]  # later place police randomly
    for f in policeStart:
        game.currentState.placePolice(f)
        
    assert game.currentState.isDone()

    
def testAfterFirstStep():
    game = Game("id", gl.loadGraph(), policeCount=5)
    game.currentState.startMove("V")
    game.changeState(game.currentState.getNextState())

    game.currentState.placeKill("n40")
    game.changeState(game.currentState.getNextState())

    policeStart= [ "n162", "n151", "n103", "n15", "n200" ]  # later place police randomly
    for f in policeStart:
        game.currentState.placePolice(f)
    game.changeState(game.currentState.getNextState())

    assert game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT)
    game.currentState.nextNormal()
    assert game.currentState.isDone()


def testGetCandidate():
    game = Game("id", gl.loadGraph(), policeCount=5)
    game.currentState.startMove("V")
    game.changeState(game.currentState.getNextState())

    game.currentState.placeKill("n40")
    game.changeState(game.currentState.getNextState())

    policeStart= [ "n162", "n151", "n103", "n15", "n200" ]  # later place police randomly
    for f in policeStart:
        game.currentState.placePolice(f)
    game.changeState(game.currentState.getNextState())

    game.currentState.nextNormal()
    assert game.currentState.isDone()

    assert len(game.getCandidates())==len(game.navGraph.nodes)-len(game.kills)
    candidateNodes=[c["node"] for c in game.getCandidates()]
    for m in list(nx.neighbors(game.navGraph, "n40")): #adj to kill
        assert m in candidateNodes
        

def test_getMovesLeft():
    #starting from delayed move , the first V
    game = Game("id", gl.loadGraph(), policeCount=5)
    game.currentState.startMove("V")
    game.changeState(game.currentState.getNextState())

    assert game.getMovesLeft()==19


    game.currentState.placeKill("n40")
    game.changeState(game.currentState.getNextState())

    policeStart= [ "n162", "n151", "n103", "n15", "n200" ]  
    for f in policeStart:
        game.currentState.placePolice(f)
    game.changeState(game.currentState.getNextState())

    assert game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT)
    game.currentState.nextNormal()

    assert game.getMovesLeft()==18

def test_getMovesLeft2():
    #starting without delay, move 1
    game = Game("id", gl.loadGraph(), policeCount=5)

    game.currentState.startMove("1")
    game.changeState(game.currentState.getNextState())

    assert game.getMovesLeft()==14


    game.currentState.placeKill("n40")
    game.changeState(game.currentState.getNextState())

    policeStart= [ "n162", "n151", "n103", "n15", "n200" ]  
    for f in policeStart:
        game.currentState.placePolice(f)
    game.changeState(game.currentState.getNextState())

    assert game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT)
    game.currentState.nextNormal()

    assert game.getMovesLeft()==13

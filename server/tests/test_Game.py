from Game import Game
from components.track.ActiveActorTracker import Actor
from events.GameEvent import ActorType
from fsm.CluesAndSuspicion import CluesAndSuspicion
from fsm.EscapeTheNight import EscapeTheNight
from fsm.GameEndState import GameEndState
from fsm.HuntingTheMonster import HuntingTheMonster
import random


def getPolice():
    return [
        ActorType.police_1,
        ActorType.police_2,
        ActorType.police_3,
        ActorType.police_4,
        ActorType.police_5,
    ]


def test_round_jackLose():
    game = Game()
    game.reset()
    while not game.trackingFacade.isLastMove():
        assert isinstance(game.fsm.currentState, EscapeTheNight)
        assert game.trackingFacade.getActiveActor().actorType == ActorType.jack
        actor = Actor(actorType=ActorType.jack)
        game.fsm.processCmd(random.choice(game.fsm.getAvailableCommands(actor)), actor)

        assert isinstance(game.fsm.currentState, HuntingTheMonster)
        for p in getPolice():
            assert isinstance(game.fsm.currentState, HuntingTheMonster)
            assert game.trackingFacade.getActiveActor().actorType == p
            actor = Actor(actorType=p)
            game.fsm.processCmd(
                random.choice(game.fsm.getAvailableCommands(actor)), actor
            )

        assert isinstance(game.fsm.currentState, CluesAndSuspicion)
        for p in getPolice():
            assert isinstance(game.fsm.currentState, CluesAndSuspicion)
            assert game.trackingFacade.getActiveActor().actorType == p
            while game.trackingFacade.getActiveActor().actorType == p:
                actor = Actor(actorType=p)
                assert isinstance(game.fsm.currentState, CluesAndSuspicion)
                cmds = game.fsm.getAvailableCommands(actor)
                game.fsm.processCmd(cmds[0], actor)  # search

    # one last move jack
    assert isinstance(game.fsm.currentState, EscapeTheNight)
    assert game.trackingFacade.getActiveActor().actorType == ActorType.jack
    actor = Actor(actorType=ActorType.jack)
    game.fsm.processCmd(random.choice(game.fsm.getAvailableCommands(actor)), actor)
    assert isinstance(game.fsm.currentState, GameEndState)

from Game import Game
from events.GameEvent import ActorType
from fsm.CluesAndSuspicion import CluesAndSuspicion
from fsm.EscapeTheNight import EscapeTheNight
from fsm.Hell import Hell
from fsm.HuntingTheMonster import HuntingTheMonster
from fsm.Level1State import Level1State
import random


def getPolice():
    return [
        ActorType.police_1,
        ActorType.police_2,
        ActorType.police_3,
        ActorType.police_4,
        ActorType.police_5,
    ]


def test_round():
    game = Game()
    game.reset()
    while (
        not game.trackingFacade.isLastMove() and not game.trackingFacade.isLastNight()
    ):
        assert isinstance(game.fsm.currentState, EscapeTheNight)
        assert game.trackingFacade.getActiveActor().actorType == ActorType.jack
        game.fsm.processCmd(random.choice(game.fsm.getAvailableCommands()))

        assert isinstance(game.fsm.currentState, HuntingTheMonster)
        for p in getPolice():
            assert isinstance(game.fsm.currentState, HuntingTheMonster)
            assert game.trackingFacade.getActiveActor().actorType == p
            game.fsm.processCmd(random.choice(game.fsm.getAvailableCommands()))

        assert isinstance(game.fsm.currentState, CluesAndSuspicion)
        for p in getPolice():
            assert isinstance(game.fsm.currentState, CluesAndSuspicion)
            assert game.trackingFacade.getActiveActor().actorType == p
            while game.trackingFacade.getActiveActor().actorType == p:
                game.fsm.processCmd(game.fsm.getAvailableCommands()[0])  # search
    assert game.trackingFacade.getNight() == 4

"""The event log reads the game's own events, in the order they happen."""

import random

from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import ReportJackEscape
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.game import Game
from whitechapel.env.testing.actors import actingActor, activeActor
from whitechapel.play.event_log import EventLog
from whitechapel.play.log_line import LogLine


def test_jacks_escape_is_logged_before_the_next_night():
    game = Game(options=GameOptions(setupEntered=True, jackReported=True))
    log = EventLog(game)
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    setup = NightSetup(police=tuple(hell.policeCrossings()[:5]), murders=tuple(hell.murderSpots()[:1]), timeOfCrime=3)
    game.fsm.processCmd(setup, actingActor(game.trackingFacade))
    game.fsm.processCmd(ReportJackEscape(), activeActor(game.trackingFacade))
    texts = [line.text for line in log.lines]
    assert texts.index("Jack declares his escape") < texts.index("--- night 2 ---")


def test_each_line_says_whose_it_is():
    random.seed(1)
    game = Game()  # a random setup: the crime scene is already on the board
    log = EventLog(game)
    assert log.lines[0] == LogLine("--- night 1 ---")
    assert log.lines[1].actor == ActorType.jack and log.lines[1].text.startswith("Crime scene at spot ")
    jack = activeActor(game.trackingFacade)
    game.fsm.processCmd(game.fsm.getAvailableCommands(jack)[0], jack)
    officer = activeActor(game.trackingFacade)
    game.fsm.processCmd(game.fsm.getAvailableCommands(officer)[0], officer)
    assert log.lines[-2].actor == ActorType.jack and log.lines[-2].text.startswith("Jack moves to spot ")
    assert log.lines[-1] == LogLine("Officer 1 moves", ActorType.police_1)

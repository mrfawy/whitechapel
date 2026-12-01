"""The event log reads the game's own events, in the order they happen."""

from commands.game_commands import NightSetup
from commands.jack_commands import ReportJackEscape
from fsm.game_options import GameOptions
from game import Game
from ui.event_log import EventLog


def test_jacks_escape_is_logged_before_the_next_night():
    game = Game(options=GameOptions(setupEntered=True, jackReported=True))
    log = EventLog(game)
    hell = game.fsm.currentState
    setup = NightSetup(police=tuple(hell.policeCrossings()[:5]), murders=tuple(hell.murderSpots()[:1]), timeOfCrime=3)
    game.fsm.processCmd(setup, game.trackingFacade.getActiveActor())
    game.fsm.processCmd(ReportJackEscape(), game.trackingFacade.getActiveActor())
    texts = [text for text, _ in log.lines]
    assert texts.index("Jack declares his escape") < texts.index("--- night 2 ---")

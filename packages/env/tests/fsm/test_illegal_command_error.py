"""An illegal command raises IllegalCommandError, with the legal options, in every phase,
and leaves the game as it was (doc/guidelines.md, The engine)."""

import pytest

from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.present import present
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import DeclareEscape, MoveJackNormal, ReportJackStuck
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.game import Game
from whitechapel.env.testing.actors import actingActor, activeActor

ENTERED = GameOptions(setupEntered=True)
REPORTED = GameOptions(setupEntered=True, jackReported=True)
JACK = Actor(actorType=ActorType.jack)


def act(game: Game, cmd):
    game.fsm.processCmd(cmd, actingActor(game.trackingFacade))


def legal(game: Game) -> list:
    return game.fsm.getAvailableCommands(actingActor(game.trackingFacade))


def enterSetup(game: Game):
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    act(
        game,
        NightSetup(
            police=tuple(hell.policeCrossings()[:5]),
            murders=tuple(hell.murderSpots()[: hell.murderCount()]),
            timeOfCrime=3,
            hideout=game.graphFacade.getPossibleHideouts()[0] if hell.needsHideout() else None,
        ),
    )


def gameAt(phase: type, options: GameOptions = ENTERED) -> Game:
    """A game with an entered setup, played on until `phase`: Jack moves, the officers stay put."""
    game = Game(options=options)
    enterSetup(game)
    for _ in steps():
        state = game.fsm.currentState
        if isinstance(state, phase):
            return game
        tf = game.trackingFacade
        if isinstance(state, HuntingTheMonster):
            officer = activeActor(tf)
            act(game, MovePolice(officer, present(tf.getPoliceLocation(officer))))
        else:
            act(game, legal(game)[0])
    raise AssertionError(f"never reached {phase.__name__}")


def refused(game: Game, cmd, actor=None) -> IllegalCommandError:
    """Play an illegal command: it raises, with what is legal, and nothing changes."""
    before = (game.fsm.currentState, game.trackingFacade.getActiveActor(), game.trackingFacade.getMove())
    with pytest.raises(IllegalCommandError) as e:
        game.fsm.processCmd(cmd, actor or actingActor(game.trackingFacade))
    assert e.value.cmd == cmd
    assert (game.fsm.currentState, game.trackingFacade.getActiveActor(), game.trackingFacade.getMove()) == before
    return e.value


def test_an_illegal_setup_raises_with_what_it_breaks():
    game = Game(options=ENTERED)
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    setup = NightSetup(police=(), murders=(), timeOfCrime=9)
    e = refused(game, setup, JACK)
    assert e.why == "; ".join(hell.setupErrors(setup)) and e.legal == []


def test_a_move_during_the_setup_raises():
    game = Game(options=ENTERED)
    spot = game.graphFacade.getAllSpots()[0]
    assert refused(game, MoveJackNormal(spot), JACK).legal == []


def test_an_illegal_jack_move_raises_with_his_legal_moves():
    game = gameAt(EscapeTheNight)
    jack = present(game.trackingFacade.getJackLoc())
    away = next(s for s in game.graphFacade.getAllSpots() if s not in game.graphFacade.getAdjSpots(jack))
    e = refused(game, MoveJackNormal(away))
    assert e.legal == legal(game) and e.legal


def test_declaring_away_from_the_hideout_raises():
    game = gameAt(EscapeTheNight)
    refused(game, DeclareEscape())


def test_a_report_for_a_known_jack_raises():
    game = gameAt(EscapeTheNight)
    refused(game, ReportJackStuck())


def test_jack_moving_on_the_polices_turn_raises():
    game = gameAt(HuntingTheMonster)
    spot = game.graphFacade.getAllSpots()[0]
    assert refused(game, MoveJackNormal(spot), JACK).legal == []


def test_an_illegal_police_move_raises_with_the_officers_legal_moves():
    game = gameAt(HuntingTheMonster)
    tf = game.trackingFacade
    officer = activeActor(tf)
    far = next(c for c in game.graphFacade.getAllCrossings() if MovePolice(officer, c) not in legal(game))
    e = refused(game, MovePolice(officer, far))
    assert e.legal == legal(game) and e.legal


def test_a_search_out_of_reach_raises():
    game = gameAt(CluesAndSuspicion)
    tf = game.trackingFacade
    officer = activeActor(tf)
    reach = {c.at for c in legal(game) if isinstance(c, PoliceSearch)}
    far = next(s for s in game.graphFacade.getAllSpots() if s not in reach)
    refused(game, PoliceSearch(officer, far))
    refused(game, PoliceArrest(officer, far))


def test_a_reported_search_without_its_result_raises():
    game = gameAt(CluesAndSuspicion, REPORTED)
    search = next(c for c in legal(game) if isinstance(c, PoliceSearch))
    assert "needs its result" in refused(game, search).why


def test_any_command_after_the_game_raises():
    game = gameAt(CluesAndSuspicion, REPORTED)
    officer = activeActor(game.trackingFacade)
    arrest = next(c for c in legal(game) if isinstance(c, PoliceArrest))
    arrest.arrested = True  # the mirrored Jack was there
    act(game, arrest)
    assert isinstance(game.fsm.currentState, GameEndState)
    assert game.fsm.getAvailableCommands(officer) == []
    assert refused(game, arrest, officer).why == "the game is over"

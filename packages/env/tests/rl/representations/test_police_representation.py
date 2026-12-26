"""The police's own representation (env/rl/representations/police_representation.py)
reads only their view: what Jack hides doesn't reach it, and only the critic sees it."""

import numpy as np

from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import MoveJackNormal
from whitechapel.env.engine import Engine
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.rl.board_encoding import encoding
from whitechapel.env.rl.representations.police_critic import hiddenTruth
from whitechapel.env.rl.representations.police_representation import PoliceRepresentation
from whitechapel.env.rl.turn_view import TurnView
from whitechapel.env.rl.views.police_view import PoliceView
from whitechapel.env.testing.actors import actingActor


def setUp(hideout: int) -> Engine:
    """A game whose first night is set up as the table enters it, Jack's hideout the `hideout`th he may take."""
    game = Engine(seed=0, mode=GameMode.enteredSetup)
    hell = game.fsm.currentState
    if not isinstance(hell, Hell):
        raise TypeError(f"a new game waits on its setup, not {type(hell).__name__}")
    setup = NightSetup(
        police=tuple(hell.policeCrossings()[:5]),
        murders=tuple(hell.murderSpots()[: hell.murderCount()]),
        timeOfCrime=3,
        hideout=game.graphFacade.possibleHideouts()[hideout],
    )
    game.fsm.processCmd(setup, actingActor(game.trackingFacade))
    return game


def walked(game: Engine, which: int) -> Engine:
    """The game after Jack's `which`th normal move from where he stands."""
    commands = TurnView(game, encoding()).legalCommands().values()
    move = [command for command in commands if isinstance(command, MoveJackNormal)][which]
    game.fsm.processCmd(move, actingActor(game.trackingFacade))
    return game


def assertSameToThePolice(games: tuple[Engine, Engine], truth: str) -> None:
    """Both games give the police the same observation, and their critic two truths."""
    police = [PoliceRepresentation().observation(PoliceView(game)) for game in games]
    assert police[0].keys() == police[1].keys()
    assert all(np.array_equal(police[0][key], police[1][key]) for key in police[0])
    truths = [hiddenTruth(game)[truth] for game in games]  # which their critic sees
    assert not np.array_equal(truths[0], truths[1])


def test_two_games_that_differ_only_in_jacks_hideout_look_the_same_to_the_police():
    assertSameToThePolice((setUp(0), setUp(1)), "hideout")


def test_two_games_that_differ_only_in_where_jack_walked_look_the_same_to_the_police():
    assertSameToThePolice((walked(setUp(0), 0), walked(setUp(0), 1)), "jack_location")

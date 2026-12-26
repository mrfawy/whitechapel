"""The police's own representation (env/rl/representations/police_representation.py)
reads only their view: what Jack hides doesn't reach it, and only the critic sees it."""

import numpy as np

from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.engine import Engine
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.rl.representations.police_critic import hiddenTruth
from whitechapel.env.rl.representations.police_representation import PoliceRepresentation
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


def test_two_games_that_differ_only_in_jacks_hideout_look_the_same_to_the_police():
    games = setUp(0), setUp(1)
    police = [PoliceRepresentation().observation(PoliceView(game)) for game in games]
    assert police[0].keys() == police[1].keys()
    assert all(np.array_equal(police[0][key], police[1][key]) for key in police[0])
    truths = [hiddenTruth(game) for game in games]  # which their critic sees
    assert not np.array_equal(truths[0]["hideout"], truths[1]["hideout"])

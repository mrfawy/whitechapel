"""A night's random setup (rulebook pp. 10-12, 21; doc/rl-review.md G5, G7)."""

import random

import pytest

from components.graph.graph_facade import GraphFacade
from fsm.escape_the_night import EscapeTheNight
from fsm.hell import Hell
from fsm.level_config import LevelConfig
from tests.engine import Engine


def setUp(engine, **night) -> Hell:
    """Enter the night's setup with these rules; the random setup applies at once."""
    hell = Hell(engine.ee, engine.tf, engine.gf, LevelConfig(availableCoachMoves=1, availableAlleyMoves=1, **night))
    engine.fsm.switchToState(hell)
    return hell


def test_night_one_puts_the_officers_on_yellow_and_jack_on_red(engine, gf, tf, fsm):
    setUp(engine)
    assert len(tf.getAllPoliceLocations()) == 5
    assert all(loc in gf.getYellowCrossings() for loc in tf.getAllPoliceLocations())
    assert tf.getJackLoc() in gf.getRedSpots()
    assert isinstance(fsm.currentState, EscapeTheNight)


def test_no_murder_on_a_prior_crime_scene(engine, gf, tf):  # "corpse on the sidewalk"
    priorKills = random.sample(gf.getRedSpots(), 3)
    setUp(engine, priorKillLocations=tuple(priorKills))
    assert tf.getJackLoc() in gf.getRedSpots() and tf.getJackLoc() not in priorKills


def test_later_nights_start_some_officers_where_they_ended(engine, gf, tf):  # "alarm whistles"
    yellow = gf.getYellowCrossings()
    assert len(yellow) == 7
    priorPolice = random.sample([loc for loc in gf.getAllCrossings() if loc not in yellow], 5)
    setUp(engine, priorPoliceLocations=tuple(priorPolice))
    assert len(tf.getAllPoliceLocations()) == 5
    assert any(loc in priorPolice for loc in tf.getAllPoliceLocations())


def test_later_night_police_never_share_a_crossing():  # G7
    yellow = GraphFacade().getYellowCrossings()
    for _ in range(50):
        engine = Engine.new()
        prior = random.sample(yellow, 5)  # officers ended last night on 5 yellow crossings
        setUp(engine, priorPoliceLocations=tuple(prior))
        locs = [loc.id for loc in engine.tf.getAllPoliceLocations()]
        assert len(set(locs)) == 5, f"shared crossing: {locs}"
        assert set(locs) <= {loc.id for loc in yellow}


@pytest.mark.parametrize("weights,start", [([1, 0, 0, 0, 0], 4), ([0, 0, 0, 0, 1], 0)])
def test_time_of_the_crime_follows_the_weights(engine, tf, weights, start):  # G5
    setUp(engine, timeOfCrimeWeights=tuple(weights))
    assert tf.getMove() == start

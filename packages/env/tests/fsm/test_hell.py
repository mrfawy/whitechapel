"""A night's random setup (rulebook pp. 10-12, 21)."""

import random

import pytest

from packages.env.tests.engine_parts import EngineParts
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.night_rules import NightRules
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.night import Night


def setUp(engine, **night) -> Hell:
    """Enter the night's setup with these rules; the random setup applies at once."""
    rules = Night(0, NightRules(coachMoves=1, alleyMoves=1), **night)
    hell = Hell(engine.events, engine.trackingFacade, engine.graphFacade, rules, engine.rng)
    engine.fsm.switchToState(hell)
    return hell


def test_night_one_puts_the_officers_on_yellow_and_jack_on_red(engine, graphFacade, trackingFacade, fsm):
    setUp(engine)
    assert len(trackingFacade.policeLocations()) == 5
    assert all(loc in graphFacade.yellowCrossings() for loc in trackingFacade.policeLocations())
    assert trackingFacade.jackLocation() in graphFacade.redSpots()
    assert isinstance(fsm.currentState, EscapeTheNight)


def test_no_murder_on_a_prior_crime_scene(engine, graphFacade, trackingFacade):  # "corpse on the sidewalk"
    priorKills = random.sample(graphFacade.redSpots(), 3)
    setUp(engine, priorMurders=tuple(priorKills))
    assert trackingFacade.jackLocation() in graphFacade.redSpots() and trackingFacade.jackLocation() not in priorKills


def test_later_nights_keep_at_least_three_officers_where_they_ended_the_rest_on_free_yellow():
    """Rulebook p. 11: five Patrol tokens go where the officers ended, two on
    yellow crossings left free, and two of the seven are fake: the five officers
    stand on five of those seven crossings, so at least three where they ended."""
    yellow = GraphFacade().yellowCrossings()
    assert len(yellow) == 7
    crossings = GraphFacade().crossings()
    newOfficers = set()
    for seed in range(50):
        engine = EngineParts.new(seed=seed)
        prior = random.sample(crossings, 5)  # where they ended: yellow crossings among them or not
        setUp(engine, priorPolice=tuple(prior))
        placed = engine.trackingFacade.policeLocations()
        assert len({loc.id for loc in placed}) == 5
        moved = [loc for loc in placed if loc not in prior]
        assert len(moved) <= 2 and all(loc in yellow for loc in moved)
        newOfficers.add(len(moved))
    assert {1, 2} <= newOfficers  # the draw does move officers (10 nights in 21 each)


def test_later_night_police_never_share_a_crossing():  # rulebook pp. 10-11
    yellow = GraphFacade().yellowCrossings()
    for seed in range(50):
        engine = EngineParts.new(seed=seed)
        prior = random.sample(yellow, 5)  # officers ended last night on 5 yellow crossings
        setUp(engine, priorPolice=tuple(prior))
        locs = [loc.id for loc in engine.trackingFacade.policeLocations()]
        assert len(set(locs)) == 5, f"shared crossing: {locs}"
        assert set(locs) <= {loc.id for loc in yellow}


@pytest.mark.parametrize("weights,start", [([1, 0, 0, 0, 0], 4), ([0, 0, 0, 0, 1], 0)])
def test_time_of_the_crime_follows_the_weights(engine, trackingFacade, weights, start):  # rulebook pp. 6, 13-14, 18
    setUp(engine, timeOfCrimeWeights=tuple(weights))
    assert trackingFacade.pawnPosition() == start

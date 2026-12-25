import random

import numpy as np
import pytest
from pymitter import EventEmitter

from packages.env.tests.components.track.fake_move_context import FakeMoveContext
from packages.env.tests.jack_moves import headHome
from thoth.core.testing.present import present
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.components.track.belief_tracker import BeliefTracker
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import (
    ClueFound,
    EmptyFound,
    JackArrivedHideout,
    JackKilled,
    JackMoved,
)
from whitechapel.env.events.police_events import ArrestFailed
from whitechapel.env.testing.actors import activeActor


@pytest.fixture(scope="module")
def graphFacade():
    return GraphFacade()


def make(graphFacade, context: FakeMoveContext | None = None):
    """A belief tracker on its own, its Jack's moves judged against `context` (no police by default)."""
    events = EventEmitter()
    bt = BeliefTracker(events, context or FakeMoveContext(), BeliefSettings(), 0)
    return events, None, bt


def kill(events, graphFacade, spotId="n83"):
    spot = graphFacade.spot(spotId)
    emit(events, JackKilled(at=spot))
    return spot


def move(events):
    emit(events, JackMoved(to=None))  # the tracker never reads the true move


def test_empty_before_kill(graphFacade):
    _, _, bt = make(graphFacade)
    assert bt.locationBelief().sum() == 0


def test_kill_is_certain(graphFacade):
    events, _, bt = make(graphFacade)
    spot = kill(events, graphFacade)
    b = bt.locationBelief()
    assert b[spot.idx] == pytest.approx(1.0)
    assert b.sum() == pytest.approx(1.0)


def test_move_spreads_over_legal_neighbours(graphFacade):
    events, _, bt = make(graphFacade)
    spot = kill(events, graphFacade)
    move(events)
    b = bt.locationBelief()
    neighbours = {a.idx for a in graphFacade.neighbouringSpots(spot)}
    assert b.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(b)) == neighbours  # no police: every neighbour is legal


def test_police_block_moves(graphFacade):
    everyCrossing = frozenset(c.id for c in graphFacade.crossings())
    events, _, bt = make(graphFacade, FakeMoveContext(everyCrossing))
    kill(events, graphFacade)
    move(events)  # police on every crossing: Jack can't go anywhere
    assert bt.locationBelief().sum() == pytest.approx(1.0)  # nothing consistent: the filter skipped, not crashed
    assert bt.depletions() == 1


def test_failed_arrest_excludes_spot(graphFacade):
    events, _, bt = make(graphFacade)
    spot = kill(events, graphFacade)
    move(events)
    x = graphFacade.neighbouringSpots(spot)[0]
    emit(events, ArrestFailed(Actor(actorType=ActorType.police_1), x))
    b = bt.locationBelief()
    assert b[x.idx] == 0
    assert b.sum() == pytest.approx(1.0)


def test_empty_search_excludes_spot_now(graphFacade):
    events, _, bt = make(graphFacade)
    spot = kill(events, graphFacade)
    move(events)
    x = graphFacade.neighbouringSpots(spot)[0]
    emit(events, EmptyFound(x))
    assert bt.locationBelief()[x.idx] == 0


def test_empty_search_does_not_forbid_visiting_later(graphFacade):
    # "empty" means not visited *so far*; Jack may still go there afterwards
    events, _, bt = make(graphFacade)
    spot = kill(events, graphFacade)
    x = graphFacade.neighbouringSpots(spot)[0]
    emit(events, EmptyFound(x))
    move(events)
    assert bt.locationBelief()[x.idx] > 0


def test_clue_keeps_only_paths_through_it(graphFacade):
    events, _, bt = make(graphFacade)
    spot = kill(events, graphFacade)
    move(events)
    x = graphFacade.neighbouringSpots(spot)[0]
    emit(events, ClueFound(x))
    # after a single move, a clue at x means Jack is at x
    assert bt.locationBelief()[x.idx] >= 1 - BeliefSettings().supportMix
    assert bt.visitedShare()[x.idx] == 1  # every route went through x


def test_hideout_belief_starts_uniform_over_unmarked(graphFacade):
    _, _, bt = make(graphFacade)
    hb = bt.hideoutBelief()
    hideouts = {h.idx for h in graphFacade.possibleHideouts()}
    assert hb.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(hb)) == hideouts
    for r in graphFacade.redSpots():
        assert hb[r.idx] == 0


def test_hideout_belief_narrows_at_night_end(graphFacade):
    events, _, bt = make(graphFacade)
    spot = kill(events, graphFacade)
    move(events)
    emit(events, JackArrivedHideout(at=None))
    hb = bt.hideoutBelief()
    # after one move, Jack's hideout must be a neighbour of the kill spot
    neighbours = {a.idx for a in graphFacade.neighbouringSpots(spot)}
    assert hb.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(hb)) <= neighbours


def test_night_advanced_resets_location_keeps_hideout(graphFacade):
    events, _, bt = make(graphFacade)
    kill(events, graphFacade)
    move(events)
    emit(events, JackArrivedHideout(at=None))
    hb = bt.hideoutBelief()
    emit(events, NightAdvanced(1))
    assert bt.locationBelief().sum() == 0
    np.testing.assert_allclose(bt.hideoutBelief(), hb)


def test_the_paths_follow_the_particles(graphFacade):
    events, _, bt = make(graphFacade)
    assert bt.paths() == ([], [])  # before the murder
    spot = kill(events, graphFacade)
    assert bt.paths() == ([spot.idx], [])
    move(events)
    spots, moves = bt.paths()
    neighbours = {a.idx for a in graphFacade.neighbouringSpots(spot)}
    assert set(spots) == {spot.idx} | neighbours
    assert {u for u, _, _ in moves} == {spot.idx}
    assert sum(share for _, _, share in moves) == pytest.approx(1.0)
    # an excluded spot keeps no paths through it
    x = graphFacade.neighbouringSpots(spot)[0]
    emit(events, ArrestFailed(Actor(actorType=ActorType.police_1), x))
    assert x.idx not in bt.paths()[0]


def play_games(n, seed):
    """Full games through the FSM: greedy Jack (shortest path home), random police."""
    from whitechapel.env.engine import Engine

    random.seed(seed)  # the test's own choices
    for game in range(n):
        g = Engine(seed=seed + game)
        trackingFacade = g.trackingFacade
        nightEnds = []
        g.events.on(
            JackArrivedHideout.id,
            lambda ev, trackingFacade=trackingFacade, ends=nightEnds: ends.append(
                trackingFacade.belief.hideoutBelief()[present(trackingFacade.hideout()).idx]
            ),
        )
        turns = []
        while g.end() is None:
            actor = activeActor(trackingFacade)
            commands = g.fsm.getAvailableCommands(actor)  # a pure query
            if actor.actorType == ActorType.jack:
                b = trackingFacade.belief.locationBelief()
                turns.append((b[present(trackingFacade.jackLocation()).idx], b.sum()))
                command = headHome(g.graphFacade, commands, trackingFacade.hideout())
            else:
                command = random.choice(commands)
            g.fsm.processCmd(command, actor)
        yield turns, nightEnds


def test_true_location_and_hideout_never_ruled_out():
    """The truth always keeps probability > 0: a belief that ruled it out would mislead the
    police for the rest of the night."""
    nights = 0
    for turns, nightEnds in play_games(6, seed=1):
        for pTrue, total in turns:
            assert total == pytest.approx(1.0)
            assert pTrue > 0
        for pHideout in nightEnds:
            assert pHideout > 0
        nights += len(nightEnds)
    assert nights > 0  # the run must actually cross night boundaries

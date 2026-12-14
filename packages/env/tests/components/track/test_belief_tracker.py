import random

import numpy as np
import pytest
from pymitter import EventEmitter

from packages.env.tests.components.track.fake_move_context import FakeMoveContext
from packages.env.tests.jack_moves import headHome
from whitechapel.core.testing.present import present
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
def gf():
    return GraphFacade()


def make(gf, context: FakeMoveContext | None = None):
    """A belief tracker on its own, its Jack's moves judged against `context` (no police by default)."""
    ee = EventEmitter()
    bt = BeliefTracker(ee, context or FakeMoveContext(), BeliefSettings(), 0)
    return ee, None, bt


def kill(ee, gf, spotId="n83"):
    spot = gf.spot(spotId)
    emit(ee, JackKilled(at=spot))
    return spot


def move(ee):
    emit(ee, JackMoved(to=None))  # the tracker never reads the true move


def test_empty_before_kill(gf):
    _, _, bt = make(gf)
    assert bt.locationBelief().sum() == 0


def test_kill_is_certain(gf):
    ee, _, bt = make(gf)
    spot = kill(ee, gf)
    b = bt.locationBelief()
    assert b[spot.idx] == pytest.approx(1.0)
    assert b.sum() == pytest.approx(1.0)


def test_move_spreads_over_legal_neighbours(gf):
    ee, _, bt = make(gf)
    spot = kill(ee, gf)
    move(ee)
    b = bt.locationBelief()
    neighbours = {a.idx for a in gf.neighbouringSpots(spot)}
    assert b.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(b)) == neighbours  # no police: every neighbour is legal


def test_police_block_moves(gf):
    everyCrossing = frozenset(c.id for c in gf.crossings())
    ee, _, bt = make(gf, FakeMoveContext(everyCrossing))
    kill(ee, gf)
    move(ee)  # police on every crossing: Jack can't go anywhere
    assert bt.locationBelief().sum() == pytest.approx(1.0)  # nothing consistent: the filter skipped, not crashed
    assert bt.depletions() == 1


def test_failed_arrest_excludes_spot(gf):
    ee, _, bt = make(gf)
    spot = kill(ee, gf)
    move(ee)
    x = gf.neighbouringSpots(spot)[0]
    emit(ee, ArrestFailed(Actor(actorType=ActorType.police_1), x))
    b = bt.locationBelief()
    assert b[x.idx] == 0
    assert b.sum() == pytest.approx(1.0)


def test_empty_search_excludes_spot_now(gf):
    ee, _, bt = make(gf)
    spot = kill(ee, gf)
    move(ee)
    x = gf.neighbouringSpots(spot)[0]
    emit(ee, EmptyFound(x))
    assert bt.locationBelief()[x.idx] == 0


def test_empty_search_does_not_forbid_visiting_later(gf):
    # "empty" means not visited *so far*; Jack may still go there afterwards
    ee, _, bt = make(gf)
    spot = kill(ee, gf)
    x = gf.neighbouringSpots(spot)[0]
    emit(ee, EmptyFound(x))
    move(ee)
    assert bt.locationBelief()[x.idx] > 0


def test_clue_keeps_only_paths_through_it(gf):
    ee, _, bt = make(gf)
    spot = kill(ee, gf)
    move(ee)
    x = gf.neighbouringSpots(spot)[0]
    emit(ee, ClueFound(x))
    # after a single move, a clue at x means Jack is at x
    assert bt.locationBelief()[x.idx] >= 1 - BeliefSettings().supportMix
    assert bt.visitedShare()[x.idx] == 1  # every route went through x


def test_hideout_belief_starts_uniform_over_unmarked(gf):
    _, _, bt = make(gf)
    hb = bt.hideoutBelief()
    hideouts = {h.idx for h in gf.possibleHideouts()}
    assert hb.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(hb)) == hideouts
    for r in gf.redSpots():
        assert hb[r.idx] == 0


def test_hideout_belief_narrows_at_night_end(gf):
    ee, _, bt = make(gf)
    spot = kill(ee, gf)
    move(ee)
    emit(ee, JackArrivedHideout(at=None))
    hb = bt.hideoutBelief()
    # after one move, Jack's hideout must be a neighbour of the kill spot
    neighbours = {a.idx for a in gf.neighbouringSpots(spot)}
    assert hb.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(hb)) <= neighbours


def test_night_advanced_resets_location_keeps_hideout(gf):
    ee, _, bt = make(gf)
    kill(ee, gf)
    move(ee)
    emit(ee, JackArrivedHideout(at=None))
    hb = bt.hideoutBelief()
    emit(ee, NightAdvanced(1))
    assert bt.locationBelief().sum() == 0
    np.testing.assert_allclose(bt.hideoutBelief(), hb)


def test_the_paths_follow_the_particles(gf):
    ee, _, bt = make(gf)
    assert bt.paths() == ([], [])  # before the murder
    spot = kill(ee, gf)
    assert bt.paths() == ([spot.idx], [])
    move(ee)
    spots, moves = bt.paths()
    neighbours = {a.idx for a in gf.neighbouringSpots(spot)}
    assert set(spots) == {spot.idx} | neighbours
    assert {u for u, _, _ in moves} == {spot.idx}
    assert sum(share for _, _, share in moves) == pytest.approx(1.0)
    # an excluded spot keeps no paths through it
    x = gf.neighbouringSpots(spot)[0]
    emit(ee, ArrestFailed(Actor(actorType=ActorType.police_1), x))
    assert x.idx not in bt.paths()[0]


def play_games(n, seed):
    """Full games through the FSM: greedy Jack (shortest path home), random police."""
    from whitechapel.env.engine import Engine

    random.seed(seed)  # the test's own choices
    for game in range(n):
        g = Engine(seed=seed + game)
        tf = g.trackingFacade
        nightEnds = []
        g.ee.on(
            JackArrivedHideout.id,
            lambda ev, tf=tf, ends=nightEnds: ends.append(tf.belief.hideoutBelief()[present(tf.hideout()).idx]),
        )
        turns = []
        while g.end() is None:
            actor = activeActor(tf)
            cmds = g.fsm.getAvailableCommands(actor)  # a pure query (S1)
            if actor.actorType == ActorType.jack:
                b = tf.belief.locationBelief()
                turns.append((b[present(tf.jackLocation()).idx], b.sum()))
                cmd = headHome(g.graphFacade, cmds, tf.hideout())
            else:
                cmd = random.choice(cmds)
            g.fsm.processCmd(cmd, actor)
        yield turns, nightEnds


def test_true_location_and_hideout_never_ruled_out():
    """The invariant from doc/rl-review.md B4: the truth always keeps probability > 0."""
    nights = 0
    for turns, nightEnds in play_games(6, seed=1):
        for pTrue, total in turns:
            assert total == pytest.approx(1.0)
            assert pTrue > 0
        for pHideout in nightEnds:
            assert pHideout > 0
        nights += len(nightEnds)
    assert nights > 0  # the run must actually cross night boundaries

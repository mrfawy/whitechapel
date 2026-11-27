import random

import numpy as np
import pytest
from pymitter import EventEmitter

from commands.PoliceCommands import PoliceActor
from components.graph.GraphFacade import GraphFacade
from components.track.BeliefTracker import BeliefTracker
from components.track.MoveTracker import MoveTracker
from components.track.PoliceTracker import PoliceTracker
from events.GameEvent import ActorType, NightAdvanced
from events.JackEvent import (
    ClueFound,
    EmptyFound,
    JackArrivedHideout,
    JackKilled,
    JackMoved,
)
from events.PoliceEvent import ArrestFailed, PolicePlaced


@pytest.fixture(scope="module")
def gf():
    return GraphFacade()


def make(gf, **kw):
    ee = EventEmitter()
    pt = PoliceTracker(ee, gf)
    mt = MoveTracker(ee)
    bt = BeliefTracker(ee, pt, mt, gf, seed=0, **kw)
    return ee, pt, bt


def kill(ee, gf, spotId="n83"):
    l = gf.populateSpot(spotId)
    ee.emit(JackKilled.id, JackKilled(at=l))
    return l


def move(ee):
    ee.emit(JackMoved.id, JackMoved(to=None))  # the tracker never reads the true move


def test_empty_before_kill(gf):
    _, _, bt = make(gf)
    assert bt.locBeliefVector().sum() == 0


def test_kill_is_certain(gf):
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    b = bt.locBeliefVector()
    assert b[l.idx] == pytest.approx(1.0)
    assert b.sum() == pytest.approx(1.0)


def test_move_spreads_over_legal_neighbours(gf):
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    move(ee)
    b = bt.locBeliefVector()
    neighbours = {a.idx for a in gf.gJack.getAdj(l)}
    assert b.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(b)) == neighbours  # no police: every neighbour is legal


def test_police_block_moves(gf):
    ee, pt, bt = make(gf)
    l = kill(ee, gf)
    # put police on every crossing: Jack can't go anywhere
    for i, c in enumerate(gf.getAllCrossings()):
        pt._policeLoc[f"blocker_{i}"] = c
    move(ee)
    assert bt.p is not None  # nothing consistent: filter skipped, not crashed
    assert bt.depletions == 1


def test_failed_arrest_excludes_spot(gf):
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    move(ee)
    x = gf.gJack.getAdj(l)[0]
    ee.emit(ArrestFailed.id, ArrestFailed(PoliceActor(actorType=ActorType.police_1), x))
    b = bt.locBeliefVector()
    assert b[x.idx] == 0
    assert b.sum() == pytest.approx(1.0)


def test_empty_search_excludes_spot_now(gf):
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    move(ee)
    x = gf.gJack.getAdj(l)[0]
    ee.emit(EmptyFound.id, EmptyFound(x))
    assert bt.locBeliefVector()[x.idx] == 0


def test_empty_search_does_not_forbid_visiting_later(gf):
    # "empty" means not visited *so far*; Jack may still go there afterwards
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    x = gf.gJack.getAdj(l)[0]
    ee.emit(EmptyFound.id, EmptyFound(x))
    move(ee)
    assert bt.locBeliefVector()[x.idx] > 0


def test_clue_keeps_only_paths_through_it(gf):
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    move(ee)
    x = gf.gJack.getAdj(l)[0]
    ee.emit(ClueFound.id, ClueFound(x))
    # after a single move, a clue at x means Jack is at x
    assert bt.locBeliefVector()[x.idx] >= 1 - bt.supportMix
    assert all(bt.p.visited[:, x.idx])


def test_hideout_belief_starts_uniform_over_unmarked(gf):
    _, _, bt = make(gf)
    hb = bt.hideoutBeliefVector()
    hideouts = {h.idx for h in gf.getPossibleHideouts()}
    assert hb.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(hb)) == hideouts
    for r in gf.getMarkedSpots_red():
        assert hb[r.idx] == 0


def test_hideout_belief_narrows_at_night_end(gf):
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    move(ee)
    ee.emit(JackArrivedHideout.id, JackArrivedHideout(at=None))
    hb = bt.hideoutBeliefVector()
    # after one move, Jack's hideout must be a neighbour of the kill spot
    neighbours = {a.idx for a in gf.gJack.getAdj(l)}
    assert hb.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(hb)) <= neighbours


def test_night_advanced_resets_location_keeps_hideout(gf):
    ee, _, bt = make(gf)
    kill(ee, gf)
    move(ee)
    ee.emit(JackArrivedHideout.id, JackArrivedHideout(at=None))
    hb = bt.hideoutBeliefVector()
    ee.emit(NightAdvanced.id, NightAdvanced(1))
    assert bt.locBeliefVector().sum() == 0
    np.testing.assert_allclose(bt.hideoutBeliefVector(), hb)


def test_nav_graph_follows_particle_paths(gf):
    ee, _, bt = make(gf)
    l = kill(ee, gf)
    assert set(bt.navGraph().nodes) == {l.id}
    move(ee)
    g = bt.navGraph()
    neighbours = {a.id for a in gf.gJack.getAdj(l)}
    assert set(g.nodes) == {l.id} | neighbours
    assert {u for u, _ in g.edges} == {l.id}
    assert sum(w for _, _, w in g.edges(data="weight")) == pytest.approx(1.0)
    # an excluded spot keeps no paths through it
    x = gf.gJack.getAdj(l)[0]
    ee.emit(ArrestFailed.id, ArrestFailed(PoliceActor(actorType=ActorType.police_1), x))
    assert x.id not in bt.navGraph().nodes


def test_game_state_serialises_nav_graph():
    from Game import Game

    g = Game()
    state = g.getGameSate()
    ids = {n["id"] for n in state["navGraph"]["nodes"]}
    assert g.trackingFacade.getJackLoc().id in ids  # night start: the kill spot


def play_games(n, seed):
    """Full games through the FSM: greedy Jack (shortest path home), random police."""
    from Game import Game, GameStatus
    from cust_env.adapter.JackAdapter import JackAdapter
    from cust_env.adapter.PoliceAdapter import PoliceAdapter

    random.seed(seed)
    for _ in range(n):
        g = Game()
        tf = g.trackingFacade
        ja = JackAdapter(tf, g.graphFacade)
        pa = PoliceAdapter(tf, g.graphFacade)
        nightEnds = []
        g.ee.on(
            JackArrivedHideout.id,
            lambda ev, tf=tf, ends=nightEnds: ends.append(
                tf.beliefTracker.hideoutBeliefVector()[tf.getJackGoal().idx]
            ),
        )
        turns = []
        while g.getStatus() == GameStatus.IN_PROGRESS:
            actor = tf.getActiveActor()
            if actor.actorType == ActorType.jack:
                b = tf.beliefTracker.locBeliefVector()
                turns.append((b[tf.getJackLoc().idx], b.sum()))
                mask = ja.commandsToMask(g.fsm.currentState.getAvailableCommands(actor))
                legal = [a for a in np.flatnonzero(mask) if a != 0] or [0]
                goal = tf.getJackGoal()
                a = min(
                    legal,
                    key=lambda a: g.graphFacade.dist(ja.jackLoc_idx_n[a - 1], goal) if a else 99,
                )
                g.fsm.processCmd(ja.actionToCmd(a), actor)
            else:
                mask = pa.commandsToMask(g.fsm.currentState.getAvailableCommands(actor))
                legal = np.flatnonzero(mask)
                g.fsm.processCmd(pa.actionToCmd(random.choice(list(legal))), actor)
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

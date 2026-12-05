"""JackTracker: where Jack is, his hideout, tonight's trail and every murder."""

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.jack_tracker import JackTracker
from whitechapel.env.events.emit import emit
from whitechapel.env.events.jack_events import JackKilled, JackMoved, JackPlaced, JackSelectedHideout

gf = GraphFacade()


def test_jack_is_nowhere_until_placed():
    jt = JackTracker(EventEmitter())
    assert jt.jackLoc is None and jt.jackGoal is None and jt.priorKills() == []


def test_placing_jack_starts_his_trail_at_the_murder():
    ee = EventEmitter()
    jt = JackTracker(ee)
    spot = gf.spot("n83")
    emit(ee, JackPlaced(at=spot))
    assert jt.jackLoc == spot
    assert jt.isClue(spot) and jt.priorKills() == [spot]


def test_a_move_extends_tonights_trail():
    ee = EventEmitter()
    jt = JackTracker(ee)
    start, step = gf.spot("n85"), gf.spot("n83")
    emit(ee, JackSelectedHideout(at=gf.spot("n1")))
    emit(ee, JackPlaced(at=start))
    emit(ee, JackMoved(to=step))
    assert jt.jackLoc == step and jt.jackGoal == gf.spot("n1")
    assert jt.isClue(start) and jt.isClue(step)
    assert not jt.isClue(gf.spot("n1"))


def test_a_reported_move_leaves_jack_somewhere_unknown():
    ee = EventEmitter()
    jt = JackTracker(ee)
    start = gf.spot("n85")
    emit(ee, JackPlaced(at=start))
    emit(ee, JackMoved(to=None))
    assert jt.jackLoc is None and jt.isClue(start)


def test_the_next_night_starts_a_new_trail_and_keeps_the_murders():
    ee = EventEmitter()
    jt = JackTracker(ee)
    first, second = gf.spot("n85"), gf.spot("n83")
    emit(ee, JackPlaced(at=first))
    emit(ee, JackPlaced(at=second))
    assert not jt.isClue(first) and jt.isClue(second)
    assert jt.priorKills() == [first, second]


def test_the_double_events_second_murder_moves_jack_there():  # rulebook p. 21
    ee = EventEmitter()
    jt = JackTracker(ee)
    first, second = gf.spot("n85"), gf.spot("n83")
    emit(ee, JackPlaced(at=first))
    emit(ee, JackKilled(at=first))
    emit(ee, JackKilled(at=second))
    assert jt.jackLoc == second
    assert jt.isClue(first) and jt.isClue(second)
    assert jt.priorKills() == [first, second]

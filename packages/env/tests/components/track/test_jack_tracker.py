"""JackTracker: where Jack is, his hideout, tonight's trail and every murder."""

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.jack_tracker import JackTracker
from whitechapel.env.events.emit import emit
from whitechapel.env.events.jack_events import JackKilled, JackMoved, JackPlaced, JackSelectedHideout

graphFacade = GraphFacade()


def test_jack_is_nowhere_until_placed():
    jt = JackTracker(EventEmitter())
    assert jt.jackLoc is None and jt.jackGoal is None and jt.murders() == []


def test_placing_jack_starts_his_trail_at_the_murder():
    events = EventEmitter()
    jt = JackTracker(events)
    spot = graphFacade.spot("n83")
    emit(events, JackPlaced(at=spot))
    assert jt.jackLoc == spot
    assert jt.isClue(spot) and jt.murders() == [spot]


def test_a_move_extends_tonights_trail():
    events = EventEmitter()
    jt = JackTracker(events)
    start, step = graphFacade.spot("n85"), graphFacade.spot("n83")
    emit(events, JackSelectedHideout(at=graphFacade.spot("n1")))
    emit(events, JackPlaced(at=start))
    emit(events, JackMoved(to=step))
    assert jt.jackLoc == step and jt.jackGoal == graphFacade.spot("n1")
    assert jt.isClue(start) and jt.isClue(step)
    assert not jt.isClue(graphFacade.spot("n1"))


def test_a_reported_move_leaves_jack_somewhere_unknown():
    events = EventEmitter()
    jt = JackTracker(events)
    start = graphFacade.spot("n85")
    emit(events, JackPlaced(at=start))
    emit(events, JackMoved(to=None))
    assert jt.jackLoc is None and jt.isClue(start)


def test_the_next_night_starts_a_new_trail_and_keeps_the_murders():
    events = EventEmitter()
    jt = JackTracker(events)
    first, second = graphFacade.spot("n85"), graphFacade.spot("n83")
    emit(events, JackPlaced(at=first))
    emit(events, JackPlaced(at=second))
    assert not jt.isClue(first) and jt.isClue(second)
    assert jt.murders() == [first, second]


def test_the_double_events_second_murder_moves_jack_there():  # rulebook p. 21
    events = EventEmitter()
    jt = JackTracker(events)
    first, second = graphFacade.spot("n85"), graphFacade.spot("n83")
    emit(events, JackPlaced(at=first))
    emit(events, JackKilled(at=first))
    emit(events, JackKilled(at=second))
    assert jt.jackLoc == second
    assert jt.isClue(first) and jt.isClue(second)
    assert jt.murders() == [first, second]

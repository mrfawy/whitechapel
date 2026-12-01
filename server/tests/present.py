"""What a test expects to be there, typed as there: a lookup that may return None
(the active actor, Jack's location, a registry row...) fails the test instead."""

from typing import TypeVar

from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.tracking_facade import TrackingFacade

T = TypeVar("T")


def present(value: T | None) -> T:
    """The value; the test fails when it is None."""
    assert value is not None, "expected a value, got None"
    return value


def activeActor(tf: TrackingFacade) -> Actor:
    """Who acts now; the test fails when nobody does (before the first setup)."""
    return present(tf.getActiveActor())


def actingActor(tf: TrackingFacade) -> Actor:
    """Who a command is processed for: the active actor, or Jack standing in for an
    entered setup, which has no actor of its own (as play.Session does)."""
    return tf.getActiveActor() or Actor(actorType=ActorType.jack)

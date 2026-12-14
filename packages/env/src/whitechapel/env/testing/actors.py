"""Who acts, as a test expects someone to: the lookup returns None before the
first setup, which fails the test instead."""

from whitechapel.core.testing.present import present
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.tracking_facade import TrackingFacade


def activeActor(trackingFacade: TrackingFacade) -> Actor:
    """Who acts now; the test fails when nobody does (before the first setup)."""
    return present(trackingFacade.activeActor())


def actingActor(trackingFacade: TrackingFacade) -> Actor:
    """Who a command is processed for: the active actor, or Jack standing in for an
    entered setup, which has no actor of its own (as play.Session does)."""
    return trackingFacade.activeActor() or Actor(actorType=ActorType.jack)

from pymitter import EventEmitter

from whitechapel.env.events.event import Event


def emit(ee: EventEmitter, event: Event):
    """Emit an event under its name."""
    ee.emit(type(event).id, event)

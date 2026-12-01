from pymitter import EventEmitter

from events.event import Event


def emit(ee: EventEmitter, event: Event):
    """Emit an event under its name."""
    ee.emit(type(event).id, event)

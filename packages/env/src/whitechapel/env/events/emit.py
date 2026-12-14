from pymitter import EventEmitter

from whitechapel.env.events.event import Event


def emit(events: EventEmitter, event: Event):
    """Emit an event under its name."""
    events.emit(type(event).id, event)

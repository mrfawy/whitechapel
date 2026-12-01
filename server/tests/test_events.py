"""The event catalogs (events/): every event is emitted under its own name."""

import inspect

import events.game_events
import events.jack_events
import events.level_events
import events.police_events
from events.game_events import Event


def allEvents() -> list[type[Event]]:
    modules = (events.game_events, events.jack_events, events.level_events, events.police_events)
    return [
        c for m in modules for c in vars(m).values() if inspect.isclass(c) and issubclass(c, Event) and c is not Event
    ]


def test_every_event_has_its_own_name_and_keeps_it_on_its_instances():
    names = [cls.id for cls in allEvents()]
    assert all(names) and len(names) == len(set(names))
    for cls in allEvents():
        params = [p for p in inspect.signature(cls.__init__).parameters if p != "self"]
        event = cls(*[None] * len(params))
        assert event.id == cls.id  # not Python's builtin id()

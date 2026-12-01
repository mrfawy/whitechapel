"""A running log of what happens in a game, read from the game's own events."""

import pygame

from components.track.actor_type import ActorType
from components.track.move_kind import MoveKind
from events.game_events import NightAdvanced
from events.jack_events import (
    ClueFound,
    EmptyFound,
    JackArrested,
    JackArrivedHideout,
    JackHasNoValidMoves,
    JackKilled,
    JackMoved,
)
from events.police_events import ArrestFailed, PoliceMoved
from play.labels import spot


def officerName(actorType: ActorType) -> str:
    return actorType.value.replace("Police-", "Officer ")


def readable(color: str) -> pygame.Color:
    """A colour lightened enough to read on the dark panel."""
    return pygame.Color(color).lerp((255, 255, 255), 0.45)


class EventLog:
    """Lines of (text, colour). Listens on the game's event bus, after the trackers."""

    def __init__(self, game):
        self.game = game
        self.lines: list[tuple[str, str]] = []  # a whole game is at most ~1,600 lines
        self.nightStart: int | None = None  # where tonight's header went in the log
        ee, tf = game.ee, game.trackingFacade
        # what happened during setup, before we were listening
        self.add(f"--- night {tf.getNight() + 1} ---", "white")
        for loc in tf.publicRecord.crimeScenesTonight:
            self.add(f"Crime scene at {spot(loc)}", "orange")

        def active() -> ActorType:
            return tf.getActiveActor().actorType

        def color(actorType: ActorType) -> str:
            return game.policeColorMap.get(actorType, "white")

        def officerSays(text: str):
            a = active()
            self.add(f"{officerName(a)} {text}", color(a))

        ee.on(NightAdvanced.id, self.onNightAdvanced)
        ee.on(JackKilled.id, lambda ev: self.add(f"Crime scene at {spot(ev.at)}", "orange"))
        ee.on(JackMoved.id, self.onJackMoved)
        ee.on(JackArrivedHideout.id, self.onJackArrivedHideout)
        ee.on(JackHasNoValidMoves.id, lambda ev: self.add("Jack is out of moves", "orange"))
        ee.on(
            PoliceMoved.id, lambda ev: self.add(f"{officerName(ev.police.actorType)} moves", color(ev.police.actorType))
        )  # crossings: on the board
        ee.on(ClueFound.id, lambda ev: officerSays(f"searches {spot(ev.at)}: CLUE"))
        ee.on(EmptyFound.id, lambda ev: officerSays(f"searches {spot(ev.at)}: empty"))
        ee.on(
            ArrestFailed.id,
            lambda ev: self.add(
                f"{officerName(ev.police.actorType)} arrests at {spot(ev.at)}: nobody", color(ev.police.actorType)
            ),
        )
        ee.on(JackArrested.id, lambda ev: officerSays("ARRESTS JACK"))

    def add(self, text: str, color: str):
        self.lines.append((text, color))

    def onNightAdvanced(self, ev: NightAdvanced):
        self.nightStart = len(self.lines)
        self.add(f"--- night {ev.night + 1} ---", "white")

    def onJackArrivedHideout(self, ev: JackArrivedHideout):
        # The next night starts while this event is still being handled, so its
        # header and crime scene are already logged: put the declaration before them.
        text = (f"Jack declares his escape at {spot(ev.at)}" if ev.at else "Jack declares his escape", "orange")
        if self.nightStart is not None and self.nightStart < len(self.lines):
            self.lines.insert(self.nightStart, text)
        else:
            self.lines.append(text)

    def onJackMoved(self, ev: JackMoved):
        self.nightStart = None
        kind = {MoveKind.normal: "moves", MoveKind.alley: "takes an alley", MoveKind.coach: "takes a coach"}
        self.add(f"Jack {kind[ev.kind]} to {spot(ev.to)}" if ev.to else f"Jack {kind[ev.kind]}", "orange")

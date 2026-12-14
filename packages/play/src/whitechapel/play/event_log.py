"""A running log of what happens in a game, read from the game's own events."""

from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.engine import Engine
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import (
    ClueFound,
    EmptyFound,
    JackArrested,
    JackArrivedHideout,
    JackHasNoValidMoves,
    JackKilled,
    JackMoved,
)
from whitechapel.env.events.police_events import ArrestFailed, PoliceMoved
from whitechapel.play.labels import officerName, spot
from whitechapel.play.log_line import LogLine

JACK_MOVES = {MoveKind.normal: "moves", MoveKind.alley: "takes an alley", MoveKind.coach: "takes a coach"}


class EventLog:
    """What happened, line by line (`LogLine`). Listens on the game's event bus,
    after the trackers, so it reads the game as the event left it."""

    def __init__(self, game: Engine):
        self.lines: list[LogLine] = []  # a whole game is at most ~1,600 lines
        self.trackingFacade = game.trackingFacade
        # what happened during the setup, before we were listening
        self.add(f"--- night {self.trackingFacade.getNight() + 1} ---")
        for loc in self.trackingFacade.publicRecord.crimeScenesTonight:
            self.jack(f"Crime scene at {spot(loc)}")

        ee = game.ee
        ee.on(NightAdvanced.id, lambda ev: self.add(f"--- night {ev.night + 1} ---"))
        ee.on(JackKilled.id, lambda ev: self.jack(f"Crime scene at {spot(ev.at)}"))
        ee.on(JackMoved.id, self.onJackMoved)
        ee.on(JackArrivedHideout.id, self.onJackArrivedHideout)
        ee.on(JackHasNoValidMoves.id, lambda ev: self.jack("Jack is out of moves"))
        ee.on(PoliceMoved.id, lambda ev: self.officer(ev.police.actorType, "moves"))  # crossings: on the board
        ee.on(ClueFound.id, lambda ev: self.officer(self.active(), f"searches {spot(ev.at)}: CLUE"))
        ee.on(EmptyFound.id, lambda ev: self.officer(self.active(), f"searches {spot(ev.at)}: empty"))
        ee.on(ArrestFailed.id, lambda ev: self.officer(ev.police.actorType, f"arrests at {spot(ev.at)}: nobody"))
        ee.on(JackArrested.id, lambda ev: self.officer(self.active(), "ARRESTS JACK"))

    def add(self, text: str, actor: ActorType | None = None):
        self.lines.append(LogLine(text, actor))

    def jack(self, text: str):
        self.add(text, ActorType.jack)

    def officer(self, officer: ActorType, text: str):
        self.add(f"{officerName(officer)} {text}", officer)

    def active(self) -> ActorType:
        actor = self.trackingFacade.getActiveActor()
        if actor is None:
            raise ValueError("an officer acts, but nobody is active")
        return actor.actorType

    def onJackArrivedHideout(self, ev: JackArrivedHideout):
        # the next night starts after this event (env/fsm/fsm.py), so its header comes next
        self.jack(f"Jack declares his escape at {spot(ev.at)}" if ev.at else "Jack declares his escape")

    def onJackMoved(self, ev: JackMoved):
        kind = JACK_MOVES[ev.kind]
        self.jack(f"Jack {kind} to {spot(ev.to)}" if ev.to else f"Jack {kind}")

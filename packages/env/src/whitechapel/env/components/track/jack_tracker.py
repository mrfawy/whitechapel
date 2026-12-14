import logging

from pymitter import EventEmitter

from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.events.jack_events import JackKilled, JackMoved, JackPlaced, JackSelectedHideout

log = logging.getLogger(__name__)


class JackTracker:
    """Where Jack is, his hideout, his trail tonight and every murder so far.
    Only where the engine knows them: a reported Jack's position is unknown."""

    def __init__(self, events: EventEmitter):
        self.jackLoc: JackLocation | None = None
        self.jackGoal: JackLocation | None = None
        self.jackHistory: list[JackLocation] = []  # tonight's trail: the spots that hold a clue
        self.killHistory: list[JackLocation] = []
        events.on(JackPlaced.id, self.onJackPlaced)
        events.on(JackMoved.id, self.onJackMoved)
        events.on(JackKilled.id, self.onJackKilled)
        events.on(JackSelectedHideout.id, self.onJackSelectedHideout)

    def onJackPlaced(self, ev: JackPlaced):
        log.debug("Jack placed on %s", ev.at.id)
        self.jackHistory = [ev.at]
        self.killHistory.append(ev.at)
        self.jackLoc = ev.at

    def onJackKilled(self, ev: JackKilled):
        # Night 3, the double event: the second kill takes the next cell on the
        # move track and Jack escapes from there (rulebook p. 21). Both crime
        # scenes are on his sheet tonight, so both count as clues.
        if self.jackLoc is not None and ev.at != self.jackLoc:
            self.jackLoc = ev.at
            self.jackHistory.append(ev.at)
            self.killHistory.append(ev.at)

    def murders(self) -> list[JackLocation]:
        return self.killHistory

    def onJackMoved(self, ev: JackMoved):
        # ev.to is None for a reported Jack (played outside the engine): his
        # position is unknown from his first move of the night
        log.debug("Jack moved (%s) to %s", ev.kind.value, ev.to.id if ev.to else "somewhere unknown")
        if ev.to is not None:
            self.jackHistory.append(ev.to)
        self.jackLoc = ev.to

    def onJackSelectedHideout(self, ev: JackSelectedHideout):
        log.debug("Jack's hideout: %s", ev.at.id)
        self.jackGoal = ev.at

    def isClue(self, at: JackLocation) -> bool:
        return at in self.jackHistory

import logging

from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.graph.jack_location import JackLocation
from events.emit import emit
from events.game_events import NightAdvanced
from events.jack_events import ClueFound, JackKilled, JackMoved, JackPlaced, JackSelectedHideout, MoveAdvanced


class JackTracker:
    def __init__(self, ee: EventEmitter, graphFacade: GraphFacade):
        super().__init__()
        self.ee = ee
        self.graphFacade = graphFacade
        self.jackHistory = []
        self.killHistory = []
        self.clueHistory = []

        self.reset()

        self.ee.on(JackPlaced.id, self.onJackPlaced)
        self.ee.on(JackMoved.id, self.onJackMoved)
        self.ee.on(JackKilled.id, self.onJackKilled)
        self.ee.on(JackSelectedHideout.id, self.onJackSelectedHideout)
        self.ee.on(ClueFound.id, self.onClueFound)
        self.ee.on(NightAdvanced.id, self.onNightAdvanced)

    def reset(self):
        self.jackLoc: JackLocation = None

        self.jackGoal: JackLocation = None

    def onJackPlaced(self, ev: JackPlaced):
        logging.info(f"Jack placed at:{ev.at}")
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

    def priorKills(self) -> list[JackLocation]:
        return self.killHistory

    def onJackMoved(self, ev: JackMoved):
        # ev.to is None for a reported Jack (played outside the engine): his
        # position is unknown from his first move of the night
        logging.info(f"jack: moved ({ev.kind.value}) to {ev.to.label if ev.to else 'somewhere unknown'}")
        if ev.to is not None:
            self.jackHistory.append(ev.to)
        self.jackLoc = ev.to
        # the pawn moves one space on the move track; ending the night is Jack's
        # decision (declare escape, G6), handled in EscapeTheNight
        emit(self.ee, MoveAdvanced())

    def onClueFound(self, ev: ClueFound):
        logging.info(f"Clue Found at:{ev.at}")
        self.clueHistory.append(ev.at)

    def onJackSelectedHideout(self, ev: JackSelectedHideout):
        logging.info(f"Jack selected hideout at:{ev.at}")
        self.jackGoal = ev.at

    def isClue(self, at: JackLocation) -> bool:
        return at in self.jackHistory

    def onNightAdvanced(self, ev: NightAdvanced):
        self.clueHistory = []

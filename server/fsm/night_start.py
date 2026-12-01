import logging
import random

from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.track.nights import NIGHTS
from components.track.tracking_facade import TrackingFacade
from events.emit import emit
from events.game_events import NightAdvanced
from events.jack_events import JackSelectedHideout
from fsm.game_options import GameOptions
from fsm.level_config import LevelConfig
from fsm.night_phase import NightPhase
from fsm.transition import Transition

log = logging.getLogger(__name__)


class NightStart(NightPhase):
    """The start of a night (nights 0 to 3; rulebook pp. 10-12): the night's
    rules from the table of nights (components/track/nights.py) with where the
    officers ended last night and every murder so far; on night 0 Jack chooses
    his hideout (drawn at random, unless the setup is entered: it comes with
    the night's setup then). The night's setup follows at once."""

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        night: int,
        options: GameOptions,
    ):
        rules = NIGHTS[night]
        super().__init__(
            ee,
            trackingFacade,
            graphFacade,
            LevelConfig(
                availableCoachMoves=rules.coachMoves,
                availableAlleyMoves=rules.alleyMoves,
                doubleEvent=rules.doubleEvent,
                priorPoliceLocations=tuple(trackingFacade.getAllPoliceLocations()),
                priorKillLocations=tuple(trackingFacade.priorKills()),
                setupEntered=options.setupEntered,
                jackReported=options.jackReported,
            ),
        )
        self.night = night

    def onEntry(self) -> Transition:
        log.info("night %d", self.night + 1)
        emit(self.ee, NightAdvanced(self.night))
        if self.night == 0 and not self.levelConfig.setupEntered:
            hideout = random.choice(self.graphFacade.getPossibleHideouts())
            emit(self.ee, JackSelectedHideout(at=hideout))
        return Transition.hell

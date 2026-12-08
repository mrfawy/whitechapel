import logging
import random

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.nights import NIGHTS
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import JackSelectedHideout
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.level_config import LevelConfig
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.transition import Transition

log = logging.getLogger(__name__)


class NightStart(NightPhase):
    """The start of a night (nights 0 to 3; rulebook pp. 10-12): the night's
    rules from the table of nights (env/components/track/nights.py) with where the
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
                options=options,
            ),
        )
        self.night = night

    def onEntry(self) -> Transition:
        log.info("night %d", self.night + 1)
        emit(self.ee, NightAdvanced(self.night))
        if self.night == 0 and not self.levelConfig.options.setupEntered:
            hideout = random.choice(self.graphFacade.getPossibleHideouts())
            emit(self.ee, JackSelectedHideout(at=hideout))
        return Transition.hell

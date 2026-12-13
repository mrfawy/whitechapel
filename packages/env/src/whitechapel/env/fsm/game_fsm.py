import random
from collections.abc import Callable
from functools import partial

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.fsm import FSM
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.level_config import LevelConfig
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.night_start import NightStart
from whitechapel.env.fsm.state import State
from whitechapel.env.fsm.transition import Transition

# the transitions that end the game, and how (the last night's end is the third ending)
GAME_ENDS: dict[Transition, GameEnd] = {
    Transition.jackArrested: GameEnd.jackArrested,
    Transition.jackStuck: GameEnd.jackStuck,
}


class GameFSM(FSM):
    """The whole game: four nights (NightStart, then the night's phases), and the
    end. The one place that knows the order of the phases (nextState). `rng` is
    the game's generator (Game.rng), for the phase that draws: the night's setup."""

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        options: GameOptions,
        rng: random.Random,
    ):
        super().__init__()
        self.ee = ee
        self.trackingFacade = trackingFacade
        self.graphFacade = graphFacade
        self.options = options
        # the phases within a night, each made from the night's rules (its LevelConfig)
        shared = (ee, trackingFacade, graphFacade)
        self.nightPhases: dict[Transition, Callable[[LevelConfig], NightPhase]] = {
            Transition.hell: partial(Hell, *shared, rng=rng),
            Transition.escapeTheNight: partial(EscapeTheNight, *shared),
            Transition.huntingTheMonster: partial(HuntingTheMonster, *shared),
            Transition.cluesAndSuspicion: partial(CluesAndSuspicion, *shared),
        }

    def start(self):
        """The first night begins."""
        self.switchToState(self.nightStart(0))

    def isEndState(self, s: State | None) -> bool:
        return isinstance(s, GameEndState)

    def nextState(self, transition: Transition) -> State:
        if transition == Transition.nightOver:
            if self.trackingFacade.isLastNight():
                return self.gameEnd(GameEnd.jackEscaped)
            return self.nightStart(self.trackingFacade.getNight() + 1)
        if transition in GAME_ENDS:
            return self.gameEnd(GAME_ENDS[transition])
        night = self.currentState
        if not isinstance(night, NightPhase):
            raise RuntimeError(f"{transition.value} asked from {type(night).__name__}, not a phase of a night")
        return self.nightPhases[transition](night.levelConfig)

    def nightStart(self, night: int) -> NightStart:
        return NightStart(self.ee, self.trackingFacade, self.graphFacade, night, self.options)

    def gameEnd(self, end: GameEnd) -> GameEndState:
        return GameEndState(self.ee, self.trackingFacade, self.graphFacade, end)

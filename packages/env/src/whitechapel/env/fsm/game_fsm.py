from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.fsm import FSM
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.game_status_reason import GameStatusReason
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.night_start import NightStart
from whitechapel.env.fsm.state import State
from whitechapel.env.fsm.transition import Transition

# the phases within a night, each played by the night's rules
NIGHT_PHASES: dict[Transition, type[NightPhase]] = {
    Transition.hell: Hell,
    Transition.escapeTheNight: EscapeTheNight,
    Transition.huntingTheMonster: HuntingTheMonster,
    Transition.cluesAndSuspicion: CluesAndSuspicion,
}

# how the game ends: whether Jack won, and why
GAME_ENDS: dict[Transition, tuple[bool, GameStatusReason]] = {
    Transition.jackArrested: (False, GameStatusReason.JackArrested),
    Transition.jackStuck: (False, GameStatusReason.JackHasNoValidMoves),
}


class GameFSM(FSM):
    """The whole game: four nights (NightStart, then the night's phases), and the
    end. The one place that knows the order of the phases (nextState)."""

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        options: GameOptions = GameOptions(),
    ):
        super().__init__()
        self.ee = ee
        self.trackingFacade = trackingFacade
        self.graphFacade = graphFacade
        self.options = options

    def start(self):
        """The first night begins."""
        self.switchToState(self.nightStart(0))

    def isEndState(self, s: State | None) -> bool:
        return isinstance(s, GameEndState)

    def nextState(self, transition: Transition) -> State:
        if transition == Transition.nightOver:
            if self.trackingFacade.isLastNight():
                return self.gameEnd(True, GameStatusReason.JackArrivedHideout)
            return self.nightStart(self.trackingFacade.getNight() + 1)
        if transition in GAME_ENDS:
            return self.gameEnd(*GAME_ENDS[transition])
        night = self.currentState
        if not isinstance(night, NightPhase):
            raise RuntimeError(f"{transition.value} asked from {type(night).__name__}, not a phase of a night")
        return NIGHT_PHASES[transition](self.ee, self.trackingFacade, self.graphFacade, night.levelConfig)

    def nightStart(self, night: int) -> NightStart:
        return NightStart(self.ee, self.trackingFacade, self.graphFacade, night, self.options)

    def gameEnd(self, jackWon: bool, reason: GameStatusReason) -> GameEndState:
        return GameEndState(self.ee, self.trackingFacade, self.graphFacade, jackWon=jackWon, reason=reason)

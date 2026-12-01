import logging
import uuid

from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.track.actor_type import ActorType
from components.track.tracking_facade import TrackingFacade
from events.emit import emit
from events.game_events import GameReset
from fsm.game_end_state import GameEndState
from fsm.game_fsm import GameFSM
from fsm.game_options import GameOptions
from fsm.game_status import GameStatus
from fsm.game_status_reason import GameStatusReason
from web.graph_json import getGraphAsJson


class Game:
    def reset(self, seed=None, belief: bool = True, options: GameOptions = GameOptions()):
        self.ee = EventEmitter()
        self.graphFacade = GraphFacade()

        self.trackingFacade = TrackingFacade(self.ee, self.graphFacade, seed=seed, belief=belief)

        self.options = options
        self.fsm = GameFSM(self.ee, self.trackingFacade, self.graphFacade, options)
        emit(self.ee, GameReset())
        self.policeColorMap = {
            ActorType.police_1: "red",
            ActorType.police_2: "blue",
            ActorType.police_3: "yellow",
            ActorType.police_4: "green",
            ActorType.police_5: "maroon",
        }

    def getStatus(self):
        if self.fsm.isEndState(self.fsm.currentState):
            end: GameEndState = self.fsm.currentState
            if end.reason == GameStatusReason.JackArrivedHideout:
                return GameStatus.JACK_WON
            return GameStatus.JACK_LOST
        return GameStatus.IN_PROGRESS

    def __init__(self, id=None, seed=None, belief: bool = True, options: GameOptions = GameOptions()):
        """seed: seeds the belief tracker; seed Python's `random` yourself for the game.
        belief=False: no police belief tracking (faster; see BeliefTracker).
        options: how the game is driven (fsm/game_options.py); the default is the
        training simulation."""
        if options.jackReported and not options.setupEntered:
            raise ValueError("a reported Jack needs an entered setup: his hideout and murder spot aren't drawn")
        self.reset(seed, belief, options)
        logging.info("=======")
        self.id = id if id else uuid.uuid4()

    def getGameSate(self):
        belief = self.trackingFacade.beliefTracker.enabled
        actor = self.trackingFacade.getActiveActor()  # nobody before the first setup is entered
        return {
            "id": self.id,
            "state": str(self.fsm.currentState.id),
            "turn": actor.actorType if actor else None,
            "gameOver": self.getStatus() != GameStatus.IN_PROGRESS,
            "hideouts": [g.id for g in [self.trackingFacade.getJackGoal()] if g is not None],
            "navGraph": getGraphAsJson(self.trackingFacade.beliefTracker.navGraph()) if belief else None,
            "night": {
                "current": {
                    "id": self.trackingFacade.getNight(),
                    "killsLeft": 10,
                    "jackMove": self.trackingFacade.getMove(),
                    "normalMovesLeft": self.trackingFacade.moveTracker.getMovesLeft(),
                    "jackLoc": getattr(self.trackingFacade.getJackLoc(), "id", None),  # None: reported Jack
                    "policeColorMap": self.policeColorMap,
                    "police": [
                        {"id": k, "node": v.id} for k, v in self.trackingFacade.policeTracker._policeLoc.items()
                    ],
                    "kills": [n.id for n in self.trackingFacade.jackTracker.killHistory],
                    "clues": [n.id for n in self.trackingFacade.jackTracker.clueHistory],
                },
            },
            "highlightedCrossings": [c.id for c in self.trackingFacade.getActiveCrossings()],
            "highlightedSpots": [s.id for s in self.trackingFacade.getActiveSpots()],
            "highlightedEdges": [],  # kept until the web client is rebuilt on the play sessions (R12)
            "candidate": [
                {"node": spot.id, "score": s} for spot, s in self.trackingFacade.getJackLocBelief().items() if s > 0
            ]
            if belief
            else [],
        }

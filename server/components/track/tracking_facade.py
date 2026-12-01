from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation
from components.track.active_actor_tracker import ActiveActorTracker
from components.track.active_crossing_tracker import ActiveCrossingTracker
from components.track.active_spot_tracker import ActiveSpotTracker
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.belief_tracker import BeliefTracker
from components.track.jack_tracker import JackTracker
from components.track.move_kind import MoveKind
from components.track.move_tracker import MoveTracker
from components.track.night_tracker import NightTracker
from components.track.police_tracker import PoliceTracker
from components.track.public_record_tracker import PublicRecordTracker
from components.track.special_move_tracker import SpecialMoveTracker


class TrackingFacade:
    """What has happened in the game so far, as the rules and the players ask
    about it. The trackers follow the game's events; callers ask the facade.

    Two read models are public as they are: `belief` (the police's belief about
    Jack, BeliefTracker) and `publicRecord` (what everyone at the table has seen).

    Ordering: pymitter calls an event's listeners in the order they registered
    (the order below), but no tracker depends on it. A handler reads another
    tracker only for what earlier events set: on JackMoved the belief tracker
    reads the officers' crossings and the moves left, and the rules advance the
    move track afterwards, with MoveAdvanced (EscapeTheNight.move).
    """

    def __init__(self, ee: EventEmitter, graphFacade: GraphFacade, seed=None, belief: bool = True):
        self._nightTracker = NightTracker(ee)
        self._moveTracker = MoveTracker(ee)
        self._policeTracker = PoliceTracker(ee)
        self.belief = BeliefTracker(ee, self._policeTracker, self._moveTracker, graphFacade, seed=seed, enabled=belief)
        self._jackTracker = JackTracker(ee)
        self._specialMoves = SpecialMoveTracker(ee)
        self.publicRecord = PublicRecordTracker(ee)
        self._activeActor = ActiveActorTracker(ee)
        self._activeSpots = ActiveSpotTracker(ee)
        self._activeCrossings = ActiveCrossingTracker(ee)

    # ---------- Jack ----------

    def getJackLoc(self) -> JackLocation | None:
        """Where Jack is; None before the night's murder, or for a reported Jack once he moves."""
        return self._jackTracker.jackLoc

    def getJackGoal(self) -> JackLocation | None:
        """Jack's hideout; None until it is chosen, and always for a reported Jack."""
        return self._jackTracker.jackGoal

    def getJackLocBelief(self) -> dict[JackLocation, float]:
        return self.belief.calcBelief()

    def isClue(self, at: JackLocation) -> bool:
        """Whether Jack has been on this spot tonight."""
        return self._jackTracker.isClue(at)

    def priorKills(self) -> list[JackLocation]:
        """Every murder so far, tonight's included."""
        return self._jackTracker.priorKills()

    # ---------- the move track and the tokens ----------

    def getMove(self) -> int:
        """Where Jack's pawn is on the move track (move_track.py)."""
        return self._moveTracker.currentMove

    def movesLeft(self) -> int:
        return self._moveTracker.getMovesLeft()

    def coachLeft(self) -> int:
        return self._specialMoves.coachLeft

    def alleyLeft(self) -> int:
        return self._specialMoves.alleyLeft

    def coachInProgress(self) -> bool:
        """The first leg of a coach is done; the second comes next."""
        return self._specialMoves.coachInProgress

    def lastMoveKind(self) -> MoveKind | None:
        """The kind of Jack's last move tonight (public: the token on the move track)."""
        return self._specialMoves.lastMoveKind

    # ---------- the police ----------

    def getAllPoliceLocations(self) -> list[PoliceLocation]:
        return self._policeTracker.getAllPoliceLocations()

    def getPoliceLocation(self, actor: Actor) -> PoliceLocation | None:
        return self._policeTracker.getPoliceLoc(actor.actorType)

    def policePositions(self) -> dict[ActorType, PoliceLocation]:
        """Each placed officer's crossing."""
        return self._policeTracker.positions()

    # ---------- the night and whose turn it is ----------

    def getNight(self) -> int:
        return self._nightTracker.currentNight

    def isLastNight(self) -> bool:
        return self._nightTracker.isLastNight()

    def getActiveActor(self) -> Actor | None:
        """Who acts now; nobody before the first night's setup."""
        return self._activeActor.activeActor

    def getActiveSpots(self) -> list[JackLocation]:
        return self._activeSpots.activeSpots

    def getActiveCrossings(self) -> list[PoliceLocation]:
        return self._activeCrossings.activeCrossings

import numpy as np
from gymnasium import spaces

from whitechapel.env.components.track.actor_type import OFFICERS, ActorType, officersBefore
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.components.track.nights import NIGHTS
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.env.rl.observations.board_features import BoardFeatures, oneHot
from whitechapel.env.rl.observations.common_features import CommonFeatures
from whitechapel.env.rl.views.police_view import PoliceView

# the police's part of the turn, each a one-hot column (its name in POLICE_GLOBALS)
POLICE_PHASES = {
    TurnPhase.policeMove: "move",
    TurnPhase.policeClues: "choose_action",
    TurnPhase.policeSearching: "continue_search",
}
POLICE_SPOT_FEATURES = [
    "location_belief",
    "hideout_belief",
    "crime_scene_tonight",
    "crime_scene_earlier",
    "clue",
    "searched_empty",
    "arrest_failed",
    "choosable_now",
    "searched_by_active",
    "red_marked",
]
POLICE_CROSSING_FEATURES = [f"officer_{i + 1}_here" for i in range(len(OFFICERS))] + [
    "active_officer_here",
    "moved_this_turn",
    "yellow_marked",
]
POLICE_GLOBALS = (
    [f"night_{n}" for n in range(len(NIGHTS))]
    + ["moves_left", "coach_left", "alley_left"]
    + [f"phase_{column}" for column in POLICE_PHASES.values()]
    + [f"active_officer_{i + 1}" for i in range(len(OFFICERS))]
    + [f"jack_last_move_{k.value}" for k in MoveKind]
)


class PoliceObservation:
    """What the police observe: the public information and their belief."""

    def __init__(self, board: BoardFeatures):
        self.board = board

    def space(self) -> spaces.Dict:
        board = self.board
        return spaces.Dict(
            {
                "spots": _box(board.spotCount, len(POLICE_SPOT_FEATURES)),
                "crossings": _box(board.crossingCount, len(POLICE_CROSSING_FEATURES)),
                "globals": _box(len(POLICE_GLOBALS)),
            }
        )

    def observe(self, view: PoliceView) -> dict[str, np.ndarray]:
        board, phase = self.board, view.phase()
        common = CommonFeatures.of(view, board)
        active = _activeOfficer(view)
        belief = view.belief()
        spots = np.stack(  # the columns of POLICE_SPOT_FEATURES
            [belief.locationBelief().astype(np.float32), belief.hideoutBelief().astype(np.float32)]
            + common.public
            + [board.spots(view.choosableSpots()), board.spots(view.searchedSpots()), board.red],
            axis=1,
        )
        activeHere = common.officers[:, active] if active >= 0 else np.zeros(board.crossingCount, np.float32)
        moved = self._movedThisTurn(view, phase, view.actor().actorType)
        return {
            "spots": spots,
            # the columns of POLICE_CROSSING_FEATURES
            "crossings": np.concatenate(
                [common.officers, activeHere[:, None], moved[:, None], board.yellow[:, None]], axis=1
            ),
            "globals": np.concatenate(  # the values of POLICE_GLOBALS
                [
                    common.night,
                    common.resources,
                    _phase(phase),
                    oneHot(active, len(OFFICERS)),
                    _lastMove(view),
                ]
            ),
        }

    def _movedThisTurn(self, view: PoliceView, phase: TurnPhase, active: ActorType) -> np.ndarray:
        """Per crossing, whether an officer who has moved this turn stands on it:
        while moving, the officers before the active one (they move in order
        1..5); after the moves, all of them."""
        done = officersBefore(active) if phase is TurnPhase.policeMove else OFFICERS
        positions = view.officers()
        moved = np.zeros(self.board.crossingCount, np.float32)
        moved[[positions[officer].idx for officer in done if officer in positions]] = 1
        return moved


def _activeOfficer(view: PoliceView) -> int:
    """The active officer's place in OFFICERS (-1: no officer is active)."""
    actorType = view.actor().actorType
    return OFFICERS.index(actorType) if actorType in OFFICERS else -1


def _phase(phase: TurnPhase) -> np.ndarray:
    """The POLICE_PHASES one-hot (all zero outside the police's turn)."""
    return oneHot(list(POLICE_PHASES).index(phase) if phase in POLICE_PHASES else -1, len(POLICE_PHASES))


def _lastMove(view: PoliceView) -> np.ndarray:
    """The MoveKind one-hot of Jack's last move (public: the move track); zeros before his first."""
    kind = view.lastMoveKind()
    return oneHot(list(MoveKind).index(kind) if kind is not None else -1, len(MoveKind))


def _box(*shape: int) -> spaces.Box:
    return spaces.Box(0, 1, shape, np.float32)

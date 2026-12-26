import numpy as np
from gymnasium import spaces

from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.nights import NIGHTS
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.env.rl.observations.board_features import BoardFeatures
from whitechapel.env.rl.observations.common_features import CommonFeatures
from whitechapel.env.rl.views.jack_view import JackView

JACK_SPOT_FEATURES = [
    "jack_here",
    "hideout",
    "crime_scene_tonight",
    "crime_scene_earlier",
    "clue",
    "searched_empty",
    "arrest_failed",
    "red_marked",
    "hideout_distance",  # shortest normal-move path to Jack's hideout / longest such path
]
JACK_CROSSING_FEATURES = [f"officer_{i + 1}_here" for i in range(len(OFFICERS))] + ["yellow_marked"]
JACK_GLOBALS = [f"night_{n}" for n in range(len(NIGHTS))] + [
    "moves_left",
    "coach_left",
    "alley_left",
    "coach_second_leg",
    "declare_pending",
]


class JackObservation:
    """What Jack observes: only what a Jack player sees."""

    def __init__(self, board: BoardFeatures):
        self.board = board

    def space(self) -> spaces.Dict:
        return spaces.Dict(
            {
                "spots": _box(self.board.spotCount, len(JACK_SPOT_FEATURES)),
                "crossings": _box(self.board.crossingCount, len(JACK_CROSSING_FEATURES)),
                "globals": _box(len(JACK_GLOBALS)),
            }
        )

    def observe(self, view: JackView) -> dict[str, np.ndarray]:
        board = self.board
        common = CommonFeatures.of(view, board)
        spots = np.stack(  # the columns of JACK_SPOT_FEATURES
            [board.spots([view.location()]), board.spots([view.hideout()])]
            + common.public
            + [board.red, board.distance[:, _hideoutSpot(view)]],
            axis=1,
        )
        flags = np.array([float(view.coachInProgress()), float(view.phase() is TurnPhase.jackDeclares)], np.float32)
        return {
            "spots": spots,
            "crossings": np.concatenate([common.officers, board.yellow[:, None]], axis=1),
            "globals": np.concatenate([common.night, common.resources, flags]),
        }


def _hideoutSpot(view: JackView) -> int:
    """Jack's hideout (its spot idx)."""
    hideout = view.hideout()
    if hideout is None:
        raise ValueError("Jack's hideout isn't known")
    return hideout.idx


def _box(*shape: int) -> spaces.Box:
    return spaces.Box(0, 1, shape, np.float32)

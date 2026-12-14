from dataclasses import dataclass

import numpy as np

from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.move_track import MOST_MOVES
from whitechapel.env.components.track.nights import LAST_NIGHT, MOST_ALLEY_MOVES, MOST_COACH_MOVES, NIGHTS
from whitechapel.env.engine import Engine
from whitechapel.env.rl.observations.board_features import BoardFeatures


@dataclass(frozen=True, eq=False)
class CommonFeatures:
    """The columns both sides observe alike, all of them public.

    officers: (crossings, officers) 1 where each officer stands; night: the
    night's one-hot; resources: Jack's moves, coaches and alleys left, scaled;
    public: per spot, the public record's five columns (crime scenes tonight and
    earlier, clues, empty searches, failed arrests)."""

    officers: np.ndarray
    night: np.ndarray
    resources: np.ndarray
    public: list[np.ndarray]

    @classmethod
    def of(cls, game: Engine, board: BoardFeatures) -> "CommonFeatures":
        trackingFacade, record = game.trackingFacade, game.trackingFacade.publicRecord
        officers = np.zeros((board.crossingCount, len(OFFICERS)), np.float32)
        for officer, loc in trackingFacade.policePositions().items():
            officers[loc.idx, OFFICERS.index(officer)] = 1
        tokens = trackingFacade.tokens()
        resources = np.array(
            [
                trackingFacade.movesLeft() / MOST_MOVES,
                min(tokens.coach, MOST_COACH_MOVES) / MOST_COACH_MOVES,
                min(tokens.alley, MOST_ALLEY_MOVES) / MOST_ALLEY_MOVES,
            ],
            np.float32,
        )
        public = [
            board.spots(record.crimeScenesTonight),
            board.spots(record.crimeScenesEarlier),
            board.spots(record.cluesTonight),
            board.spots(record.emptyTonight),
            board.spots(record.failedArrestsTonight),
        ]
        night = np.eye(len(NIGHTS), dtype=np.float32)[min(trackingFacade.night(), LAST_NIGHT)]
        return cls(officers, night, resources, public)

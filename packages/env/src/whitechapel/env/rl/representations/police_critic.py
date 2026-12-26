import numpy as np
from gymnasium import spaces

from thoth.core.graph_spec import GraphSpec
from thoth.core.observation_keys import PRIVILEGED
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import CRITIC_REPRESENTATIONS
from whitechapel.env.engine import Engine
from whitechapel.env.rl.board_encoding import encoding
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.graph import PRIVILEGED_FIELDS, policeCriticGraph
from whitechapel.env.rl.side import Side


@CRITIC_REPRESENTATIONS.register(Side.police, DEFAULT_REPRESENTATION)
class PoliceCritic:
    """The police's critic: their observation, and the hidden truth per spot
    (Jack's spot and hideout, and every spot's path length to each), which the
    police's network may also learn to predict (env/rl/graph.py)."""

    def space(self, actorParts: spaces.Dict) -> spaces.Dict:
        spots = encoding().board.spotCount
        truth = spaces.Dict({field: spaces.Box(0, 1, (spots,), np.float32) for field in PRIVILEGED_FIELDS})
        return spaces.Dict({**actorParts.spaces, PRIVILEGED: truth})

    def observation(self, env: WhitechapelEnv, actorObservation: dict) -> dict:
        return {PRIVILEGED: hiddenTruth(env.game)}

    def graph(self, actorGraph: GraphSpec | None) -> GraphSpec:
        return policeCriticGraph()


def hiddenTruth(game: Engine) -> dict[str, np.ndarray]:
    """Jack's spot and hideout, and every spot's path length to each; zeros
    where the engine doesn't know them (a reported Jack, played outside it)."""
    trackingFacade, board = game.trackingFacade, encoding().board
    jack, hideout = trackingFacade.jackLocation(), trackingFacade.hideout()
    unknown = np.zeros(board.spotCount, np.float32)
    return {
        "jack_location": board.spots([jack]),
        "hideout": board.spots([hideout]),
        "jack_distance": board.distance[:, jack.idx] if jack is not None else unknown,
        "hideout_distance": board.distance[:, hideout.idx] if hideout is not None else unknown,
    }

import numpy as np
from gymnasium import spaces

from thoth.core.graph_spec import GraphSpec
from thoth.core.observation_keys import PRIVILEGED
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import CRITIC_REPRESENTATIONS
from toychase.toy_board import NODES
from toychase.toy_env import ToyEnv
from toychase.toy_graph import HOME, chaserCriticGraph
from toychase.toy_side import ToySide


@CRITIC_REPRESENTATIONS.register(ToySide.chaser, DEFAULT_REPRESENTATION)
class ChaserCritic:
    """The chaser's critic: the actor's observation, and where home is (hidden
    from the chaser) as a feature per cell, which the chaser's network may also
    learn to predict (toy_graph.py)."""

    def space(self, actorParts: spaces.Dict) -> spaces.Dict:
        hidden = spaces.Dict({HOME: spaces.Box(0, 1, (NODES,), np.float32)})
        return spaces.Dict({**actorParts.spaces, PRIVILEGED: hidden})

    def observation(self, env: ToyEnv, actorObservation: dict) -> dict:
        home = np.zeros(NODES, np.float32)
        home[env.home] = 1
        return {PRIVILEGED: {HOME: home}}

    def graph(self, actorGraph: GraphSpec | None) -> GraphSpec:
        return chaserCriticGraph()

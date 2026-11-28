"""Pluggable rewards (doc/rl-review.md R5, B2).

  outcome:  zero-sum, +1 for the winner and -1 for the loser, at game end.
  shaping:  potential-based, F = gamma * phi(next decision) - phi(this decision),
            which speeds up learning without changing which strategy is best.
            phi is 0 at game end.
    jack:   phi = -jack_distance * dist(Jack, hideout) / maxDist
    police: phi = police_location * log(belief at Jack's true spot + eps)
                + police_hideout  * log(hideout belief at the true hideout + eps)
            uses hidden information, which is fine for a reward: the policy never
            sees it when acting.
Set a weight to 0 to switch a component off.
"""

from dataclasses import dataclass

import numpy as np

from components.track.BeliefTracker import _distances
from rl.common import Side


@dataclass
class RewardConfig:
    outcome: float = 1.0
    jack_distance: float = 1.0  # 0.1 was too weak to guide exploration (stage 0)
    police_location: float = 0.1
    police_hideout: float = 0.05
    gamma_jack: float = 0.99
    gamma_police: float = 0.997
    eps: float = 1e-3

    def gamma(self, agent: Side) -> float:
        return self.gamma_jack if agent == Side.jack else self.gamma_police


class Potentials:
    def __init__(self, config: RewardConfig, gf):
        self.config = config
        self.dist = _distances(gf)  # spot-to-spot path lengths, cached per process
        self.maxDist = float(self.dist[self.dist < 10_000].max())

    def __call__(self, agent: Side, game) -> float:
        tf, c = game.trackingFacade, self.config
        if agent == Side.jack:
            if not c.jack_distance:
                return 0.0
            d = self.dist[tf.getJackLoc().idx, tf.getJackGoal().idx]
            return -c.jack_distance * min(d / self.maxDist, 1.0)
        bt = tf.beliefTracker
        phi = 0.0
        if c.police_location:
            phi += c.police_location * np.log(bt.locBeliefVector()[tf.getJackLoc().idx] + c.eps)
        if c.police_hideout:
            phi += c.police_hideout * np.log(bt.hideoutBeliefVector()[tf.getJackGoal().idx] + c.eps)
        return float(phi)

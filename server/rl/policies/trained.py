import random
from pathlib import Path
from typing import Union

import numpy as np
import torch

from rl.checkpoints import loadActor
from rl.side import Side
from rl.env import WhitechapelEnv
from rl.networks import batch
from rl.policies.base import Policy


class TrainedPolicy(Policy):
    """A trained network (a checkpoint, rl/checkpoints.py) as a policy. It plays
    from its side's observation, as in training.

    greedy: always the most likely action; otherwise sample, as in training.
    Sampling uses its own generator (seeded with `seed`) and leaves the shared
    `rng` alone, so the opponent's random choices don't depend on this policy.
    """

    def __init__(self, path: Union[str, Path], greedy: bool = False, seed: int = 0):
        self.path = Path(path)
        self.actor, side, self.meta = loadActor(self.path)
        super().__init__(side)
        self.readsBelief = self.side == Side.police  # police networks observe the belief
        self.greedy = greedy
        self.rng = np.random.default_rng(seed)  # picklable, unlike a torch generator

    @property
    def name(self) -> str:
        return f"{self.path.parent.name}/{self.path.name}"

    def probabilities(self, env: WhitechapelEnv) -> np.ndarray:
        """The network's probability for every action (illegal ones ~0)."""
        with torch.no_grad():
            logits, _ = self.actor(batch(env.observe(self.side)))
        probs = torch.softmax(logits[0].double(), dim=0).numpy()
        return probs / probs.sum()

    def act(self, env: WhitechapelEnv, rng: random.Random) -> int:
        probs = self.probabilities(env)
        if self.greedy:
            return int(probs.argmax())
        return int(self.rng.choice(len(probs), p=probs))

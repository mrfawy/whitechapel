import random
from pathlib import Path

import numpy as np
import torch

from rl.checkpoint import Checkpoint
from rl.env import WhitechapelEnv
from rl.networks import batch
from rl.policies.base import Policy
from rl.side import Side


class TrainedPolicy(Policy):
    """A trained network (a checkpoint, rl/checkpoint.py) as a policy. It plays
    from its side's observation, as in training.

    greedy: always the most likely action; otherwise sample, as in training.
    Sampling uses its own generator (seeded with `seed`) and leaves the shared
    `rng` alone, so the opponent's random choices don't depend on this policy.
    """

    def __init__(self, path: str | Path, greedy: bool = False, seed: int = 0):
        self.path = Path(path)
        checkpoint = Checkpoint.load(self.path)
        self.actor, self.meta = checkpoint.player(), checkpoint.meta
        super().__init__(checkpoint.side)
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

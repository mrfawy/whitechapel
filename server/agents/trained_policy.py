import random
from pathlib import Path

import numpy as np
import torch

from agents.checkpoint import Checkpoint
from agents.metric import Metric
from agents.networks import batch
from rl.policies.base import Policy
from rl.policies.game_view import GameView
from rl.side import Side


class TrainedPolicy(Policy):
    """A trained network (a checkpoint, agents/checkpoint.py) as a policy. It plays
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

    @property
    def label(self) -> str:
        """Its name, run, and the rate it was saved at."""
        if not self.meta:
            return self.name
        metric = Metric(self.meta.get("metric", Metric.win.value))
        return f"{self.name} (run {self.meta.get('run')}, {metric.value} rate {self.meta.get(metric.rateKey, 0):.0%})"

    def probabilities(self, env: GameView) -> np.ndarray:
        """The network's probability for every action (illegal ones ~0)."""
        with torch.no_grad():
            logits, _ = self.actor(batch(env.observe(self.side)))
        probs = torch.softmax(logits[0].double(), dim=0).numpy()
        return probs / probs.sum()

    def topActions(self, env: GameView, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """The `k` legal actions the network finds likeliest, with their probabilities."""
        probs = self.probabilities(env)
        best = sorted(env.legalActions(), key=lambda action: -probs[action])[:k]
        return [(int(action), float(probs[action])) for action in best]

    def act(self, env: GameView, rng: random.Random) -> int:
        probs = self.probabilities(env)
        if self.greedy:
            return int(probs.argmax())
        return int(self.rng.choice(len(probs), p=probs))

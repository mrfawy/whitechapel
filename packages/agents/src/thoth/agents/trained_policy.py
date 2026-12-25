import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import batch
from thoth.agents.networks.auxiliary_learner import AuxiliaryLearner
from thoth.core.game import Game
from thoth.core.metrics import WIN, rateKey
from thoth.core.observation_keys import ACTION_MASK
from thoth.core.seats import playsAs
from thoth.core.side import Side

SAMPLING_SEED_BITS = 64  # the seed of a game's sampling, drawn from the game's stream


class TrainedPolicy:
    """A trained network (a checkpoint, agents/checkpoint.py) as a policy
    (core.policy.Policy). It plays from its side's observation, as in
    training: in any environment of its game whose `observe(side)` gives the
    observation and action mask. In a symmetric game it plays either seat,
    whichever seat it was trained from (core/seats.py).

    greedy: always the most likely action; otherwise sample, as in training.
    Sampling uses its own generator, seeded at each game's start from that
    game's random stream (`startEpisode`'s rng, which the game's seed starts),
    so a game's moves depend only on its seed and its players: never on the
    games played before it, or on which worker or match played it. Its moves
    draw nothing from the shared `rng`, so the opponent's random choices don't
    depend on them.
    """

    def __init__(self, game: Game, path: str | Path, side: Side, *, greedy: bool = False):
        self.path = Path(path)
        checkpoint = Checkpoint.load(self.path)
        if not playsAs(game, checkpoint.side, side):
            raise ValueError(f"{path} plays {checkpoint.side}, not {side.value}")
        self.side = side
        self.actor, self.meta = checkpoint.player(game), checkpoint.meta
        self.reads = game.observationReads(side)  # what its observation needs the env to run
        self.greedy = greedy
        self.rng = np.random.default_rng(0)  # picklable, unlike a torch generator; each game seeds it (startEpisode)

    @property
    def name(self) -> str:
        return f"{self.path.parent.name}/{self.path.name}"

    @property
    def label(self) -> str:
        """Its name, run, and the rate it was saved at."""
        if not self.meta:
            return self.name
        metric = self.meta.get("metric", WIN)
        return f"{self.name} (run {self.meta.get('run')}, {metric} rate {self.meta.get(rateKey(metric), 0):.0%})"

    def startEpisode(self, rng: random.Random) -> None:
        """The game's sampling seeded from the game's own stream: one draw of it."""
        self.rng = np.random.default_rng(rng.getrandbits(SAMPLING_SEED_BITS))

    def probabilities(self, env: Any) -> np.ndarray:
        """The network's probability for every action (illegal ones ~0)."""
        return self._probabilities(env.observe(self.side))

    def topActions(self, env: Any, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """The `k` legal actions the network finds likeliest, with their probabilities."""
        observation = env.observe(self.side)
        probs = self._probabilities(observation)
        legal = np.flatnonzero(observation[ACTION_MASK])
        best = sorted(legal, key=lambda action: -probs[action])[:k]
        return [(int(action), float(probs[action])) for action in best]

    def auxiliary(self, env: Any) -> dict[str, np.ndarray]:
        """What its auxiliary heads predict at the position, a distribution over
        each target's nodes, by the target's name; {} for a network without heads."""
        if not isinstance(self.actor, AuxiliaryLearner):
            return {}
        with torch.no_grad():
            predicted = self.actor.auxiliaryPredictions(batch(env.observe(self.side)))
        return {name: probabilities[0].double().numpy() for name, probabilities in predicted.items()}

    def act(self, env: Any, rng: random.Random) -> int:
        probs = self.probabilities(env)
        if self.greedy:
            return int(probs.argmax())
        return int(self.rng.choice(len(probs), p=probs))

    def _probabilities(self, observation: dict) -> np.ndarray:
        with torch.no_grad():
            logits, _ = self.actor(batch(observation))
        probs = torch.softmax(logits[0].double(), dim=0).numpy()
        return probs / probs.sum()

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"

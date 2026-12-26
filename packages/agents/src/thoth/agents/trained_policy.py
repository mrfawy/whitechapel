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
from thoth.core.represented_side import RepresentedSide
from thoth.core.seats import playsAs
from thoth.core.side import Side

SAMPLING_SEED_BITS = 64  # the seed of a game's sampling, drawn from the game's stream


class TrainedPolicy:
    """A trained network (a checkpoint, agents/checkpoint.py) as a policy
    (core.policy.Policy). It plays from its side's observation, as in
    training: through the representations its checkpoint names
    (core/represented_side.py), in any game of its kind that gives each side's
    view (core/viewed_game.py: the game's environment, a play session). In a
    symmetric game it plays either seat, whichever seat it was trained from
    (core/seats.py).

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
        self.represented = RepresentedSide(game.side(checkpoint.side), checkpoint.network.representations)
        self.reads = self.represented.reads  # what its representation needs the env to run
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

    def probabilities(self, env: Any) -> dict[int, float]:
        """The network's probability of each legal game action, by the action."""
        observed = self.represented.observed(env, self.side)
        probs = self._probabilities(observed.observation)
        return {observed.gameAction(choice): float(probs[choice]) for choice in observed.choices}

    def topActions(self, env: Any, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """The `k` legal game actions the network finds likeliest, with their probabilities."""
        observed = self.represented.observed(env, self.side)
        probs = self._probabilities(observed.observation)
        best = sorted(observed.choices, key=lambda choice: -probs[choice])[:k]
        return [(observed.gameAction(choice), float(probs[choice])) for choice in best]

    def auxiliary(self, env: Any) -> dict[str, np.ndarray]:
        """What its auxiliary heads predict at the position, a distribution over
        each target's nodes, by the target's name; {} for a network without heads."""
        if not isinstance(self.actor, AuxiliaryLearner):
            return {}
        with torch.no_grad():
            predicted = self.actor.auxiliaryPredictions(batch(self.represented.observed(env, self.side).observation))
        return {name: probabilities[0].double().numpy() for name, probabilities in predicted.items()}

    def act(self, env: Any, rng: random.Random) -> int:
        observed = self.represented.observed(env, self.side)
        probs = self._probabilities(observed.observation)
        choice = int(probs.argmax()) if self.greedy else int(self.rng.choice(len(probs), p=probs))
        return observed.gameAction(choice)

    def _probabilities(self, observation: dict) -> np.ndarray:
        with torch.no_grad():
            logits, _ = self.actor(batch(observation))
        probs = torch.softmax(logits[0].double(), dim=0).numpy()
        return probs / probs.sum()

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"

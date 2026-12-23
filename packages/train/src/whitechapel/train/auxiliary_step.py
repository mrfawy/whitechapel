from collections import defaultdict

import numpy as np
import torch
from tianshou.data.types import ObsBatchProtocol
from torch.distributions import Categorical, kl_divergence

from whitechapel.agents.networks import AuxiliaryLearner
from whitechapel.train.auxiliary_config import AuxiliaryConfig

GUARD = "kl"  # the logged measure of the guard: KL(policy before the step || now), on the step's minibatches


class AuxiliaryStep:
    """The training step of an actor's auxiliary heads (doc/auxiliary-heads.md),
    run after PPO's update on the same decisions: `passes` passes over them in
    minibatches, each an optimizer step (its own Adam, over every weight of the
    actor: its graph network, its heads) on

        weight * the heads' loss + cloneWeight * KL(policy before the step || now)

    The KL is the guard: shaping what the network knows must not move what it
    plays (Phasic Policy Gradient's behaviour cloning, Cobbe et al. 2021). It
    never learns what a target means: it steps on the actor's `auxiliaryLoss`
    and logs its parts by their names."""

    def __init__(self, actor: AuxiliaryLearner, config: AuxiliaryConfig, maxGradNorm: float):
        self.actor, self.config, self.maxGradNorm = actor, config, maxGradNorm
        self.optimizer = torch.optim.Adam(actor.parameters(), lr=config.learningRate)

    def run(self, batch: ObsBatchProtocol, batchSize: int | None) -> dict[str, float]:
        """The step on `batch` (PPO's decisions), in minibatches of `batchSize`
        (None: all at once); each measure's mean over its minibatches, by name:
        `<target>/loss`, `<target>/one_of_n` and the guard's `kl`."""
        size = batchSize or len(batch)
        before = self._logits(batch, size)
        measures: defaultdict[str, list[float]] = defaultdict(list)
        for _ in range(self.config.passes):
            for indices in _minibatches(len(batch), size):
                for name, value in self._step(batch[indices], before[indices]).items():
                    measures[name].append(value)
        return {name: float(np.mean(values)) for name, values in measures.items()}

    def _logits(self, batch: ObsBatchProtocol, size: int) -> torch.Tensor:
        """The policy's logits on every decision before the step, kept without gradients."""
        with torch.no_grad():
            return torch.cat([self.actor(batch[start : start + size].obs)[0] for start in range(0, len(batch), size)])

    def _step(self, minibatch: ObsBatchProtocol, before: torch.Tensor) -> dict[str, float]:
        """One optimizer step on a minibatch; what it measured."""
        loss = self.actor.auxiliaryLoss(minibatch.obs)
        guard = kl_divergence(Categorical(logits=before), Categorical(logits=loss.logits)).mean()
        self.optimizer.zero_grad()
        (self.config.weight * loss.total + self.config.cloneWeight * guard).backward()
        torch.nn.utils.clip_grad_norm_(list(self.actor.parameters()), self.maxGradNorm)
        self.optimizer.step()
        measured = {f"{name}/loss": value for name, value in loss.parts.items()}
        measured |= {f"{name}/one_of_n": value for name, value in loss.oneOfN.items()}
        return measured | {GUARD: guard.item()}


def _minibatches(size: int, minibatch: int) -> list[np.ndarray]:
    """The decisions' indices, shuffled, in minibatches of at least `minibatch`
    (the last, smaller one merged into the one before, as PPO's)."""
    return np.array_split(np.random.permutation(size), max(1, size // minibatch))

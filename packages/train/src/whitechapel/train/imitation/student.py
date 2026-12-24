from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import AuxiliaryLearner, AuxiliaryLoss
from whitechapel.agents.paths import checkpointPath
from whitechapel.core.game import Game
from whitechapel.train.device import trainingDevice
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.epoch_losses import EpochLosses
from whitechapel.train.imitation.holdout_score import HoldoutScore
from whitechapel.train.imitation.imitation_task import ImitationTask

BATCH = 256
LEARNING_RATE = 1e-3
VALUE_WEIGHT = 0.5  # as in PPO's loss


class Student:
    """The network an imitation trains (doc/imitation-learning.md): a new
    actor and critic of the task's shape, or the checkpoint's it starts from,
    and their optimizer, kept across DAgger's rounds so each round continues
    from the last."""

    def __init__(self, game: Game, task: ImitationTask):
        self.task = task
        device = trainingDevice()
        start = Checkpoint.load(checkpointPath(task.start)) if task.start else None
        actor, critic = (start or Checkpoint.new(game, task.side, task.network, {})).networks(game)
        self.actor, self.critic = actor.to(device), critic.to(device)
        self.optimizer = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=LEARNING_RATE)
        self.rng = np.random.default_rng(task.seed)

    def trainEpoch(self, training: Demonstrations) -> EpochLosses:
        """One pass over the recording: the actor learns the teacher's labels on
        every decision, the critic the returns of the decisions it is judged on
        (Demonstrations.judged), and an actor with auxiliary heads also learns
        their targets from the recording's truth (doc/auxiliary-heads.md): its
        loss is added, weighted, to the move loss. Returns the mean losses."""
        self.actor.train()
        self.critic.train()
        device = next(self.actor.parameters()).device
        moveLoss = valueLoss = 0.0
        judgedRows = 0
        heads: defaultdict[str, list[float]] = defaultdict(list)
        for observations, labels, returns, judged in training.batches(BATCH, self.rng):
            logits, auxiliary = self._actorLosses(observations)
            move = functional.cross_entropy(logits, torch.as_tensor(labels, device=device))
            mask = torch.as_tensor(judged, device=device)
            values = self.critic(observations).squeeze(-1)[mask]
            value = (
                functional.mse_loss(values, torch.as_tensor(returns, device=device)[mask])
                if bool(mask.any())
                else values.sum()  # no row to judge in this batch: no value loss
            )
            extra = self.task.auxiliary.weight * auxiliary.total if auxiliary is not None else 0.0
            self.optimizer.zero_grad()
            (move + VALUE_WEIGHT * value + extra).backward()
            self.optimizer.step()
            moveLoss += move.item() * len(labels)
            valueLoss += value.item() * int(mask.sum())
            judgedRows += int(mask.sum())
            for name, n in auxiliary.oneOfN.items() if auxiliary is not None else ():
                heads[name].append(n)
        means = {name: float(np.mean(values)) for name, values in heads.items()}
        return EpochLosses(moveLoss / max(1, len(training)), valueLoss / max(1, judgedRows), means)

    def _actorLosses(self, observations) -> tuple[torch.Tensor, AuxiliaryLoss | None]:
        """The actor's logits, and its auxiliary heads' loss from the same pass when it has heads."""
        if isinstance(self.actor, AuxiliaryLearner):
            auxiliary = self.actor.auxiliaryLoss(observations)
            return auxiliary.logits, auxiliary
        logits, _ = self.actor(observations)
        return logits, None

    def score(self, holdout: Demonstrations) -> HoldoutScore:
        """Its agreement with the labels and its critic's error on `holdout`, decision by decision."""
        self.actor.eval()
        self.critic.eval()
        agreed, errors = [], []
        with torch.no_grad():
            for observations, labels, returns, judged in holdout.batches(BATCH):
                logits, _ = self.actor(observations)
                agreed.append(logits.argmax(dim=1).cpu().numpy() == labels)
                values = self.critic(observations).squeeze(-1).cpu().numpy()
                errors.append(((values - returns) ** 2)[judged])
        return HoldoutScore(np.concatenate(agreed), np.concatenate(errors))


def agreement(actor: torch.nn.Module, holdout: Demonstrations) -> float:
    """How often the actor's likeliest move is the label."""
    actor.eval()
    same = 0
    with torch.no_grad():
        for observations, labels, _, _ in holdout.batches(BATCH):
            logits, _ = actor(observations)
            same += int((logits.argmax(dim=1).cpu().numpy() == labels).sum())
    return same / max(1, len(holdout))

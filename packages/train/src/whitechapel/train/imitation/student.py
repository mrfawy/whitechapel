from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.core.game import Game
from whitechapel.train.device import trainingDevice
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.holdout_score import HoldoutScore
from whitechapel.train.imitation.imitation_task import ImitationTask

BATCH = 256
LEARNING_RATE = 1e-3
VALUE_WEIGHT = 0.5  # as in PPO's loss


class Student:
    """The network an imitation trains (doc/imitation-learning.md): an actor and
    a critic of the task's shape, new or as the last round left them, and their
    optimizer. Each round continues the last round's network with a fresh
    optimizer: a round may run in another process than the one before."""

    def __init__(self, game: Game, task: ImitationTask, start: Path | None = None):
        """A new network of the task's shape, or the one a finished round saved at `start`."""
        self.task = task
        device = trainingDevice()
        saved = Checkpoint.load(start) if start is not None else Checkpoint.new(game, task.population, task.network, {})
        actor, critic = saved.networks(game)
        self.actor, self.critic = actor.to(device), critic.to(device)
        self.optimizer = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=LEARNING_RATE)
        self.rng = np.random.default_rng(task.seed)

    def trainEpoch(self, training: Demonstrations) -> tuple[float, float]:
        """One pass over the recording: the actor learns the teacher's labels on
        every decision, the critic the returns of the decisions it is judged on
        (Demonstrations.judged). Returns the mean move and value losses."""
        self.actor.train()
        self.critic.train()
        device = next(self.actor.parameters()).device
        moveLoss = valueLoss = 0.0
        judgedRows = 0
        for observations, labels, returns, judged in training.batches(BATCH, self.rng):
            logits, _ = self.actor(observations)
            move = functional.cross_entropy(logits, torch.as_tensor(labels, device=device))
            mask = torch.as_tensor(judged, device=device)
            values = self.critic(observations).squeeze(-1)[mask]
            value = (
                functional.mse_loss(values, torch.as_tensor(returns, device=device)[mask])
                if bool(mask.any())
                else values.sum()  # no row to judge in this batch: no value loss
            )
            self.optimizer.zero_grad()
            (move + VALUE_WEIGHT * value).backward()
            self.optimizer.step()
            moveLoss += move.item() * len(labels)
            valueLoss += value.item() * int(mask.sum())
            judgedRows += int(mask.sum())
        return moveLoss / max(1, len(training)), valueLoss / max(1, judgedRows)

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

    def save(self, path, meta: dict) -> None:
        Checkpoint.of(self.task.population, self.task.network, self.actor, self.critic, meta).save(path)


def agreement(actor: torch.nn.Module, holdout: Demonstrations) -> float:
    """How often the actor's likeliest move is the label."""
    actor.eval()
    same = 0
    with torch.no_grad():
        for observations, labels, _, _ in holdout.batches(BATCH):
            logits, _ = actor(observations)
            same += int((logits.argmax(dim=1).cpu().numpy() == labels).sum())
    return same / max(1, len(holdout))

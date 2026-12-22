import numpy as np
import torch
from torch.nn import functional

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.networks.tensors import deviceOf
from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train.device import trainingDevice
from whitechapel.train.diagnostics.critic_decisions import CriticDecisions
from whitechapel.train.diagnostics.return_target import ReturnTarget

BATCH = 256
LEARNING_RATE = 1e-3  # Adam's


class FreshCritic:
    """A new critic of a network's shape (its weights drawn from torch's
    generator, seeded), trained offline to predict one return target of
    recorded decisions: what a critic could learn from the positions, apart
    from how the network's own critic was trained."""

    def __init__(self, game: Game, players: Population, network: NetworkSpec, seed: int):
        torch.manual_seed(seed)
        _, critic = Checkpoint.new(game, players, network, {}).networks(game)
        self.critic = critic.to(trainingDevice())
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=LEARNING_RATE)
        self.rng = np.random.default_rng(seed)

    def trainEpoch(self, decisions: CriticDecisions, target: ReturnTarget) -> None:
        """One pass over the decisions, shuffled, in batches of BATCH."""
        self.critic.train()
        returns = torch.as_tensor(decisions.returns[target], device=deviceOf(self.critic))
        order = self.rng.permutation(len(decisions))
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            values = self.critic(decisions.observations(rows)).squeeze(-1)
            loss = functional.mse_loss(values, returns[torch.as_tensor(rows, device=returns.device)])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def values(self, decisions: CriticDecisions) -> np.ndarray:
        """Its value of each decision's position."""
        self.critic.eval()
        rows = np.arange(len(decisions))
        parts = []
        with torch.no_grad():
            for start in range(0, len(rows), BATCH):
                values = self.critic(decisions.observations(rows[start : start + BATCH]))
                parts.append(values.squeeze(-1).cpu().numpy())
        return np.concatenate(parts)

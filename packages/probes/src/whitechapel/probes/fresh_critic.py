"""A fresh critic next to the run's (the `critic` probe's `fresh`): a new
critic of the run's critic's shape (the run's network spec, built as agents
builds every critic) learns the learner's returns at its positions in every
other game of the trace (the first, third, ...), and both critics are judged
on the positions of the other games, which neither the fresh one nor (being
evaluation games) the run's learned from. A run's critic that explains much
less than a fresh one there has learned less than its inputs allow; both low,
the returns are noise its inputs can't tell apart. Seeded, a bounded number
of epochs, on the CPU, so it answers the same every time."""

from collections.abc import Sequence
from itertools import chain

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.core.game import Game
from whitechapel.core.returns import explainedShare
from whitechapel.core.side import Side
from whitechapel.probes.critic_options import CriticOptions
from whitechapel.probes.fresh_comparison import FreshComparison
from whitechapel.probes.judged_game import JudgedGame

BATCH = 256  # positions per step of the fresh critic's training


def freshComparison(
    game: Game, side: Side, checkpoint: Checkpoint, games: Sequence[JudgedGame], options: CriticOptions
) -> FreshComparison:
    """A fresh critic trained on the even games' positions, and both critics
    judged on the odd games'; `checkpoint` is the learner's (its network's spec)."""
    training, heldOut = games[0::2], games[1::2]
    with torch.random.fork_rng(devices=[]):  # the seed's weights, leaving torch's own generator as it was
        torch.manual_seed(options.seed)
        _, critic = Checkpoint.new(game, side, checkpoint.network, {}).networks(game)
    _train(critic, _positions(training), options)
    observations, returns = _positions(heldOut)
    runValues = list(chain.from_iterable(judged.values for judged in heldOut))
    fresh = _values(critic, observations, len(returns))
    return FreshComparison(len(returns), explainedShare(fresh, returns), explainedShare(runValues, returns))


def stacked(observations: Sequence[dict]) -> dict:
    """Observations (nested dicts of arrays) as one batch: each part stacked, as float32."""
    return {key: _stackedPart(observations, key) for key in observations[0]}


def _stackedPart(observations: Sequence[dict], key: str) -> dict | np.ndarray:
    """One part of the observations, stacked (a nested part, part by part)."""
    parts = [observation[key] for observation in observations]
    if isinstance(parts[0], dict):
        return stacked(parts)
    return np.stack([np.asarray(part, dtype=np.float32) for part in parts])


def _rows(batch: dict, rows: np.ndarray) -> dict:
    """These rows of a batch."""
    return {key: _rows(part, rows) if isinstance(part, dict) else part[rows] for key, part in batch.items()}


def _positions(games: Sequence[JudgedGame]) -> tuple[dict, list[float]]:
    """The games' positions as one batch of observations (empty: none), and their returns."""
    observations = list(chain.from_iterable(judged.observations for judged in games))
    returns = list(chain.from_iterable(judged.returns for judged in games))
    return (stacked(observations) if observations else {}), returns


def _train(critic: nn.Module, positions: tuple[dict, list[float]], options: CriticOptions) -> None:
    """The critic fitted to the returns (squared error), `options.epochs` passes in a seeded order."""
    observations, returns = positions
    if not returns:
        return
    targets = torch.as_tensor(returns, dtype=torch.float32)
    optimizer = torch.optim.Adam(critic.parameters(), lr=options.learningRate)
    order = np.random.default_rng(options.seed)
    critic.train()
    for _ in range(options.epochs):
        shuffled = order.permutation(len(returns))
        for start in range(0, len(returns), BATCH):
            rows = shuffled[start : start + BATCH]
            loss = functional.mse_loss(critic(_rows(observations, rows)).squeeze(-1), targets[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def _values(critic: nn.Module, observations: dict, positions: int) -> list[float]:
    """The critic's value at each position of the batch."""
    critic.eval()
    values: list[float] = []
    with torch.no_grad():
        for start in range(0, positions, BATCH):
            rows = np.arange(start, min(start + BATCH, positions))
            values += critic(_rows(observations, rows)).squeeze(-1).tolist()
    return values

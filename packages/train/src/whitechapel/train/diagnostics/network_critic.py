import torch
from torch import nn

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks.tensors import batch
from whitechapel.core.game import Game


def criticOf(game: Game, path: str) -> nn.Module | None:
    """A checkpoint's critic, ready to judge; None if it can't be rebuilt (an
    older checkpoint's critic may read fewer privileged parts than its game now gives)."""
    try:
        _, critic = Checkpoint.load(path).networks(game)
    except (RuntimeError, KeyError, ValueError):
        return None
    critic.eval()
    return critic


def valueOf(critic: nn.Module, observation: dict) -> float:
    """The critic's value of one observation."""
    with torch.no_grad():
        return float(critic(batch(observation)).squeeze())

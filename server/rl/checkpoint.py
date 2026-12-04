"""The checkpoint of a trained network: one `.pt` file holding the actor and
critic weights plus what's needed to rebuild them:
    {"side": "jack", "net": "gnn", "hidden": 64, "layers": 3, "head": 64, "headLayers": 2,
     "actor": ..., "critic": ..., "meta": {...}}
("head" is the heads' width.)
`meta` records the run (name, config, rate) for later reference.

Training runs save to `training/checkpoints/<run>/` (`best.pt` = highest
evaluation rate, `last.pt` = end of the run), next to the TensorBoard run of the
same name. To play a checkpoint, make it a policy:
`rl.policies.make(side, "path/to/best.pt")` (rl/policies/trained_policy.py).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from rl.env import WhitechapelEnv
from rl.networks import NetworkKind, NetworkSpec
from rl.side import Side


@dataclass
class Checkpoint:
    """A side's network: its kind and shape, the actor's and the critic's
    weights (state dicts), and the run's record. The one reader and writer of
    the file format."""

    side: Side
    network: NetworkSpec
    actor: dict[str, Any]
    critic: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, side: Side, network: NetworkSpec, actor: nn.Module, critic: nn.Module, meta: dict[str, Any]):
        """A checkpoint of these networks' current weights, copied to the CPU, so
        that it loads on any machine, a GPU's or not."""
        return cls(side, network, onCpu(actor.state_dict()), onCpu(critic.state_dict()), meta)

    @classmethod
    def new(cls, side: Side, network: NetworkSpec, meta: dict[str, Any]) -> "Checkpoint":
        """A new network of this spec, with random weights (torch's generator)."""
        env = WhitechapelEnv()
        actor, critic = network.build(side, env.observation_space(side), int(env.action_space(side).n))
        return cls.of(side, network, actor, critic, meta)

    @classmethod
    def load(cls, path: str | Path) -> "Checkpoint":
        saved = torch.load(path, map_location="cpu")
        # "head" (the heads' width) came after fast2's checkpoints, which have the small
        # heads, and "headLayers" after the police size experiment's, whose heads have 2 layers
        network = NetworkSpec(
            NetworkKind(saved["net"]),
            saved["hidden"],
            saved["layers"],
            saved.get("head", 0),
            saved.get("headLayers") if saved.get("head") else None,
        )
        return cls(Side(saved["side"]), network, saved["actor"], saved["critic"], saved["meta"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "side": self.side.value,
                "net": self.network.kind.value,
                "hidden": self.network.hidden,
                "layers": self.network.layers,
                "head": self.network.headWidth,
                "headLayers": self.network.headLayers,
                "actor": self.actor,
                "critic": self.critic,
                "meta": self.meta,
            },
            path,
        )

    def networks(self, env: WhitechapelEnv | None = None) -> tuple[nn.Module, nn.Module]:
        """(actor, critic) with these weights, to train on; `env` sizes them (a new one by default)."""
        actor, critic = self._build(env)
        actor.load_state_dict(self.actor)
        critic.load_state_dict(self.critic)
        return actor, critic

    def player(self, env: WhitechapelEnv | None = None) -> nn.Module:
        """The actor with these weights, ready to play (eval mode). Only the actor
        is loaded: the critics of older checkpoints read fewer privileged fields."""
        actor, _ = self._build(env)
        actor.load_state_dict(self.actor)
        actor.eval()
        return actor

    def _build(self, env: WhitechapelEnv | None) -> tuple[nn.Module, nn.Module]:
        env = env or WhitechapelEnv()
        return self.network.build(self.side, env.observation_space(self.side), int(env.action_space(self.side).n))


def onCpu(weights: dict[str, Any]) -> dict[str, Any]:
    return {name: value.cpu() if torch.is_tensor(value) else value for name, value in weights.items()}

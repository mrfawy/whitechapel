"""The checkpoint of a trained network: one `.pt` file holding the actor and
critic weights plus what's needed to rebuild them:
    {"side": "jack", "net": "gnn", "hidden": 64, "layers": 3, "head": 64, "headLayers": 2,
     "actor": ..., "critic": ..., "meta": {...}}
"net" is the kind of network (agents/networks/network_registry.py), and the
keys after it its shape, as that kind keeps it (a graph network's above: "head"
is the heads' width; the flat network's: {"net": "mlp", "hidden": 256}). The
shape keys are the actor's, and the critic's too unless "criticNet" holds the
critic's own, in the same keys:
    "criticNet": {"net": "mlp", "hidden": 32}
`meta` records the run (name, config, rate) for later reference. A graph actor
with auxiliary heads (doc/auxiliary-heads.md) has "auxiliary": True too, and
its heads' weights in "actor".

A checkpoint's weights load into a network of its shape exactly, with one
allowed difference: the auxiliary heads (agents/networks/auxiliary_learner.py),
which only training runs. A network with heads takes a checkpoint without them
(the heads start fresh, every other weight as saved), so a trained network can
go on training with heads; a network without heads takes one with them by
dropping them, so a trained network plays anywhere. Any other weight missing
or left over is an error, as ever.

Training runs save to `training/checkpoints/<run>/` (`best.pt` = highest
evaluation rate, `last.pt` = end of the run), next to the TensorBoard run of the
same name. To play a checkpoint, make it a policy:
`agents.makePolicy(game, side, "path/to/best.pt")` (agents/trained_policy.py).
"""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from gymnasium import spaces
from torch import nn

from whitechapel.agents.networks import NETWORKS, NetworkSpec
from whitechapel.agents.networks.auxiliary_learner import isAuxiliaryWeight
from whitechapel.core.game import Game
from whitechapel.core.side import Side


@dataclass
class Checkpoint:
    """A side's network: its kind and shape, the actor's and the critic's
    weights (state dicts), and the run's record. The one reader and writer of
    the file format. `side` is the side's value; the game it plays sizes its
    networks (`networks`, `player`)."""

    side: str
    network: NetworkSpec
    actor: dict[str, Any]
    critic: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, side: Side, network: NetworkSpec, actor: nn.Module, critic: nn.Module, meta: dict[str, Any]):
        """A checkpoint of these networks' current weights, copied to the CPU, so
        that it loads on any machine, a GPU's or not."""
        return cls(side.value, network, onCpu(actor.state_dict()), onCpu(critic.state_dict()), meta)

    @classmethod
    def new(cls, game: Game, side: Side, network: NetworkSpec, meta: dict[str, Any]) -> "Checkpoint":
        """A new network of this spec for `side` of `game`, with random weights (torch's generator)."""
        actor, critic = _build(game, side, network)
        return cls.of(side, network, actor, critic, meta)

    @classmethod
    def load(cls, path: str | Path) -> "Checkpoint":
        saved = torch.load(path, map_location="cpu")
        critic = saved.get("criticNet")
        network = _shapeOf(saved, None if critic is None else _shapeOf(critic, None))
        return cls(saved["side"], network, saved["actor"], saved["critic"], saved["meta"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "side": self.side,
                **_shapeKeys(self.network),
                **({} if self.network.critic is None else {"criticNet": _shapeKeys(self.network.critic)}),
                "actor": self.actor,
                "critic": self.critic,
                "meta": self.meta,
            },
            path,
        )

    def networks(self, game: Game) -> tuple[nn.Module, nn.Module]:
        """(actor, critic) with these weights, to train on."""
        actor, critic = _build(game, game.side(self.side), self.network)
        self.loadInto(actor, critic)
        return actor, critic

    def loadInto(self, actor: nn.Module, critic: nn.Module) -> None:
        """These weights into an actor and a critic built for them (a learner's
        own, on its device); the actor's auxiliary heads may differ (above)."""
        _load(actor, self.actor)
        _load(critic, self.critic)

    def player(self, game: Game) -> nn.Module:
        """The actor with these weights, ready to play (eval mode). Only the actor
        is loaded: the critics of older checkpoints read fewer privileged fields."""
        actor, _ = _build(game, game.side(self.side), self.network)
        _load(actor, self.actor)
        actor.eval()
        return actor

    def withAuxiliary(self, *, auxiliary: bool) -> "Checkpoint":
        """This network with the actor's auxiliary heads on or off: on, they start
        fresh where it loads; off, their weights go."""
        weights = self.actor if auxiliary else {k: v for k, v in self.actor.items() if not isAuxiliaryWeight(k)}
        return replace(self, network=self.network.withAuxiliary(auxiliary=auxiliary), actor=weights)


def _load(module: nn.Module, weights: dict[str, Any]) -> None:
    """`weights` into `module`, strictly but for the auxiliary heads: heads the
    module lacks are dropped, and heads only it has keep their fresh weights."""
    expected = module.state_dict().keys()
    kept = {name: value for name, value in weights.items() if name in expected or not isAuxiliaryWeight(name)}
    onlyHeadsMissing = kept.keys() <= expected and all(isAuxiliaryWeight(name) for name in expected - kept.keys())
    module.load_state_dict(kept, strict=not onlyHeadsMissing)


def _build(game: Game, side: Side, network: NetworkSpec) -> tuple[nn.Module, nn.Module]:
    """A new (actor, critic) of `network`'s spec, sized by the side's spaces in `game`'s env."""
    env = game.env(game.episodes[0], game.observationReads(side))
    observations, actions = env.observation_space(side), env.action_space(side)
    if not isinstance(observations, spaces.Dict) or not isinstance(actions, spaces.Discrete):
        raise ValueError(f"{game.name}'s networks need dict observations and discrete actions")
    return network.build(observations, int(actions.n), game.graph(side))


def _shapeKeys(network: NetworkSpec) -> dict[str, Any]:
    """One network's kind and shape as the file keeps it."""
    return {"net": network.kind, **NETWORKS.family(network.kind).record(network.shape)}


def _shapeOf(keys: dict[str, Any], critic: NetworkSpec | None) -> NetworkSpec:
    """The kind and shape `_shapeKeys` saved, read back by that kind."""
    return NetworkSpec(keys["net"], NETWORKS.family(keys["net"]).shapeFrom(keys), critic)


def onCpu(weights: dict[str, Any]) -> dict[str, Any]:
    return {name: value.cpu() if torch.is_tensor(value) else value for name, value in weights.items()}

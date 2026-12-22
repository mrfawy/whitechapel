"""The checkpoint of a trained network: one `.pt` file holding the actor and
critic weights plus what's needed to rebuild them:
    {"population": "player.jack", "net": "gnn", "hidden": 64, "layers": 3, "head": 64, "headLayers": 2,
     "actor": ..., "critic": ..., "meta": {...}}
"net" is the kind of network (agents/networks/network_registry.py), and the
keys after it its shape, as that kind keeps it (a graph network's above: "head"
is the heads' width; the flat network's: {"net": "mlp", "hidden": 256}). The
shape keys are the actor's, and the critic's too unless "criticNet" holds the
critic's own, in the same keys:
    "criticNet": {"net": "mlp", "hidden": 32}
`meta` records the run (name, config, rate) for later reference.

Training runs save to `training/checkpoints/<run>/` (`best.pt` = highest
evaluation rate, `last.pt` = end of the run), next to the TensorBoard run of the
same name. To play a checkpoint, make it a policy:
`agents.makePolicy(game, seat, "path/to/best.pt")` (agents/trained_policy.py),
for any seat its population plays.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from gymnasium import spaces
from torch import nn

from whitechapel.agents.networks import NETWORKS, NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.population import Population, population


@dataclass
class Checkpoint:
    """A population's network: its kind and shape, the actor's and the
    critic's weights (state dicts), and the run's record. The one reader and
    writer of the file format. `population` is its population's name
    (core/population.py); the game it plays sizes its networks (`networks`,
    `player`) by that population's seats, which share their spaces."""

    population: str
    network: NetworkSpec
    actor: dict[str, Any]
    critic: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, players: Population, network: NetworkSpec, actor: nn.Module, critic: nn.Module, meta: dict[str, Any]):
        """A checkpoint of these networks' current weights, copied to the CPU, so
        that it loads on any machine, a GPU's or not."""
        return cls(players.name, network, onCpu(actor.state_dict()), onCpu(critic.state_dict()), meta)

    @classmethod
    def new(cls, game: Game, players: Population, network: NetworkSpec, meta: dict[str, Any]) -> "Checkpoint":
        """A new network of this spec for a population of `game`, with random weights (torch's generator)."""
        actor, critic = _build(game, players, network)
        return cls.of(players, network, actor, critic, meta)

    @classmethod
    def load(cls, path: str | Path) -> "Checkpoint":
        saved = torch.load(path, map_location="cpu")
        critic = saved.get("criticNet")
        network = _shapeOf(saved, None if critic is None else _shapeOf(critic, None))
        return cls(_populationOf(saved), network, saved["actor"], saved["critic"], saved["meta"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "population": self.population,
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
        actor, critic = _build(game, population(game, self.population), self.network)
        actor.load_state_dict(self.actor)
        critic.load_state_dict(self.critic)
        return actor, critic

    def player(self, game: Game) -> nn.Module:
        """The actor with these weights, ready to play (eval mode). Only the actor
        is loaded: the critics of older checkpoints read fewer privileged fields."""
        actor, _ = _build(game, population(game, self.population), self.network)
        actor.load_state_dict(self.actor)
        actor.eval()
        return actor


def _build(game: Game, players: Population, network: NetworkSpec) -> tuple[nn.Module, nn.Module]:
    """A new (actor, critic) of `network`'s spec, sized by the population's spaces in
    `game`'s env (its first seat's: its seats share them)."""
    side = players.seats[0]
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


def _populationOf(saved: dict[str, Any]) -> str:
    """The population a saved file names. Files saved before populations name
    their side instead (an asymmetric game's): its population is player.<side>,
    so an earlier league's networks still import."""
    return saved["population"] if "population" in saved else f"player.{saved['side']}"


def onCpu(weights: dict[str, Any]) -> dict[str, Any]:
    return {name: value.cpu() if torch.is_tensor(value) else value for name, value in weights.items()}

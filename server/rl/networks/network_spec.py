from dataclasses import dataclass
from pathlib import Path
from typing import List

from rl.networks.build import NETS, build


@dataclass(frozen=True)
class NetworkSpec:
    """Which network a new player gets: its architecture (one of NETS) and its
    shape. The curriculum and the league take one and hand it on without
    looking inside, so the network is swapped here and nowhere else."""

    net: str = "gnn"
    hidden: int = 64
    layers: int = 3

    def __post_init__(self):
        if self.net not in NETS:
            raise ValueError(f"unknown network {self.net!r}; choose from {NETS}")

    def build(self, side, observationSpace, actions: int):
        """A new (actor, critic) with random weights."""
        return build(self.net, side, observationSpace, actions, self.hidden, self.layers)

    def trainArgs(self) -> List[str]:
        """training.train's options for a new network of this spec."""
        return ["--net", self.net, "--hidden", str(self.hidden), "--layers", str(self.layers)]

    def saveNew(self, path: Path, side, meta: dict):
        """A new network of this spec, with random weights, saved as a checkpoint."""
        from rl import checkpoints
        from rl.env import WhitechapelEnv

        env = WhitechapelEnv()
        actor, critic = self.build(side, env.observation_space(side), env.action_space(side).n)
        checkpoints.save(path, side, actor, critic, self.net, self.hidden, self.layers, meta)

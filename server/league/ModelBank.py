import league.Player as pl
import league.JackPlayer as jp
import league.PolicePlayer as pp
from typing import Any, List, Optional
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
import torch
import os

from pathlib import Path


class ModelBank:
    def __init__(self):
        super(ModelBank, self).__init__()
        storePath = f"{Path(__file__).parent.resolve()}/bank"
        self.jackPath = f"{storePath}/jack"
        self.policePath = f"{storePath}/police"
        os.makedirs(self.jackPath, exist_ok=True)
        os.makedirs(self.policePath, exist_ok=True)

    def getRootPath(self, player: pl.Player):
        return self.jackPath if isinstance(player, jp.JackPlayer) else self.policePath

    def store(self, player: pl.Player):
        path = f"{self.getRootPath(player)}/{player.id}.pth"
        torch.save(player.state_dict, path)

    def load(self, player: pl.Player) -> Any:
        path = f"{self.getRootPath(player)}/{player.id}.pth"
        if Path(path).is_file():
            state_dict = torch.load(path)
            return state_dict

    def remove(self, player: pl.Player):
        path = f"{self.getRootPath(player)}/{player.id}.pth"
        if Path(path).is_file():
            os.remove(path)

    def listIds(self, path):
        return [
            f.split(".")[0]
            for f in os.listdir(path)
            if os.path.isfile(os.path.join(path, f))
        ]

    def listJackPlayers(self) -> List[jp.JackPlayer]:
        return [jp.JackPlayer(id) for id in self.listIds(self.jackPath)]

    def listPolicePlayers(self) -> List[pp.PolicePlayer]:
        return [pp.PolicePlayer(id) for id in self.listIds(self.policePath)]

import league.Player as pl
import league.JackPlayer as jp
from typing import Any, Optional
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

    def storePlayer(self, player: pl.Player) -> str:
        if isinstance(player, jp.JackPlayer):
            return self.storeJack(player.id, player.state_dict)
        else:
            return self.storePolice(player.id, player.state_dict)

    def storeJack(self, id: str, state_dict: Any):
        return self.store(id, state_dict, self.jackPath)

    def storePolice(self, id: str, state_dict: Any) -> str:
        return self.store(id, state_dict, self.policePath)

    def store(self, id: str, state_dict: Any, path: str) -> str:
        path = f"{path}/{id}.pth"
        torch.save(state_dict, path)
        return id

    def loadPolice(self, id: Optional[str] = None) -> Any:
        if id:
            return self.load(self.policePath, id)
        else:
            return None

    def loadPlayer(self, player: pl.Player):
        if isinstance(player, jp.JackPlayer):
            return self.loadJack(player.id)
        else:
            return self.loadPolice(player.id)

    def loadJack(self, id: Optional[str] = None) -> Any:
        if id:
            return self.load(self.jackPath, id)
        else:
            return None

    def load(self, path: str, id: str) -> Any:
        path = f"{path}/{id}.pth"
        # use it in model.load_state_dict
        out = torch.load(path)
        return out

    def removePlayer(self, player: pl.Player):
        if isinstance(player, jp.JackPlayer):
            return self.removeJack(player.id)
        else:
            return self.removePolice(player.id)

    def removeJack(self, id):
        os.remove(f"{self.jackPath}/{id}.pth")

    def removePolice(self, id):
        os.remove(f"{self.policePath}/{id}.pth")

    def listStoredJackIds(self):
        return [
            f.split(".")[0]
            for f in os.listdir(self.jackPath)
            if os.path.isfile(os.path.join(self.jackPath, f))
        ]

    def listStoredPoliceIds(self):
        return [
            f.split(".")[0]
            for f in os.listdir(self.policePath)
            if os.path.isfile(os.path.join(self.policePath, f))
        ]

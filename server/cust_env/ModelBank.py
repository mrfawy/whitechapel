from copy import deepcopy
from typing import Optional
from uuid import uuid4
from tianshou.policy import BasePolicy
import torch
import os
from cust_env.PolicyFactory import PolicyFactory
from cust_env.league.JackPlayer import JackPlayer
from cust_env.league.Player import Player


class ModelBank:
    def __init__(self):
        super(ModelBank, self).__init__()
        storePath = "./bank"
        self.jackPath = f"{storePath}/jack"
        self.policePath = f"{storePath}/police"
        os.makedirs(self.jackPath, exist_ok=True)
        os.makedirs(self.policePath, exist_ok=True)

    def storePlayer(self, player: Player) -> str:
        if isinstance(player, JackPlayer):
            return self.storeJack(player.id, player.policy)
        else:
            return self.storePolice(player.id, player.policy)

    def storeJack(self, id: str, pol: BasePolicy):
        return self.store(id, pol, self.jackPath)

    def storePolice(self, id: str, pol: BasePolicy) -> str:
        return self.store(id, pol, self.policePath)

    def store(self, id: str, pol: BasePolicy, path: str) -> str:
        path = f"{path}/{id}.pth"
        torch.save(pol.state_dict(), path)
        return id

    def loadPolice(self, id: Optional[str] = None) -> BasePolicy:
        base = PolicyFactory().getPolicePolicy()
        if id:
            return self.load(self.policePath, id, base)
        else:
            return base

    def loadPlayer(self, player: Player):
        if isinstance(player, JackPlayer):
            return self.loadJack(player.id)
        else:
            return self.loadPolice(player.id)

    def loadJack(self, id: Optional[str] = None) -> BasePolicy:
        base = PolicyFactory().getJackPolicy()
        if id:
            return self.load(self.jackPath, id, base)
        else:
            return base

    def load(self, path: str, id: str, base: BasePolicy) -> BasePolicy:
        m = deepcopy(base)
        path = f"{path}/{id}.pth"
        m.load_state_dict(torch.load(path))
        return m

    def removePlayer(self, player: Player):
        if isinstance(player, JackPlayer):
            return self.removeJack(player.id)
        else:
            return self.removePolice(player.id)

    def removeJack(self, id):
        os.remove(f"{self.jackPath}/{id}.pth")

    def removePolice(self, id):
        os.remove(f"{self.policePath}/{id}.pth")

    def listStoredJackIds(self):
        return [
            f
            for f in os.listdir(self.jackPath)
            if os.path.isfile(os.path.join(self.jackPath, f))
        ]

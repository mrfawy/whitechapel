from copy import deepcopy
from typing import Optional
from uuid import uuid4
from tianshou.policy import BasePolicy
import torch
import os
from cust_env.PolicyFactory import PolicyFactory


class ModelBank:
    def __init__(self):
        super(ModelBank, self).__init__()
        storePath = "./bank"
        self.jackPath = f"{storePath}/jack"
        self.policePath = f"{storePath}/police"
        os.makedirs(self.jackPath, exist_ok=True)
        os.makedirs(self.policePath, exist_ok=True)

    def storeJack(self, pol: BasePolicy):
        return self.store(pol, self.jackPath)

    def storePolice(self, pol: BasePolicy) -> str:
        return self.store(pol, self.policePath)

    def store(self, pol: BasePolicy, path: str) -> str:
        id = str(uuid4())
        path = f"{path}/{id}.pth"
        torch.save(pol.state_dict(), path)
        return id

    def loadPolice(self, id: Optional[str] = None) -> BasePolicy:
        base = PolicyFactory().getPolicePolicy()
        if id:
            return self.load(self.policePath, id, base)
        else:
            return base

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

    def removeJack(self, id):
        os.remove(f"{self.jackPath}/{id}.pth")

    def removePolice(self, id):
        os.remove(f"{self.policePath}/{id}.pth")

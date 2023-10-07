from typing import Any, Dict, Tuple
from tianshou.utils.net.discrete import Critic
import torch


class PoliceCriticNet(Critic):
    def __init__(self, core_net, hidden_sizes, device):
        super(PoliceCriticNet, self).__init__(core_net, hidden_sizes, device=device)

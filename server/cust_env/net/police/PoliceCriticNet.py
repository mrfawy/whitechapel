from typing import Any, Dict, Tuple
from tianshou.utils.net.discrete import Critic
import torch
import torch.nn as nn


from cust_env.SpaceFactory import SpaceFactory
import gymnasium.spaces.utils as su


class PoliceCriticNet(Critic):
    def __init__(self, core_net, device):
        super(PoliceCriticNet, self).__init__(core_net, [], device=device)

        self.core_net = core_net
        self.input_dim = getattr(core_net, "output_dim")

        self.output_dim = 1

        self.layers = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.output_dim),
        )
        self.device = device

    def forward(
        self,
        batch: Any,
        state: Any = None,
        info: Dict[str, Any] = {},
    ) -> Tuple[torch.Tensor, Any]:
        logits, _ = self.core_net(batch, state)
        logits = self.layers(logits)
        return logits

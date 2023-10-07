from typing import Any, Dict, Tuple
from tianshou.utils.net.discrete import Critic
import torch


import torch
import torch.nn as nn
from cust_env.SpacesFactory import SpacesFactory
import gymnasium.spaces.utils as su


class JackCriticNet(Critic):
    def __init__(self, core_net, device):
        super(JackCriticNet, self).__init__(core_net, [], device=device)

        sp = SpacesFactory().getJackObservationSpace()[
            "observation"
        ]  # no need for action mask
        self.input_dim = len(su.flatten(sp, sp.sample()))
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

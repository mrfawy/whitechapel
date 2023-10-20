from typing import Any, Dict, Tuple
from tianshou.utils.net.discrete import Critic
import torch


import torch
import torch.nn as nn


class JackCriticNet(Critic):
    def __init__(self, core_net):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        super(JackCriticNet, self).__init__(core_net, [], device=device)

        self.core_net = core_net
        self.input_dim = getattr(core_net, "output_dim")

        self.output_dim = 1

        hidden_sizes = [64, 32]
        input_dim = self.input_dim
        layers = []
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h

        layers.append(nn.Linear(input_dim, self.output_dim))

        self.layers = nn.Sequential(*layers)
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

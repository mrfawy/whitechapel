from typing import Any, Dict, Tuple
from tianshou.utils.net.discrete import Critic
import torch
import torch.nn as nn


import gymnasium.spaces.utils as su


class PoliceCriticNet(Critic):
    def __init__(self, core_net):
        device = "cuda" if torch.cuda.is_available() else "cpu"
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

    # todo: We can leverage more features in critic, since it's not used at inference time
    # We will allow police critic to see jack actual goal and actual loc
    # ref: AlphaStar: Grandmaster level in StarCraft II (value funtion)
    def forward(
        self,
        batch: Any,
        state: Any = None,
        info: Dict[str, Any] = {},
    ) -> Tuple[torch.Tensor, Any]:
        logits, _ = self.core_net(batch, state)
        logits = self.layers(logits)
        return logits

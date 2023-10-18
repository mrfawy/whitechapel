from typing import Any, Dict, Tuple
from tianshou.utils.net.discrete import MLP, Actor
import torch
import torch.nn as nn
import torch.nn.functional as F

import gymnasium.spaces.utils as su
import numpy as np

from cust_env.adapter.JackAdapter import JackAdapter


class JackActorNet(Actor):
    def __init__(self, core_net, adapter: JackAdapter):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        super(JackActorNet, self).__init__(core_net, [], device=device)
        self.core_net = core_net

        self.input_dim = getattr(core_net, "output_dim")

        sp = adapter.getJackActionSpace()
        self.output_dim = len(su.flatten(sp, sp.sample()))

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
        logits, hidden = self.core_net(batch, state)
        logits = self.layers(logits)

        # apply mask
        mask = torch.as_tensor(batch.mask.jack, dtype=torch.bool)
        logits[~mask] = -np.inf
        probs = logits

        return probs, hidden

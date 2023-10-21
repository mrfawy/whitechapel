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

        hidden_sizes = [128, 64]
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
        logits, hidden = self.core_net(batch, state)
        logits = self.layers(logits)

        # apply mask
        mask = torch.as_tensor(batch.observation.jack.action_mask, dtype=torch.bool)
        logits[~mask] = -np.inf
        probs = logits

        return probs, hidden

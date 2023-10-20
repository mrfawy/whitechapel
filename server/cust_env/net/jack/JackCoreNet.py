import torch
import torch.nn as nn
import torch.nn.functional as F

from gymnasium import spaces

import gymnasium.spaces.utils as su

from cust_env.adapter.JackAdapter import JackAdapter


class JackCoreNet(nn.Module):
    def __init__(self, adapter: JackAdapter):
        super(JackCoreNet, self).__init__()
        sp, _ = adapter.getJackObservationSpace()
        self.input_dim = len(su.flatten(sp, sp.sample()))
        self.output_dim = 256
        hidden_sizes = [1024, 512]
        input_dim = self.input_dim
        layers = []
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h

        layers.append(nn.Linear(input_dim, self.output_dim))

        self.layers = nn.Sequential(*layers)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def forward(self, batch, state):
        # obs is batch with :agent_id,obs,mask
        obs = torch.as_tensor(batch.obs.jack, device=self.device, dtype=torch.float32)
        out = self.layers(obs)
        return out, state  # state ignored as this is not RNN

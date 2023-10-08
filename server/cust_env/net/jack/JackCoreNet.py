import torch
import torch.nn as nn
import torch.nn.functional as F

from gymnasium import spaces

import gymnasium.spaces.utils as su

from cust_env.SpaceFactory import SpaceFactory


class JackCoreNet(nn.Module):
    def __init__(self, device):
        super(JackCoreNet, self).__init__()
        sp, _ = SpaceFactory().getJackObservationSpace()
        self.input_dim = len(sp.sample())
        self.output_dim = 512
        self.layers = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.output_dim),
        )
        self.device = device

    def forward(self, batch, state):
        # obs is batch with :agent_id,obs,mask
        obs = torch.as_tensor(batch.obs.jack, device=self.device, dtype=torch.float32)
        obs = obs.flatten(1)
        out = self.layers(obs)
        return out, state  # state ignored as this is not RNN

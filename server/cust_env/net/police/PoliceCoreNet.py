import torch
import torch.nn as nn
import torch.nn.functional as F


from cust_env.SpaceFactory import SpaceFactory
import gymnasium.spaces.utils as su


class PoliceCoreNet(nn.Module):
    def __init__(self, device):
        super(PoliceCoreNet, self).__init__()

        sp, _ = SpaceFactory().getPoliceObservationSpace()
        self.input_dim = len(su.flatten(sp, sp.sample()))
        self.output_dim = 512
        self.layers = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.output_dim),
        )
        self.device = device

    def forward(self, batch, state):
        # obs is batch with :agent_id,obs,mask
        obs = torch.as_tensor(batch.obs.police, device=self.device, dtype=torch.float32)
        out = self.layers(obs)
        return out, state  # state ignored as this is not RNN

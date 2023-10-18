import torch
import torch.nn as nn
import torch.nn.functional as F


import gymnasium.spaces.utils as su

from cust_env.adapter.PoliceAdapter import PoliceAdapter


class PoliceCoreNet(nn.Module):
    def __init__(self, adapter: PoliceAdapter):
        super(PoliceCoreNet, self).__init__()

        sp, _ = adapter.getPoliceObservationSpace()
        self.input_dim = len(su.flatten(sp, sp.sample()))
        self.output_dim = 512
        self.layers = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.output_dim),
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def forward(self, batch, state):
        # obs is batch with :agent_id,obs,mask
        obs = torch.as_tensor(batch.obs.police, device=self.device, dtype=torch.float32)
        out = self.layers(obs)
        return out, state  # state ignored as this is not RNN

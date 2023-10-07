import torch
import torch.nn as nn
import torch.nn.functional as F


class PoliceCoreNet(nn.Module):
    def __init__(self, obsSpace, device):
        super(PoliceCoreNet, self).__init__()
        self.input_dim = int(np.prod(obsSpace))
        self.output_dim = 64
        self.layers = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )
        self.device = device
        self.flatten_input = flatten

    def forward(self, batch, state):
        # obs is batch with :agent_id,obs,mask
        obs = torch.as_tensor(batch.obs, device=self.device, dtype=torch.float32)
        if self.flatten_input:
            obs = obs.flatten(1)
        # print(f"obs:{obs}")
        out = self.layers(obs)
        # print(f"out:{out}")
        return out, state  # state ignored as this is not RNN

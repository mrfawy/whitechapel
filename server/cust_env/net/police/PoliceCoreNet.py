import torch
import torch.nn as nn
import torch.nn.functional as F


import gymnasium.spaces.utils as su

from cust_env.adapter.PoliceAdapter import PoliceAdapter


class PoliceCoreNet(nn.Module):
    def __init__(self, adapter: PoliceAdapter):
        super(PoliceCoreNet, self).__init__()

        self.adapter = adapter
        sp, _ = adapter.getPoliceObservationSpace()
        self.input_dim = 5 * 11  # check fc_*

        self.output_dim = 256
        hidden_sizes = [256]
        input_dim = self.input_dim
        layers = []
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h

        layers.append(nn.Linear(input_dim, self.output_dim))

        self.fc_activeMember = nn.Linear(self.adapter.activeMemberNum, 5)  # agents
        self.fc_activeSpot = nn.Linear(self.adapter.activeSpotNum, 5)
        self.fc_jackLocBelief = nn.Linear(self.adapter.spotNum, 5)
        self.fc_jackGoalBelief = nn.Linear(self.adapter.spotNum, 5)

        self.fc_night = nn.Linear(self.adapter.nightNum, 5)
        self.fc_move = nn.Linear(self.adapter.moveNum, 5)
        self.fc_police1 = nn.Linear(self.adapter.crossNum, 5)
        self.fc_police2 = nn.Linear(self.adapter.crossNum, 5)
        self.fc_police3 = nn.Linear(self.adapter.crossNum, 5)
        self.fc_police4 = nn.Linear(self.adapter.crossNum, 5)
        self.fc_police5 = nn.Linear(self.adapter.crossNum, 5)

        self.layers = nn.Sequential(*layers)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def forward(self, batch, state):
        # obs is batch with :agent_id,obs,mask

        # feature extraction

        activeMember = self.fc_activeMember(
            F.one_hot(
                torch.as_tensor(batch.obs.police.activeMember, dtype=torch.int64),
                num_classes=self.adapter.activeMemberNum,
            ).to(torch.float32)
        )
        activeSpot = self.fc_activeSpot(
            F.one_hot(
                torch.as_tensor(batch.obs.police.activeSpot, dtype=torch.int64),
                num_classes=self.adapter.activeSpotNum,
            ).to(torch.float32)
        )

        jackLocBelief = self.fc_jackLocBelief(
            torch.as_tensor(batch.obs.police.jackLocBelief, dtype=torch.float32),
        )

        jackGoalBelief = self.fc_jackGoalBelief(
            torch.as_tensor(batch.obs.police.jackGoalBelief, dtype=torch.float32),
        )

        night = self.fc_night(
            F.one_hot(
                torch.as_tensor(batch.obs.police.night, dtype=torch.int64) - 1,
                num_classes=self.adapter.nightNum,
            ).to(torch.float32)
        )
        move = self.fc_move(
            F.one_hot(
                torch.as_tensor(batch.obs.police.move, dtype=torch.int64),
                num_classes=self.adapter.moveNum,
            ).to(torch.float32)
        )

        # policeLoc[bs,5]
        police1 = self.fc_police1(
            F.one_hot(
                torch.as_tensor(batch.obs.police.policeLoc[:, 0], dtype=torch.int64),
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police2 = self.fc_police2(
            F.one_hot(
                torch.as_tensor(batch.obs.police.policeLoc[:, 1], dtype=torch.int64),
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police3 = self.fc_police3(
            F.one_hot(
                torch.as_tensor(batch.obs.police.policeLoc[:, 2], dtype=torch.int64),
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police4 = self.fc_police4(
            F.one_hot(
                torch.as_tensor(batch.obs.police.policeLoc[:, 3], dtype=torch.int64),
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police5 = self.fc_police5(
            F.one_hot(
                torch.as_tensor(batch.obs.police.policeLoc[:, 4], dtype=torch.int64),
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )

        # concat embeddings
        concat = torch.concat(
            [
                activeMember,
                activeSpot,
                jackLocBelief,
                jackGoalBelief,
                night,
                move,
                police1,
                police2,
                police3,
                police4,
                police5,
            ],
            1,
        )

        out = self.layers(concat)
        return out, state  # state ignored as this is not RNN

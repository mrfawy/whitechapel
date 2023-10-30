from ray.rllib.core.models.base import Encoder, ENCODER_OUT
from ray.rllib.core.models.configs import ModelConfig, RecurrentEncoderConfig
from ray.rllib.core.models.specs.checker import check_input_specs, check_output_specs
from ray.rllib.core.models.torch.base import TorchModel
from ray.rllib.core.models.torch.encoder import TorchLSTMEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F

from ray.rllib.policy.sample_batch import SampleBatch
from gymnasium import spaces

import gymnasium.spaces.utils as su

from cust_env.adapter.JackAdapter import JackAdapter

from Game import Game
from cust_env.adapter.PoliceAdapter import PoliceAdapter


class PoliceEncoderConfig(RecurrentEncoderConfig):
    output_dims = [512]

    def build(self, framework):
        assert framework == "torch", "Unsupported framework `{}`!".format(
            framework)
        return PoliceEncoder(self)


class PoliceEncoder(TorchLSTMEncoder):
    def __init__(self, config: PoliceEncoderConfig):
        super().__init__(
            RecurrentEncoderConfig(
                recurrent_layer_type="lstm",
                input_dims=[5 * 11],  # must be 1D tensor, check fc*
                hidden_dim=config.output_dims[0],
                num_layers=1,
                use_bias=True,
                batch_major=True,
            )
        )
        g = Game()
        self.adapter = PoliceAdapter(g.trackingFacade, g.graphFacade)

        self.fc_activeMember = nn.Linear(
            self.adapter.activeMemberNum, 5)  # agents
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

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @check_input_specs("input_specs")
    def forward(self, batch):
        obs = batch[SampleBatch.OBS]
        # feature extraction

        activeMember = self.fc_activeMember(
            F.one_hot(
                obs["activeMember"],
                num_classes=self.adapter.activeMemberNum,
            ).to(torch.float32)
        )
        activeSpot = self.fc_activeSpot(
            F.one_hot(
                obs["activeSpot"],
                num_classes=self.adapter.activeSpotNum,
            ).to(torch.float32)
        )

        jackLocBelief = self.fc_jackLocBelief(
            torch.as_tensor(obs["jackLocBelief"], dtype=torch.float32)
        )

        jackGoalBelief = self.fc_jackGoalBelief(
            torch.as_tensor(obs["jackGoalBelief"], dtype=torch.float32)
        )

        night = self.fc_night(
            F.one_hot(
                obs["night"],
                num_classes=self.adapter.nightNum,
            ).to(torch.float32)
        )
        move = self.fc_move(
            F.one_hot(
                obs["move"],
                num_classes=self.adapter.moveNum,
            ).to(torch.float32)
        )

        # policeLoc[bs,5]
        police1 = self.fc_police1(
            F.one_hot(
                obs["police_1"],
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police2 = self.fc_police2(
            F.one_hot(
                obs["police_2"],
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police3 = self.fc_police3(
            F.one_hot(
                obs["police_3"],
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police4 = self.fc_police4(
            F.one_hot(
                obs["police_4"],
                num_classes=self.adapter.crossNum,
            ).to(torch.float32)
        )
        police5 = self.fc_police5(
            F.one_hot(
                obs["police_5"],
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
            2,
        )
        # rewrite obs
        batch[SampleBatch.OBS] = concat
        out = super()._forward(batch)
        return out

    def _forward(self, input_dict, **kwargs):
        return self.forward(input_dict)

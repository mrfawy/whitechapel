from typing import Optional
from ray.rllib.core.models.base import Encoder, ENCODER_OUT
from ray.rllib.core.models.configs import ModelConfig, RecurrentEncoderConfig
from ray.rllib.core.models.specs.checker import check_input_specs, check_output_specs
from ray.rllib.core.models.specs.specs_base import Spec
from ray.rllib.core.models.torch.base import TorchModel
from ray.rllib.core.models.torch.encoder import (
    TorchLSTMEncoder,
    TorchStatefulActorCriticEncoder,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

from ray.rllib.policy.sample_batch import SampleBatch
from gymnasium import spaces

import gymnasium.spaces.utils as su

from cust_env.adapter.JackAdapter import JackAdapter

from Game import Game


class JackEncoderConfig(RecurrentEncoderConfig):
    output_dims = [256]

    def build(self, framework):
        assert framework == "torch", "Unsupported framework `{}`!".format(framework)
        return JackEncoder(self)


class JackEncoder(TorchLSTMEncoder):
    def __init__(self, config: JackEncoderConfig):


        super().__init__(RecurrentEncoderConfig(
            recurrent_layer_type="lstm",
            input_dims=[5*9],  # must be 1D tensor, check fc*
            hidden_dim=config.output_dims[0],
            num_layers=1,
            use_bias=True,
            batch_major=True
        ))
        g = Game()
        self.adapter = JackAdapter(g.trackingFacade, g.graphFacade)

        self.fc_night = nn.Linear(self.adapter.nightNum, 5)
        self.fc_move = nn.Linear(self.adapter.moveNum, 5)
        self.fc_jackLoc = nn.Linear(self.adapter.spotNum, 5)
        self.fc_jackGoal = nn.Linear(self.adapter.spotNum, 5)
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
        night = self.fc_night(
            F.one_hot(
                obs["night"],  # todo:decrement -1 to count 0>3
                num_classes=self.adapter.nightNum,
            ).to(torch.float32)
        )
        move = self.fc_move(
            F.one_hot(
                obs["move"],
                num_classes=self.adapter.moveNum,
            ).to(torch.float32)
        )
        jackLoc = self.fc_jackLoc(
            F.one_hot(
                obs["jackLoc"],
                num_classes=self.adapter.spotNum,
            ).to(torch.float32)
        )

        jg = torch.as_tensor(obs["jackGoal"])
        jackGoal = self.fc_jackGoal(
            F.one_hot(
                obs["jackGoal"],
                num_classes=self.adapter.spotNum,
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
                night,
                move,
                jackLoc,
                jackGoal,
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

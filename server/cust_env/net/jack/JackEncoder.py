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
    output_dims = [512]

    def build(self, framework):
        assert framework == "torch", "Unsupported framework `{}`!".format(
            framework)
        return JackEncoder(self)


class JackEncoder(TorchLSTMEncoder):
    def __init__(self, config: JackEncoderConfig):
        super().__init__(
            RecurrentEncoderConfig(
                always_check_shapes=True,
                recurrent_layer_type="lstm",
                input_dims=[7 * 16 + 8],  # must be 1D tensor, check fc*
                hidden_dim=config.output_dims[0],
                num_layers=1,
                use_bias=True,
                batch_major=True,
            )
        )
        g = Game()
        self.adapter = JackAdapter(g.trackingFacade, g.graphFacade)

        self.fc_night = nn.Embedding(self.adapter.nightNum, 4)
        self.fc_move = nn.Embedding(self.adapter.moveNum, 4)
        self.fc_jackLoc = nn.Embedding(self.adapter.spotNum, 16)
        self.fc_jackGoal = nn.Embedding(self.adapter.spotNum, 16)
        self.fc_police1 = nn.Embedding(self.adapter.crossNum, 16)
        self.fc_police2 = nn.Embedding(self.adapter.crossNum, 16)
        self.fc_police3 = nn.Embedding(self.adapter.crossNum, 16)
        self.fc_police4 = nn.Embedding(self.adapter.crossNum, 16)
        self.fc_police5 = nn.Embedding(self.adapter.crossNum, 16)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @check_input_specs("input_specs")
    def forward(self, batch):
        obs = batch[SampleBatch.OBS]
        # feature extraction
        night = self.fc_night(obs["night"])
        move = self.fc_move(obs["move"])
        jackLoc = self.fc_jackLoc(obs["jackLoc"])

        jackGoal = self.fc_jackGoal(obs["jackGoal"])

        police1 = self.fc_police1(obs["police_1"])
        police2 = self.fc_police2(obs["police_2"])
        police3 = self.fc_police3(obs["police_3"])
        police4 = self.fc_police4(obs["police_4"])
        police5 = self.fc_police5(obs["police_5"])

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

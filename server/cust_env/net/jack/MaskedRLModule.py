import gymnasium
from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import PPOTorchRLModule
from ray.rllib.core.models.configs import ActorCriticEncoderConfig, MLPHeadConfig
from ray.rllib.core.rl_module.rl_module import RLModuleConfig
from ray.rllib.models.torch.torch_distributions import TorchCategorical

from cust_env.net.jack.JackEncoder import JackEncoderConfig
from ray.rllib.policy.sample_batch import SampleBatch
import torch
from ray.rllib.utils.torch_utils import FLOAT_MIN


class MaskedRLModule(PPOTorchRLModule):
    def mask_forward(self, forward_fn, batch, **kwargs):
        self._check_batch(batch)

        # Extract the available actions tensor from the observation.
        action_mask = batch[SampleBatch.OBS]["action_mask"]

        # Modify the incoming batch so that the default models can compute logits and
        # values as usual.
        batch[SampleBatch.OBS] = batch[SampleBatch.OBS]["observations"]

        outputs = forward_fn(batch, **kwargs)

        # Mask logits
        logits = outputs[SampleBatch.ACTION_DIST_INPUTS]
        # Convert action_mask into a [0.0 || -inf]-type mask.
        inf_mask = torch.clamp(torch.log(action_mask), min=FLOAT_MIN)
        masked_logits = logits + inf_mask

        # Replace original values with masked values.
        outputs[SampleBatch.ACTION_DIST_INPUTS] = masked_logits
        return outputs

    def _forward_inference(self, batch, **kwargs):
        return self.mask_forward(super()._forward_inference, batch, **kwargs)

    def _forward_train(self, batch, *args, **kwargs):
        return self.mask_forward(super()._forward_train, batch, **kwargs)

    def _forward_exploration(self, batch, *args, **kwargs):
        return self.mask_forward(super()._forward_exploration, batch, **kwargs)

    def _check_batch(self, batch):
        """Check whether the batch contains the required keys."""
        if "action_mask" not in batch[SampleBatch.OBS]:
            raise ValueError(
                "Action mask not found in observation. This model requires "
                "the environment to provide observations that include an "
                "action mask (i.e. an observation space of the Dict space "
                "type that looks as follows: \n"
                "{'action_mask': Box(0.0, 1.0, shape=(self.action_space.n,)),"
                "'observations': <observation_space>}"
            )
        if "observations" not in batch[SampleBatch.OBS]:
            raise ValueError(
                "Observations not found in observation.This model requires "
                "the environment to provide observations that include a "
                " (i.e. an observation space of the Dict space "
                "type that looks as follows: \n"
                "{'action_mask': Box(0.0, 1.0, shape=(self.action_space.n,)),"
                "'observations': <observation_space>}"
            )

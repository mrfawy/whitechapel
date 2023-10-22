import ray
from ray.rllib.core.rl_module.marl_module import MultiAgentRLModuleSpec
from ray.rllib.core.rl_module.rl_module import SingleAgentRLModuleSpec
from ray.rllib.utils.typing import MultiAgentPolicyConfigDict
import torch
import torch.nn as nn
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from Game import Game

from cust_env.WhiteChapelEnv import WhiteChapelEnv
from ray.tune.registry import register_env
from ray.rllib.policy.policy import PolicySpec

from cust_env.adapter.JackAdapter import JackAdapter
from cust_env.adapter.PoliceAdapter import PoliceAdapter


def getPolicies():
    dummy = Game()
    jackAdapter = JackAdapter(dummy.trackingFacade, dummy.graphFacade)
    policeAdapter = PoliceAdapter(dummy.trackingFacade, dummy.graphFacade)
    policies: MultiAgentPolicyConfigDict = {
        "jack": PolicySpec(
            observation_space=jackAdapter.getJackObservationSpace(),
            action_space=jackAdapter.getJackActionSpace(),
        ),
        "police": PolicySpec(
            observation_space=policeAdapter.getPoliceObservationSpace(),
            action_space=policeAdapter.getPoliceActionSpace(),
        ),
    }
    policy_mapping_fn = lambda agent_id, episode, **kwargs: agent_id
    return policies, policy_mapping_fn


def getMARLModuleSpec() -> MultiAgentRLModuleSpec:
    import gymnasium

    from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import PPOTorchRLModule
    from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog

    spec = MultiAgentRLModuleSpec(
        module_specs={
            "jack": SingleAgentRLModuleSpec(
                module_class=PPOTorchRLModule,
                observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(10,)),
                action_space=gymnasium.spaces.Discrete(2),
                model_config_dict={"fcnet_hiddens": [32]},
            ),
            "police": SingleAgentRLModuleSpec(
                module_class=PPOTorchRLModule,
                observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(5,)),
                action_space=gymnasium.spaces.Discrete(2),
                model_config_dict={"fcnet_hiddens": [16]},
            ),
        },
    )

    return spec


def train():
    ray.init(local_mode=True)  # no cluster

    policies, policies_mapping = getPolicies()
    conf = (
        PPOConfig()
        .environment(
            WhiteChapelEnv,
            env_config={"render_mode": None},
            render_env=True,
            disable_env_checking=True,
        )
        .framework("torch")
        .multi_agent(policy_mapping_fn=policies_mapping)
        .rl_module(_enable_rl_module_api=True, rl_module_spec=getMARLModuleSpec())
        .training(_enable_learner_api=True, lr=1e-3)
        .rollouts(num_rollout_workers=0)
        .resources(num_gpus=0, num_gpus_per_worker=0)
    )

    algo = conf.build()
    algo.train()

    ray.shutdown()


def watch():
    pass


if __name__ == "__main__":
    train()

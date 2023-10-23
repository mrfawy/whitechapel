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
from cust_env.net.jack.JackRLModule import JackRLModule
from cust_env.net.police.PoliceRLModule import PoliceRLModule


def getPolicies():
    policies: MultiAgentPolicyConfigDict = {
        "jack": PolicySpec(),
        "police": PolicySpec(),
    }
    policy_mapping_fn = lambda agent_id, episode, **kwargs: agent_id
    return policies, policy_mapping_fn


def getMARLModuleSpec() -> MultiAgentRLModuleSpec:
    import gymnasium

    from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import PPOTorchRLModule
    from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog

    dummy = Game()
    jackAdapter = JackAdapter(dummy.trackingFacade, dummy.graphFacade)
    policeAdapter = PoliceAdapter(dummy.trackingFacade, dummy.graphFacade)
    spec = MultiAgentRLModuleSpec(
        module_specs={
            "jack": SingleAgentRLModuleSpec(
                module_class=JackRLModule,
                observation_space=jackAdapter.getJackObservationSpace(),
                action_space=jackAdapter.getJackActionSpace(),
            ),
            "police": SingleAgentRLModuleSpec(
                module_class=PoliceRLModule,
                observation_space=policeAdapter.getPoliceObservationSpace(),
                action_space=policeAdapter.getPoliceActionSpace(),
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
            disable_env_checking=False,
            action_mask_key="action_mask",
        )
        .experimental(
            _disable_preprocessor_api=True
        )  #  because preprocessing would flatten the observation dict of the environment.
        .framework("torch")
        .rl_module(_enable_rl_module_api=True, rl_module_spec=getMARLModuleSpec())
        .training(_enable_learner_api=True, lr=1e-3)
        .resources(num_gpus=0, num_gpus_per_worker=0)
        .rollouts(num_rollout_workers=0)
        .multi_agent(policies=policies, policy_mapping_fn=policies_mapping)
    )

    algo = conf.build()
    algo.train()

    ray.shutdown()


def watch():
    # ray.init(local_mode=True)  # no cluster
    conf = createConfig()
    algo = conf.build()

    conf["env_config"]["render_mode"] = "human"
    env = WhiteChapelEnv(conf["env_config"])
    obs, info = env.reset()
    done = False
    while not done:
        agent = env.getAgent()
        action = algo.get_policy(agent).compute_single_action(
            obs[agent], explore=False
        )[0]
        next_obs, reward, termenated, truncated, _ = env.step({agent: action})
        # observations contain original observations and the action mask
        # reward is random and irrelevant here and therefore not printed
        print(f"Obs: {obs}, Action: {action}")
        obs = next_obs
        done = termenated["__all__"]

    # ray.shutdown()


if __name__ == "__main__":
    train()

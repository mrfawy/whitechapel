import ray
from ray import air, tune
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.core.rl_module.marl_module import MultiAgentRLModuleSpec
from ray.rllib.core.rl_module.rl_module import SingleAgentRLModuleSpec
from ray.rllib.utils.typing import MultiAgentPolicyConfigDict
from ray.rllib.algorithms.ppo import PPO, PPOConfig

from cust_env.WhiteChapelEnv import WhiteChapelEnv
from ray.rllib.policy.policy import PolicySpec

from cust_env.net.jack.JackRLModule import JackRLModule
from cust_env.net.police.PoliceRLModule import PoliceRLModule


def getPolicies():
    policies: MultiAgentPolicyConfigDict = {
        "jack": PolicySpec(policy_class=PPOTorchPolicy),
        "police": PolicySpec(policy_class=PPOTorchPolicy),
    }
    policy_mapping_fn = lambda agent_id, episode, **kwargs: agent_id
    return policies, policy_mapping_fn


def getMARLModuleSpec() -> MultiAgentRLModuleSpec:
    spec = MultiAgentRLModuleSpec(
        module_specs={
            "jack": SingleAgentRLModuleSpec(
                module_class=JackRLModule,
            ),
            "police": SingleAgentRLModuleSpec(
                module_class=PoliceRLModule,
            ),
        },
    )

    return spec


def createConfig():
    policies, policies_mapping = getPolicies()
    conf = (
        PPOConfig()
        .rl_module(_enable_rl_module_api=True, rl_module_spec=getMARLModuleSpec())
        .environment(
            WhiteChapelEnv,
            env_config={"render_mode": None},  # human
            render_env=True,
            disable_env_checking=False,
            action_mask_key="action_mask",
        )
        .experimental(
            _disable_preprocessor_api=True,
        )  # because preprocessing would flatten the observation dict of the environment.
        .framework("torch")
        .resources(num_gpus=2, num_cpus_per_worker=2)
        .rollouts(num_rollout_workers=400, num_envs_per_worker=8)
        .training(_enable_learner_api=True, lr=1e-3)
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policies_mapping,
            policies_to_train=["jack"],
        )
    )

    return conf


def train():
    # ignore ray when in cluster
    # ray.init(local_mode=True)  # no cluster

    config = createConfig()

    stop = {
        "episode_reward_mean": 7,
        # "timesteps_total": 1e5,
        # "training_iteration": 10,
    }

    results = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=air.RunConfig(stop=stop, verbose=1),
    ).fit()
    ray.shutdown()


def watch():
    ray.init(address="auto")  # no cluster
    conf = createConfig()
    algo = conf.build()

    conf["env_config"]["render_mode"] = "human"
    env = WhiteChapelEnv(conf["env_config"])
    obs, info = env.reset()
    done = False
    while not done:
        agent = env.getAgent()
        action = algo.get_policy(agent).compute_single_action(obs[agent], explore=True)[
            0
        ]
        next_obs, reward, termenated, truncated, _ = env.step({agent: action})
        # observations contain original observations and the action mask
        # reward is random and irrelevant here and therefore not printed
        obs = next_obs
        done = termenated["__all__"]

    ray.shutdown()


if __name__ == "__main__":
    import Game as g

    g.setupLogger()

    import argparse

    parser = argparse.ArgumentParser(description="List fish in aquarium.")
    parser.add_argument("--watch", default=False, action="store_true")
    args = parser.parse_args()
    if args.watch:
        watch()
    else:
        train()

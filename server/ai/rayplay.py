""" RLLib to view trained agents playing """
import argparse
import os
from pathlib import Path
import numpy as np

import pickle
import ray

from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env

from ray.rllib.algorithms.ppo import PPO, PPOConfig

from ChapelPoliceEnv import ChapelPoliceEnv

parser = argparse.ArgumentParser(
    description="Render pretrained policy loaded from checkpoint"
)
parser.add_argument(
    "checkpoint_path",
    help="Path to the checkpoint. This path will likely be something like this: `~/ray_results/.../PPO/../checkpoint_000050/checkpoint-50`",
)

args = parser.parse_args()

checkpoint_path = os.path.expanduser(args.checkpoint_path)
params_path = Path(checkpoint_path).parent / "params.pkl"

alg_name = "PPO"

from ActionMaskModel import ActionMaskModel

ModelCatalog.register_custom_model("my-model", ActionMaskModel)


def env_creator():
    env = ChapelPoliceEnv(None)
    return env


config = PPOConfig().to_dict()

register_env("whitechapel", lambda config: env_creator())

env = env_creator()

with open(params_path, "rb") as f:
    config = pickle.load(f)
    # num_workers not needed since we are not training
    del config["num_workers"]
    del config["num_gpus"]

# check https://medium.com/@jmugan/rllib-for-deep-hierarchical-multiagent-reinforcement-learning-6aa96cdee154
ray.init(num_cpus=8, num_gpus=0)
ppoAgent = PPO(env="whitechapel", config=config)
ppoAgent.restore(checkpoint_path)

agents = ["jack"]
for policeId in [p["id"] for p in env.game.getPoliceList()]:
    agents.append(policeId)
reward_sums = {a: 0 for a in agents}
reward_sums["jack"] = 0
i = 0
observation=env.reset()
assert(len(observation.keys())==1)
agent=list(observation.keys())[0]
done=False

def policy_mapping_fn(agentId, episode, worker, **kwargs):
    if agentId != "jack":
        return "police-policy"
    else:
        return "jack-policy"
while not done:
    env.render()
    # policy = ppoAgent.get_policy()
    # policy.compute_single_action
    # print(f"agent:{agent}")
    # print(f"policy:{policy}")
    batch_obs = {
        "obs": {
            "observations": observation[agent]["observations"],
            "action_mask":  observation[agent]["action_mask"],
        }
    }
    action=ppoAgent.compute_single_action(input_dict=batch_obs,policy_id=policy_mapping_fn(agent,None,None))
    action={agent:action}
    print(action)
    # action , state_out, info = policy.compute_single_action(batch_obs)
    observation, reward,dones,info=env.step(action)
    agent=list(observation.keys())[0]
    for r in reward:
        reward_sums[r] += reward[r]
    done=dones["__all__"]

    i += 1

print("rewards:")
print(reward_sums)

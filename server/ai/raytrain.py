#!/usr/bin/env python

import pickle

# Configure.
from math import gamma
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ChapelPoliceEnv import ChapelPoliceEnv

# https://github.com/ray-project/ray/blob/master/rllib/examples/models/action_mask_model.py
from ray.rllib.models import ModelCatalog
from ActionMaskModel import ActionMaskModel

ModelCatalog.register_custom_model("my-model", ActionMaskModel)

from SelfPlayCallback import SelfPlayCallback, SelfPlayTuneCallback
from RandomPolicy import RandomPolicy




def env_creator():
    env = ChapelPoliceEnv(None)
    return env

register_env("whitechapel", lambda config: env_creator())

def policy_mapping_fn(agentId, episode, worker, **kwargs):
    if agentId != "jack":
        return "police-policy"
    else:
        return "jack-policy"

def getConfig():

    env = ChapelPoliceEnv(None)
    config = (
        PPOConfig()
        .environment(env=env_creator)
        .training(
            model={"custom_model": "my-model"},
            # gamma=tune.choice([0.99]),
            gamma=0.95,
            # lr=tune.grid_search([.0003]),
            # lr=tune.choice([1e-4, 1e-5, 1e-6]),
            lr=3e-6,
            # clip_param=tune.choice([0.2, 0.3]),
            clip_param=0.2,
        )
        .rollouts(
            batch_mode="complete_episodes", num_rollout_workers=6, num_envs_per_worker=1
        )
        .multi_agent(
            policies={
                "police-policy": (
                    None,
                    env.policeMaskedObservationSpace,
                    env.policeActionSpace,
                    {},
                ),
                "jack-policy": (
                    None,
                    env.jackMaskedObservationSpace,
                    env.jackActionSpace,
                    {},
                ),
                # "police-policy": (RandomPolicy,env.policeMaskedObservationSpace,env.policeActionSpace, {}),
            },
            # policies_to_train=["police-policy", "jack-policy"],
            policy_mapping_fn=policy_mapping_fn,
        )
        .callbacks(SelfPlayCallback)
    )
    return config


# tuner=tune.Tuner("PPO",config=config.to_dict())
# results = tuner.fit()
from ray.tune.schedulers import ASHAScheduler

asha_scheduler = ASHAScheduler(
    time_attr="training_iteration",
    # metric="episode_reward_mean",
    metric="policy_reward_mean/police-policy",
    mode="max",
    reduction_factor=3,
    brackets=1,
)
reporter = tune.CLIReporter(
    metric_columns=[
        "training_iteration",
        "timesteps_total",
        "episode_len_mean",
        "policy_reward_mean/police-policy",
        "policy_reward_mean/jack-policy",
    ]
)
# ref: https://github.com/ray-project/ray/blob/master/python/ray/tune/tune.py
# results = tune.run(
#     "PPO",
#     name="lstm2",
#     config=config.to_dict(),
#     checkpoint_freq=5,  #  How many training iterations between checkpoints.
#     keep_checkpoints_num=10,  # needs checkpoint_score_attr
#     checkpoint_score_attr="policy_reward_mean/police-policy",
#     resume="AUTO",
#     local_dir="~/ray_results",
#     # num_samples=14, #number of trials to attemps
#     # scheduler=asha_scheduler,
#     progress_reporter=reporter,
#     stop={
#         # "training_iteration": 1
#         "timesteps_total": 2e6
#     },
#     # callbacks=[SelfPlayTuneCallback]
# )

import argparse
import os
from pathlib import Path


def trainJackPolicy(ppoAgent,exportPath):

    assert "multiagent" in ppoAgent.get_config()
    ppoAgent.get_config()["multiagent"]["policies_to_train"]=["jack-policy"]

    v = "1"
    iter=0
    jackPolicyRewardMean=-1
    while jackPolicyRewardMean<60:
        res=ppoAgent.train()
        iter=res["training_iteration"]
        #save if improved model found
        if jackPolicyRewardMean!=-1 and res["policy_reward_mean"]["jack-policy"]>jackPolicyRewardMean:
            ppoAgent.export_policy_model(exportPath+"/models/jack/"+str(iter),policy_id="jack-policy")
            ppoAgent.save(exportPath+"/ppoagent")
        jackPolicyRewardMean=res["policy_reward_mean"]["jack-policy"]
        print(f"{iter}:jack:{jackPolicyRewardMean}")



def trainPolicePolicy(ppoAgent,exportPath):

    assert "multiagent" in ppoAgent.get_config()
    ppoAgent.get_config()["multiagent"]["policies_to_train"]=["police-policy"]

    iter=0
    policePolicyRewardMean=-1
    while policePolicyRewardMean<15:
        res=ppoAgent.train()
        iter=res["training_iteration"]
        #save if improved model found
        if policePolicyRewardMean!=-1 and res["policy_reward_mean"]["police-policy"]>policePolicyRewardMean:
            ppoAgent.export_policy_model(exportPath+"/models/police/"+str(iter),policy_id="police-policy")
            ppoAgent.save(exportPath+"/ppoagent")
        policePolicyRewardMean=res["policy_reward_mean"]["police-policy"]
        print(f"{iter}:police:{policePolicyRewardMean}")


def selfPlayLoop():
    config=getConfig()
    env = ChapelPoliceEnv(None)
    parser = argparse.ArgumentParser(
        description="Train a model or resume from checkpoint"
    )
    parser.add_argument(
        "exportPath" ,
        help="Export Path.",
    )

    parser.add_argument(
        "checkpointPath",
        help="checkpoint in inside expoerPath/ppoAgent",
    )
    args = parser.parse_args()
    isRestore=False
    if args.exportPath:
        if not os.path.exists(args.exportPath):
            print("export_path doesn't exist, creating it with default config...")
            os.makedirs(args.checkpoint_path)

        else:
            isRestore=True


    ppoAgent: PPO = PPO(env="whitechapel", config=config)
    if isRestore:
        ppoAgent.restore(args.exportPath+"/ppoagent/"+args.checkpointPath)

    while True:
        trainJackPolicy(ppoAgent,args.exportPath)
        trainPolicePolicy(ppoAgent,args.exportPath)

selfPlayLoop()

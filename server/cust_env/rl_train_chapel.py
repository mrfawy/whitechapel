import argparse
import os
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple
from tianshou.env.pettingzoo_env import PettingZooEnv
from tianshou.trainer.onpolicy import OnpolicyTrainer
import torch.nn as nn
import torch.nn.functional as F

import gymnasium
import numpy as np
from tianshou.utils.net.discrete import Actor, Critic
import torch
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.policy import BasePolicy, PPOPolicy, MultiAgentPolicyManager, RandomPolicy
from tianshou.trainer import onpolicy_trainer
from tianshou.utils import TensorboardLogger
from tianshou.utils.net.common import Net
from torch.utils.tensorboard import SummaryWriter

from WhiteChapelEnv import WhiteChapelEnv
from cust_env.ModelBank import ModelBank
from cust_env.PolicyFactory import PolicyFactory
from cust_env.adapter.JackAdapter import JackAdapter
from cust_env.adapter.PoliceAdapter import PoliceAdapter
from events.GameEvent import ActorType
from Game import Game


class Trainer:
    def __init__(self, watch=False):
        super(Trainer).__init__()
        self.buffer_size: int = int(1e5)
        self.lr = 1e-4
        self.gamma = 0.9
        self.max_epoch = 1
        self.step_per_epoch = int(1e5)
        self.repeat_per_collect = 2

        self.step_per_collect = int(1e2)
        self.update_per_step = 0.1
        self.batch_size = 512

        self.env_train_num = 1
        self.env_test_num = 1

        self.win_rate = 0.7  # the expected winning rate: Optimal policy can get 0.7
        self.render = None

        self.watch = watch

        self.logdir = "log"

        # the learned agent plays as the agent_id-th player. Choices are 1 and 2.",
        self.agent_id = None

        self.jack_path = None
        self.police_path = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.modelBank = ModelBank()

    def get_agents(
        self,
        jack_pol_id: Optional[str] = None,
        police_pol_id: Optional[str] = None,
        optim: Optional[torch.optim.Optimizer] = None,
    ) -> Tuple[BasePolicy, torch.optim.Optimizer, list]:
        agent_jack = self.modelBank.loadJack(jack_pol_id)
        agent_police = self.modelBank.loadPolice(police_pol_id)

        agents = [agent_jack, agent_police]
        policy = MultiAgentPolicyManager(agents, self.get_env())
        return policy, optim, env.agents

    def get_env(self, render_mode=None):
        raw = WhiteChapelEnv()
        return PettingZooEnv(raw)

    def train_agent(
        self,
        agent_jack: Optional[BasePolicy] = None,
        agent_police: Optional[BasePolicy] = None,
        optim: Optional[torch.optim.Optimizer] = None,
    ) -> Tuple[dict, BasePolicy]:
        # ======== environment setup =========
        train_envs = DummyVectorEnv([self.get_env for _ in range(self.env_train_num)])
        test_envs = DummyVectorEnv([self.get_env for _ in range(self.env_test_num)])

        # ======== agent setup =========
        policy, optim, agents = self.get_agents(
            agent_jack=agent_jack,
            agent_police=agent_police,
            optim=optim,
        )

        # ======== collector setup =========
        buffer = VectorReplayBuffer(self.buffer_size, buffer_num=self.env_train_num)
        train_collector = Collector(policy, train_envs, buffer)
        test_collector = Collector(policy, test_envs)

        # ======== tensorboard logging setup =========
        log_path = os.path.join(self.logdir, "whitechapel", "ppo")
        writer = SummaryWriter(log_path)
        writer.add_text("args", str(self))
        logger = TensorboardLogger(writer)

        # ======== callback functions used during training =========
        def save_best_fn(policy):
            model_save_path = os.path.join(args.logdir, "whitechapel/ppo/jack.pth")
            torch.save(policy.policies["jack"].state_dict(), model_save_path)

            model_save_path = os.path.join(args.logdir, "whitechapel/ppo/police.pth")
            torch.save(policy.policies["police"].state_dict(), model_save_path)

        def stop_fn(mean_rewards):
            return mean_rewards >= self.win_rate

            #

        #
        #     ``f(rewards: np.ndarray with shape (num_episode, agent_num)) ->
        #     np.ndarray with shape (num_episode,)``, used in multi-agent rl.
        #     we need to return a single scalar for each episode's result to monitor
        #     training in the multi-agent rl setting. this function specifies what is the
        #     desired metric, e.g., the reward of agent 1 or the average reward over
        #     all agents.
        def reward_metric(self, rews):
            return rews[:, self.agent_id - 1]

        # trainer
        result = OnpolicyTrainer(
            policy,
            train_collector,
            test_collector,
            max_epoch=self.max_epoch,
            step_per_epoch=self.step_per_epoch,
            repeat_per_collect=self.repeat_per_collect,
            episode_per_test=self.env_test_num,
            batch_size=self.batch_size,
            step_per_collect=self.step_per_collect,
            stop_fn=stop_fn,
            save_best_fn=save_best_fn,
            logger=logger,
            test_in_train=False,
            reward_metric=reward_metric,
        ).run()

        return result, policy.policies[agents[args.agent_id - 1]]

    # ======== a test function that tests a pre-trained agent ======
    def watch(
        self,
        agent_jack: Optional[BasePolicy] = None,
        agent_police: Optional[BasePolicy] = None,
    ) -> None:
        env = DummyVectorEnv([lambda: get_env(render_mode="human")])
        policy, optim, agents = self.get_agents(
            args,
            agent_jack=agent_jack,
            agent_police=agent_police,
        )
        policy.eval()
        policy.policies[agents[args.agent_id - 1]]
        collector = Collector(policy, env, exploration_noise=True)
        result = collector.collect(n_episode=5, render=args.render)
        rews, lens = result["rews"], result["lens"]
        print(
            f"Final reward: {rews[:, args.agent_id - 1].mean()}, length: {lens.mean()}"
        )


if __name__ == "__main__":
    # train the agent and watch its performance in a match!

    import Game

    Game.setupLogger()
    trainer = Trainer()
    result, agent = trainer.train_agent()
    print("================= trianing done ===========================")
    trainer.watch(None, agent)

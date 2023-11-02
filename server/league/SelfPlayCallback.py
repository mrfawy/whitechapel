import logging
from typing import Optional
from ray.rllib.algorithms.callbacks import DefaultCallbacks

from uuid import uuid4
from league.ModelBank import ModelBank
import league.JackPlayer as jp
from league.Player import Player
import league.PolicePlayer as pp
import random

from league.PolicyType import PolicyType


class SelfPlayCallback(DefaultCallbacks):
    def __init__(self):
        super().__init__()
        self.mb = ModelBank()

    # store to bank if trained a good policy
    def exportBestTrainedPolicy(self, algorithm, result):
        for pol in algorithm.config.policies_to_train:
            thresholds = {PolicyType.jack: .6, PolicyType.police: .6}
            opponent_pol=[k for k  in thresholds.keys() if k!=pol][0]

            # trainable win rate policy exceeds threshold, add it to the bank
            pol_rew=result["hist_stats"][f"policy_{pol}_reward"]
            opponent_rew=result["hist_stats"][f"policy_{opponent_pol}_reward"]
            assert len(pol_rew) == len(opponent_rew)
            won = 0
            for r_pol, r_opponent in zip(pol_rew, opponent_rew):
                if r_pol > r_opponent:
                    won += 1
            win_rate = won / len(pol_rew)

            result[f"win_rate_{pol}"] = win_rate
            if win_rate > thresholds[pol]:
                pid = str(uuid4())
                w = algorithm.get_policy(pol).model.state_dict()
                if pol == PolicyType.jack:
                    player = jp.JackPlayer(pid, state_dict=w)
                else:
                    player = pp.PolicePlayer(pid, state_dict=w)
                player.persist()
                logging.info(
                    f"========================= Added policy to bank {pol} ->{player.id}========================"
                )

    # sample fixed opponent from bank
    def sampleOpponentPolicy(self, algorithm):
        for p in algorithm.config.policies.keys():
            # it's a fixed policy
            if p not in algorithm.config.policies_to_train:
                player: Optional[Player] = self.samplePlayer(p)
                if player:
                    algorithm.get_policy(p).model.load_state_dict(player.state_dict)
                    algorithm.workers.sync_weights()
                    logging.info(f"sampled from bank:{player.id}->{p}")
                else:
                    logging.warning(
                        f"Nothing in bank, skipping sampling for policy:{p}"
                    )

    # preload existing policy to train
    def preloadTrainablePolicy(self, algorithm):
        key = "callback_conf"
        if key in algorithm.config:
            player = algorithm.config[key]["player"]
            pol = (
                PolicyType.jack
                if isinstance(player, jp.JackPlayer)
                else PolicyType.police
            )
            algorithm.get_policy(pol).model.load_state_dict(player.state_dict)
            algorithm.workers.sync_weights()
            logging.info(f"Starting training from a pretrained player {player} ->{pol}")

    def samplePlayer(self, pol: PolicyType) -> Optional[Player]:
        l = (
            self.mb.listPolicePlayers()
            if pol == PolicyType.police
            else self.mb.listJackPlayers()
        )
        if l:
            return random.choice(l)

    def on_train_result(self, *, algorithm, result, **kwargs):
        self.exportBestTrainedPolicy(algorithm, result)
        self.sampleOpponentPolicy(algorithm)

    def on_algorithm_init(self, *, algorithm, **kwargs) -> None:
        self.preloadTrainablePolicy(algorithm)
        self.sampleOpponentPolicy(algorithm)

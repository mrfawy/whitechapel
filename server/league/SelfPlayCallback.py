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
            thresholds = {PolicyType.jack: -100, PolicyType.police: -100}

            # trainable policy exceeds threshold, add it to the bank
            if (
                pol in result["policy_reward_mean"]
                and result["policy_reward_mean"][pol] >= thresholds[pol]
            ):
                id = str(uuid4())
                w = algorithm.get_policy(pol).model.state_dict()
                player = (
                    jp.JackPlayer(id, state_dict=w)
                    if pol == PolicyType.jack
                    else pp.PolicePlayer(id, state_dict=w)
                )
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

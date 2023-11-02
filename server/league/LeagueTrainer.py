import logging
from typing import List
from league.ModelBank import ModelBank
from league.Player import Player
from league.Match import Match
from league.PolicyType import PolicyType
from league.RLibTrainer import RLibTrainer
import random
import math
import numpy as np

"""
ref: https://www.youtube.com/watch?v=zAtcRbYdvuw
Input:
     - A,B pools : A[a0] , B[b0]
     - max_pool_size:25
     - swap_freq:20
     - reward_threshold :.7
     - eval_rounds:1000
     - base_Elo:1000
     - p: 20%

 pool A[a0] , pool B =[b0]
While True
     flip a coin to train A or train B:
         If Train A:
             pick random a_i from A to train
             B is non trainable, at each k episodes uniform pick b_i from B
             train till mean reward>=reward_threshold, store  a++ in A
         elIf Train B:
            - A is non trainable, at each swap_freq episodes pick a_x from A 
             train till mean reward>=reward_threshold, store  b++ in B
    if population |A| or |B| >= max_pool_size:
        for eval_rounds games: 
            play random a_i vs b_i -> update Elo scores
         Sort A by Elo and eliminate the lowest p%
         Sort B by Elo and eliminate the lowest p%
"""


class LeagueTrainer:
    def __init__(self, isRemote: bool, trainer: RLibTrainer = RLibTrainer()):
        super(LeagueTrainer, self).__init__()
        self.max_pool_size = 10
        self.polices = [PolicyType.jack, PolicyType.police]
        # self.policies_w = [0.5, 0.5]  # how often we pick a policy to train
        self.policies_w = [1, 0]  # how often we pick a policy to train
        self.isRemote = isRemote
        self.mb = ModelBank()
        self.trainer = trainer
        self.done = False

    def train(self):
        round = 0
        while not self.done:
            policyToTrain = random.choices(self.polices, self.policies_w, k=1)[0]
            logging.info(f"starting training for round{round}. Training:{policyToTrain}")

            self.trainer.train(
                self.isRemote,
                policyToTrain,
                pretrainedPlayer=self.samplePreTrained(policyToTrain),
            )
            self.rescoreLeague()
            self.evolvePopulation(self.mb.listJackPlayers())
            self.evolvePopulation(self.mb.listPolicePlayers())
            logging.info(f"finished training for round{round}")
            round += 1

    # if we have some players to sample from, choose by ELo as prob
    def samplePreTrained(self, pol: PolicyType):
        players = (
            self.mb.listJackPlayers()
            if pol == PolicyType.jack
            else self.mb.listPolicePlayers()
        )
        if players:
            ratings = [p.rating for p in players]
            # softmax(ratings)
            probs = np.exp(ratings) / np.sum(np.exp(ratings))
            player = random.choices(players, probs, k=1)[0]
            return player

    def rescoreLeague(self, startMatchProb=0.5):
        jackPlayers = self.mb.listJackPlayers()
        policePlayers = self.mb.listPolicePlayers()
        for j in jackPlayers:
            for k in policePlayers:
                # flip a coin if this match will be played
                if random.random() >= startMatchProb:
                    m = Match(j, k, self.isRemote, self.trainer)
                    score = m.play()
                    # calc new elo score and update it
                    j.rating, k.rating = self.calcEloRating(j.rating, k.rating, score)
                    j.persist()
                    k.persist()

    # REF: https://www.omnicalculator.com/sports/elo
    # d determines whether Player A wins(1) or lose (0)
    def calcEloRating(self, ra, rb, d, k=32):
        def prob(ra, rb):
            return 1.0 / (1 + math.pow(10, (rb - ra) / 400))

        # Win prob for Player a
        pa = prob(ra, rb)
        pb = 1 - pa

        # When Player A wins
        if d == 1:
            ra += k * (1 - pa)
            rb += k * (0 - pb)

        # Case -2 When Player B wins
        else:
            ra += k * (0 - pa)
            rb += k * (1 - pb)

        ra = round(ra)
        rb = round(rb)
        print(f"Updated Ratings:ra:{ra},rb:{rb}")
        return ra, rb

    # sort by ranking, kill lowest threshold%
    def evolvePopulation(self, players: List[Player], threshold=0.2):
        if len(players) >= self.max_pool_size:
            sortedPlayers = sorted(players, key=lambda p: p.rating, reverse=False)
            mid = int(len(sortedPlayers) * threshold)
            die = sortedPlayers[:mid]
            for p in die:
                p.remove()

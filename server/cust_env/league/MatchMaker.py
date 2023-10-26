# SBBM(skill by matchmaking)


from typing import List
from cust_env.ModelBank import ModelBank
from cust_env.league.JackPlayer import JackPlayer
from cust_env.league.Player import Player
from cust_env.league.PolicePlayer import PolicePlayer
from cust_env.league.Match import Match


class SelfPlay(object):
    def __init__(self, arg):
        super(SelfPlay, self).__init__()
        self.arg = arg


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
        rescore all players as base_Elo (1000 base Elo score)
        for eval_rounds games: 
            play random a_i vs b_i -> update Elo scores
         Sort A by Elo and eliminate the lowest p%
         Sort B by Elo and eliminate the lowest p%
"""


def rescore(jackPlayers: List[JackPlayer], policePlayers: List[PolicePlayer]):
    pop = 10
    for j in jackPlayers:
        for k in policePlayers:
            m = Match(j, k)
            score = m.play()
            # calc new elo score and update it
            jr, kr = m.EloRating(j.rating, k.rating, score)
            j.rating = jr
            k.rating = kr


"""
ref: https://arxiv.org/pdf/1807.01281.pdf
5.4.1 Training Game """


def SBBM():
    pass


def loadJackPopulation():
    ids = ModelBank().listStoredJackIds()
    players = [JackPlayer(id.split(".")[0]) for id in ids]
    print(players)
    return players


# sort by ranking, kill lowest 50% and replicate the surviving 50%
def evolvePopulation(players: List[Player]):
    sortedPlayers = sorted(players, key=lambda p: p.rating, reverse=True)
    mid = len(sortedPlayers) // 2
    die = sortedPlayers[mid:]
    survive = sortedPlayers[:mid]
    for p in die:
        p.remove()
    for p in survive:
        cloned = p.clone()
        cloned.persist()


def gen0Jack():
    jack0: JackPlayer = JackPlayer("jack0", policy=ModelBank().loadJack(None))
    for i in range(10):
        cloned = jack0.clone()
        cloned.persist()


if __name__ == "__main__":
    pop = loadJackPopulation()
    evolvePopulation(pop)

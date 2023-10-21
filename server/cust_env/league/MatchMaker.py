# SBBM(skill by matchmaking)


from typing import List
from cust_env.ModelBank import ModelBank
from cust_env.league.JackPlayer import JackPlayer
from cust_env.league.Player import Player
from cust_env.league.PolicePlayer import PolicePlayer
from cust_env.league.Match import Match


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

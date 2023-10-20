# SBBM(skill by matchmaking)


from typing import List
from cust_env.ModelBank import ModelBank
from cust_env.league.Match import Match
from cust_env.league.Player import JackPlayer, PolicePlayer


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


# sort by ranking, kill lowest 50% and replicate the surviving 50%
def evolvePopulation(jackPlayers: List[JackPlayer], policePlayers: List[PolicePlayer]):
    mb = ModelBank()
    sortedJack = sorted(jackPlayers, key=lambda p: p.rating, reverse=True)
    mid = len(sortedJack) // 2
    die = sortedJack[mid:]
    survive = sortedJack[:mid]
    for p in die:
        mb.removeJack(p.id)
    for p in survive:
        p.clone()


if __name__ == "__main__":
    pass

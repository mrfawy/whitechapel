from league.JackPlayer import JackPlayer
from league.LeagueTrainer import LeagueTrainer
import torch.nn as nn

from league.ModelBank import ModelBank


# Ref: https://www.omnicalculator.com/sports/elo
def test_elo():
    l = LeagueTrainer(False)

    ra = 1000
    rb = 1500
    # win
    x, y = l.calcEloRating(ra, rb, 1, k=32)
    assert x == 1030
    assert y == 1470
    # lose
    x, y = l.calcEloRating(ra, rb, 0, k=32)
    assert x == 998
    assert y == 1502

    ra = 2000
    rb = 1500
    # win
    x, y = l.calcEloRating(ra, rb, 1, k=32)
    assert x == 2002
    assert y == 1498
    # lose
    x, y = l.calcEloRating(ra, rb, 0, k=32)
    assert x == 1970
    assert y == 1530


def test_evolvePopulation():
    dummy_policy = nn.Linear(5, 10)
    pop = [
        JackPlayer(id=str(f"evo_{i}"), rating=(i + 1) * 100, state_dict=dummy_policy)
        for i in range(10)
    ]
    # save it
    [p.persist() for p in pop]
    assert len(pop) == 10
    l = LeagueTrainer(False)
    l.max_pool_size = 10
    l.evolvePopulation(pop, threshold=0.2)
    rem = [p for p in ModelBank().listJackPlayers() if p.id.startswith("evo_")]
    assert len(rem) == 8
    assert "evo_0" not in [p.id for p in rem]  # low ratings removed
    assert "evo_9" in [p.id for p in rem]  # high ratings kept
    # clean the rest
    [p.remove() for p in rem]

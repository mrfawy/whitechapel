from league.ModelBank import ModelBank
from league.JackPlayer import JackPlayer
import torch.nn as nn

from league.PolicePlayer import PolicePlayer


def test_jack():
    b = ModelBank()
    dummy_policy = nn.Linear(5, 10)
    id = "123"
    p = JackPlayer(id=id, state_dict=dummy_policy.state_dict())
    b.store(p)
    assert id in [i.id for i in b.listJackPlayers()]

    p2 = JackPlayer(id=id)
    assert p2.state_dict != None
    b.remove(p2)
    assert id not in [i.id for i in b.listJackPlayers()]


def test_Police():
    b = ModelBank()
    dummy_policy = nn.Linear(5, 10)
    id = "321"
    p = PolicePlayer(id=id, state_dict=dummy_policy.state_dict())
    b.store(p)
    assert id in [i.id for i in b.listPolicePlayers()]

    p2 = PolicePlayer(id=id)
    assert p2.state_dict != None
    b.remove(p2)
    assert id not in [i.id for i in b.listPolicePlayers()]

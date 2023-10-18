from cust_env.ModelBank import ModelBank
from cust_env.PolicyFactory import PolicyFactory


def test_jack():
    b = ModelBank()
    id = b.storeJack(PolicyFactory().getJackPolicy())
    assert b.loadJack(id) != None
    b.removeJack(id)


def test_Police():
    b = ModelBank()
    id = b.storePolice(PolicyFactory().getPolicePolicy())
    assert b.loadPolice(id) != None
    b.removePolice(id)

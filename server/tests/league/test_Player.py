from cust_env.ModelBank import ModelBank
from cust_env.league.JackPlayer import JackPlayer
from cust_env.league.PolicePlayer import PolicePlayer


def test_jackPlayer():
    someId = "123"
    jack: JackPlayer = JackPlayer(someId, policy=ModelBank().loadJack(None))
    jack.persist()

    # assert it can be loaded
    p = JackPlayer(someId)
    assert p != None
    assert p.rating == 1000
    assert p.policy != None
    # remove it
    p.remove()


def test_policePlayer():
    someId = "321"
    police: PolicePlayer = PolicePlayer(someId, policy=ModelBank().loadPolice(None))
    police.persist()

    # assert it can be loaded
    p = PolicePlayer(someId)
    assert p != None
    assert p.rating == 1000
    assert p.policy != None
    # remove it
    p.remove()


def test_cloneJack():
    someId = "123"
    jack: JackPlayer = JackPlayer(someId, policy=ModelBank().loadJack(None))
    cloned = jack.clone()
    cloned.persist()

    # assert it can be loaded
    p = JackPlayer(cloned.id)
    assert p != None
    assert p.rating == 1000
    assert p.policy != None
    cloned.remove()


def test_clonePolice():
    someId = "321"

    police: PolicePlayer = PolicePlayer(someId, policy=ModelBank().loadPolice(None))
    cloned = police.clone()
    cloned.persist()

    p = PolicePlayer(cloned.id)
    assert p != None
    assert p.rating == 1000
    assert p.policy != None
    cloned.remove()

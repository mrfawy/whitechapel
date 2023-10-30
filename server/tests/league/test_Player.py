from league.ModelBank import ModelBank
from league.JackPlayer import JackPlayer
from league.PolicePlayer import PolicePlayer


def test_jackPlayer():
    someId = "123"
    jack: JackPlayer = JackPlayer(someId, state_dict=ModelBank().loadJack(None))
    jack.persist()

    # assert it can be loaded
    p = JackPlayer(someId)
    assert p != None
    assert p.rating == 1000
    assert p.state_dict != None
    # remove it
    p.remove()


def test_policePlayer():
    someId = "321"
    police: PolicePlayer = PolicePlayer(someId, state_dict=ModelBank().loadPolice(None))
    police.persist()

    # assert it can be loaded
    p = PolicePlayer(someId)
    assert p != None
    assert p.rating == 1000
    assert p.state_dict != None
    # remove it
    p.remove()


def test_cloneJack():
    someId = "123"
    jack: JackPlayer = JackPlayer(someId, state_dict=ModelBank().loadJack(None))
    cloned = jack.clone()
    cloned.persist()

    # assert it can be loaded
    p = JackPlayer(cloned.id)
    assert p != None
    assert p.rating == 1000
    assert p.state_dict != None
    cloned.remove()


def test_clonePolice():
    someId = "321"

    police: PolicePlayer = PolicePlayer(someId, state_dict=ModelBank().loadPolice(None))
    cloned = police.clone()
    cloned.persist()

    p = PolicePlayer(cloned.id)
    assert p != None
    assert p.rating == 1000
    assert p.state_dict != None
    cloned.remove()

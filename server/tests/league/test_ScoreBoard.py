from cust_env.league.ScoreBoard import ScoreBoard


def test_flow():
    sb1 = ScoreBoard()
    someId = 123
    sb1.storeScore(someId, 10)

    sb2 = ScoreBoard()
    assert sb2.getScore(someId) == 10

    sb1.removeScore(someId)

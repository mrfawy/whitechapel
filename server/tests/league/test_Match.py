from league.JackPlayer import JackPlayer
from league.ModelBank import ModelBank
from league.Match import Match
from league.PolicePlayer import PolicePlayer
from league.RLibTrainer import RLibTrainer


def test_play():
    j = JackPlayer("j")
    p = PolicePlayer("p")
    m = Match(j, p, isRemote=False, trainer=RLibTrainer())
    m.play()
    # todo:assert score calc

import logging
import math
from tianshou.data import Collector
from tianshou.env import DummyVectorEnv, SubprocVectorEnv
from tianshou.env.pettingzoo_env import PettingZooEnv

from cust_env.WhiteChapelEnv import WhiteChapelEnv
from cust_env.league.JackPlayer import JackPlayer
from cust_env.league.PolicePlayer import PolicePlayer
from cust_env.league.PolicyLoader import PolicyLoader
import sys

logging.basicConfig(
    filename="log.log",
    level=logging.INFO,
)
logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))


class Match:
    def __init__(self, jack: JackPlayer, police: PolicePlayer):
        super(Match, self).__init__()
        self.jack = jack
        self.police = police

        self.num_env = 5

    def get_env(self):
        return PettingZooEnv(WhiteChapelEnv())

    # play return winner?
    def play(self) -> int:
        env = SubprocVectorEnv([self.get_env for _ in range(self.num_env)])

        policy = PolicyLoader().get_agents(self.get_env(), self.jack.id, self.police.id)
        policy.eval()
        collector = Collector(policy, env)
        result = collector.collect(n_episode=self.num_env)
        rews, lens = result["rews"], result["lens"]
        logging.info(f"Final Reward:{rews}")
        logging.info(f"Length:{lens}")
        jackWonFreq = sum([1 for r in result["rews"][:, 0] if r > 0])
        # jack won in k games (treated as a single game)
        score = 1 if jackWonFreq > self.num_env // 2 else 0
        return score

    # ref: https://www.geeksforgeeks.org/elo-rating-algorithm/
    # d determines whether
    # Player A wins or Player B.
    def EloRating(self, ra, rb, d, k=32):
        prob = lambda ra, rb: 1.0 / (1 + math.pow(10, (rb - ra) / 400))
        # Win prob for Player a
        pa = prob(ra, rb)
        pb = 1 - pa

        # When Player A wins
        if d == 1:
            ra += k * (1 - pa)
            rb += k * (0 - pb)

        # Case -2 When Player B wins
        else:
            ra += k * (0 - pa)
            rb += k * (1 - pb)

        ra = round(ra)
        rb = round(rb)
        print(f"Updated Ratings:ra:{ra},rb:{rb}")
        return ra, rb


if __name__ == "__main__":
    m = Match(None, None)
    m.EloRating(1613, 1388, 1)

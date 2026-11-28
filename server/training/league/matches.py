"""Evaluation matches: whole games between a Jack and a police policy, on fixed seeds."""

import random
from dataclasses import dataclass

from rl.common import Outcome, Side
from rl.env import WhitechapelEnv
from rl.policies import Policy
from rl.rewards import RewardConfig


@dataclass
class MatchResult:
    games: int
    jackWins: int
    arrests: int

    @property
    def jackScore(self) -> float:
        return self.jackWins / self.games if self.games else 0.0


def play(jack: Policy, police: Policy, games: int, seed: int) -> MatchResult:
    """`games` whole games, seeds seed, seed+1, …; the same seeds give the same setups."""
    assert jack.side == Side.jack and police.side == Side.police
    belief = police.readsBelief
    env = WhitechapelEnv(police_belief=belief,
                         rewards=None if belief else RewardConfig(police_location=0.0, police_hideout=0.0))
    wins = arrests = 0
    for g in range(games):
        env.reset(seed=seed + g)
        rng = random.Random(seed + g)
        for p in (jack, police):
            p.startEpisode(rng)
        while not all(env.terminations.values()):
            player = jack if env.agent_selection == Side.jack else police
            env.step(player.act(env, rng))
        outcome = env.infos[Side.jack]["outcome"]
        wins += outcome.jackWon
        arrests += outcome == Outcome.JACK_ARRESTED
    return MatchResult(games, wins, arrests)

"""Evaluation matches: whole games between a Jack and a police policy, on fixed seeds."""

import random

from rl.env import WhitechapelEnv
from rl.outcome import Outcome
from rl.policies import Policy
from rl.side import Side
from training.league.match_result import MatchResult


def play(jack: Policy, police: Policy, games: int, seed: int) -> MatchResult:
    """`games` whole games, seeds seed, seed+1, …; the same seeds give the same setups."""
    if jack.side != Side.jack or police.side != Side.police:
        raise ValueError(f"a match is a Jack against the police, not {jack} against {police}")
    env = WhitechapelEnv(policeBelief=police.readsBelief)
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

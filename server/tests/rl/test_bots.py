"""Scripted policies (rl/bots.py)."""

import random

import numpy as np
import pytest

from components.track.BeliefTracker import _distances
from rl.common import Side
from rl.bots import BOTS, bot
from rl.env import WhitechapelEnv


def play(jack, police, seed, single_night=True, onJackTurn=None):
    env = WhitechapelEnv(single_night=single_night)
    env.reset(seed=seed)
    rng = random.Random(seed)
    while not all(env.terminations.values()):
        agent = env.agent_selection
        if agent == Side.jack and onJackTurn:
            onJackTurn(env)
        a = (jack if agent == Side.jack else police)(env, agent, rng)
        assert a in env.legalActions(), f"{agent} bot chose an illegal action"
        env.step(a)
    return env


@pytest.mark.parametrize("side,name", [(s, n) for s in BOTS for n in BOTS[s]])
def test_bots_play_legal_whole_games(side, name):
    other = Side.police if side == Side.jack else Side.jack
    for seed in range(3):
        mine, theirs = bot(side, name), bot(other, "random")
        jack, police = (mine, theirs) if side == Side.jack else (theirs, mine)
        env = play(jack, police, seed, single_night=False)
        assert env.infos[Side.jack]["winner"] in (Side.jack, Side.police)


def test_unknown_bot_names_the_choices():
    with pytest.raises(ValueError, match="shortest_path"):
        bot(Side.jack, "nope")


def test_shortest_path_jack_never_moves_away_from_home():
    gaps = []

    def check(env):
        tf = env.game.trackingFacade
        gaps.append(_distances(env.game.graphFacade)[tf.getJackLoc().idx, tf.getJackGoal().idx])

    for seed in range(5):
        gaps.clear()
        play(bot(Side.jack, "shortest_path"), bot(Side.police, "random"), seed, onJackTurn=check)
        # police may block the way, but with no police in reach he gets closer
        assert gaps[-1] <= gaps[0]


def test_scripted_jacks_beat_random_jack():
    wins = {}
    for name in ("random", "shortest_path"):
        envs = [play(bot(Side.jack, name), bot(Side.police, "random"), s) for s in range(20)]
        wins[name] = np.mean([e.infos[Side.jack]["winner"] == Side.jack for e in envs])
    assert wins["shortest_path"] > wins["random"] + 0.3


def beliefLogScore(wanderMix, games=30):
    """Mean log belief at Jack's real spot on his turns (higher is better)."""
    scores = []

    def check(env):
        tf = env.game.trackingFacade
        bt = tf.beliefTracker
        bt.wanderMix = wanderMix
        if bt.p is not None and tf.getMove() > 0:
            scores.append(np.log(bt.locBeliefVector()[tf.getJackLoc().idx]))

    for seed in range(games):
        play(bot(Side.jack, "wander"), bot(Side.police, "random"), seed, onJackTurn=check)
    return float(np.mean(scores))


def test_belief_follows_a_wandering_jack():
    # B4: a Jack who hides where he's going (wanders, then heads home late) must
    # keep real probability on his true spot. A move model that assumes he always
    # heads home (wanderMix=0) scores clearly worse here.
    assert beliefLogScore(0.3) > beliefLogScore(0.0) + 0.15

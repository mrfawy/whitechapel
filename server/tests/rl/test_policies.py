"""Policies (rl/policies): the interface, the scripted ones, and making them by name."""

import random

import numpy as np
import pytest

from components.track.belief.board_cache import distances
from rl.env import WhitechapelEnv
from rl.outcome import Outcome
from rl.policies import REGISTRY, Policy, make, names
from rl.side import Side


def play(jack, police, seed, single_night=True, onJackTurn=None):
    env = WhitechapelEnv(single_night=single_night)
    env.reset(seed=seed)
    rng = random.Random(seed)
    while not all(env.terminations.values()):
        agent = env.agent_selection
        if agent == Side.jack and onJackTurn:
            onJackTurn(env)
        a = (jack if agent == Side.jack else police).act(env, rng)
        assert a in env.legalActions(), f"{agent} policy chose an illegal action"
        env.step(a)
    return env


@pytest.mark.parametrize("side,name", [(s, n) for s in REGISTRY for n in names(s)])
def test_every_policy_implements_the_interface_and_plays_legal_whole_games(side, name):
    policy = make(side, name)
    assert isinstance(policy, Policy) and policy.side == side
    other = side.opponent
    for seed in range(3):
        mine, theirs = make(side, name), make(other, "random")
        jack, police = (mine, theirs) if side == Side.jack else (theirs, mine)
        env = play(jack, police, seed, single_night=False)
        assert env.infos[Side.jack]["winner"] in (Side.jack, Side.police)


def test_unknown_policy_names_the_choices():
    with pytest.raises(ValueError, match="shortest_path"):
        make(Side.jack, "nope")


def test_only_policies_that_read_the_belief_say_so():
    assert make(Side.police, "heuristic").readsBelief
    assert not any(make(s, n).readsBelief for s in REGISTRY for n in names(s) if (s, n) != (Side.police, "heuristic"))


def test_shortest_path_jack_never_moves_away_from_home():
    gaps = []

    def check(env):
        tf = env.game.trackingFacade
        gaps.append(distances(env.game.graphFacade)[tf.getJackLoc().idx, tf.getJackGoal().idx])

    for seed in range(5):
        gaps.clear()
        play(make(Side.jack, "shortest_path"), make(Side.police, "random"), seed, onJackTurn=check)
        # police may block the way, but with no police in reach he gets closer
        assert gaps[-1] <= gaps[0]


@pytest.mark.slow
def test_scripted_jacks_beat_random_jack():
    wins = {}
    for name in ("random", "shortest_path"):
        envs = [play(make(Side.jack, name), make(Side.police, "random"), s) for s in range(20)]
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
        play(make(Side.jack, "wander"), make(Side.police, "random"), seed, onJackTurn=check)
    return float(np.mean(scores))


@pytest.mark.slow
def test_belief_follows_a_wandering_jack():
    # B4: a Jack who hides where he's going (wanders, then heads home late) must
    # keep real probability on his true spot. A move model that assumes he always
    # heads home (wanderMix=0) scores clearly worse here.
    assert beliefLogScore(0.3) > beliefLogScore(0.0) + 0.15


def test_visited_share_is_the_share_of_particles_through_each_spot():
    env = WhitechapelEnv(single_night=True)
    env.reset(seed=6)
    rng = random.Random(6)
    for _ in range(40):
        env.step(rng.choice(env.legalActions()))
    share = env.game.trackingFacade.beliefTracker.visitedShare()
    assert share.shape == (env.encoding.S,) and share.min() >= 0 and share.max() <= 1
    for loc in env.game.trackingFacade.publicRecord.crimeScenesTonight:
        assert share[loc.idx] == 1  # every imaginary Jack started there


def test_evasive_jack_keeps_his_hideout_reachable():
    dist = None

    def check(env):
        nonlocal dist
        tf, S = env.game.trackingFacade, env.encoding.S
        dist = dist if dist is not None else distances(env.game.graphFacade)
        legal = [a for a in env.legalActions() if a < 3 * S]
        a = make(Side.jack, "evasive").act(env, random.Random(0))
        if a >= 3 * S or not legal:
            return
        left = tf.moveTracker.maxMoves - tf.moveTracker.currentMove - 1
        home = tf.getJackGoal().idx
        if any(dist[b % S, home] <= left for b in legal):
            assert dist[a % S, home] <= left

    for seed in range(5):
        play(make(Side.jack, "evasive"), make(Side.police, "random"), seed, onJackTurn=check)


@pytest.mark.slow
def test_heuristic_police_catch_more_than_random_police():
    def arrests(police):
        envs = [
            play(make(Side.jack, "shortest_path"), make(Side.police, police), 300 + s, single_night=False)
            for s in range(20)
        ]
        return np.mean([e.infos[Side.jack]["outcome"] == Outcome.JACK_ARRESTED for e in envs])

    # whole games: the heuristic police's hideout belief narrows night after night
    assert arrests("heuristic") > arrests("random") + 0.3

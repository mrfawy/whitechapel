"""Policies (rl/policies): the interface, the scripted ones, making them by name,
and the league's opponent mix (PolicyMix)."""

import pickle
import random
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from agents import makePolicy
from rl.env import WhitechapelEnv
from rl.outcome import Outcome
from rl.policies import REGISTRY, Policy, PolicyMix, names
from rl.policies.game_view import GameView
from rl.side import Side
from rl.whole_game import playWholeGame
from tests.rl.fixed_policy import FixedPolicy
from training.league import matches

# the mix hands the game on to its member; a FixedPolicy never reads it
NO_GAME = cast(GameView, None)


def play(jack, police, seed, singleNight=True, onJackTurn=None) -> WhitechapelEnv:
    """A game between two policies (the env refuses an illegal action); the env at its end."""
    env = WhitechapelEnv(singleNight=singleNight)

    def onTurn(env, side):
        if side == Side.jack and onJackTurn:
            onJackTurn(env)

    playWholeGame(env, jack, police, seed, onTurn)
    return env


@pytest.mark.parametrize("side,name", [(s, n) for s in REGISTRY for n in names(s)])
def test_every_policy_implements_the_interface_and_plays_legal_whole_games(side, name):
    policy = makePolicy(side, name)
    assert isinstance(policy, Policy) and policy.side == side
    other = side.opponent
    for seed in range(3):
        mine, theirs = makePolicy(side, name), makePolicy(other, "random")
        jack, police = (mine, theirs) if side == Side.jack else (theirs, mine)
        env = play(jack, police, seed, singleNight=False)
        assert env.infos[Side.jack]["winner"] in (Side.jack, Side.police)


def test_unknown_policy_names_the_choices():
    with pytest.raises(ValueError, match="shortest_path"):
        makePolicy(Side.jack, "nope")


def test_only_policies_that_read_the_belief_say_so():
    assert makePolicy(Side.police, "heuristic").readsBelief
    assert not any(
        makePolicy(s, n).readsBelief for s in REGISTRY for n in names(s) if (s, n) != (Side.police, "heuristic")
    )


def test_shortest_path_jack_never_moves_away_from_home():
    gaps = []

    def check(env):
        tf = env.game.trackingFacade
        gaps.append(env.game.graphFacade.board.spotDistances[tf.getJackLoc().idx, tf.getJackGoal().idx])

    for seed in range(5):
        gaps.clear()
        play(makePolicy(Side.jack, "shortest_path"), makePolicy(Side.police, "random"), seed, onJackTurn=check)
        # police may block the way, but with no police in reach he gets closer
        assert gaps[-1] <= gaps[0]


@pytest.mark.slow
def test_scripted_jacks_beat_random_jack():
    wins = {}
    for name in ("random", "shortest_path"):
        envs = [play(makePolicy(Side.jack, name), makePolicy(Side.police, "random"), s) for s in range(20)]
        wins[name] = np.mean([e.infos[Side.jack]["winner"] == Side.jack for e in envs])
    assert wins["shortest_path"] > wins["random"] + 0.3


def beliefLogScore(wanderMix, games=30):
    """Mean log belief at Jack's real spot on his turns (higher is better)."""
    scores = []

    def check(env):
        tf = env.game.trackingFacade
        bt = tf.belief
        bt.wanderMix = wanderMix
        if bt.p is not None and tf.getMove() > 0:
            scores.append(np.log(bt.locBeliefVector()[tf.getJackLoc().idx]))

    for seed in range(games):
        play(makePolicy(Side.jack, "wander"), makePolicy(Side.police, "random"), seed, onJackTurn=check)
    return float(np.mean(scores))


@pytest.mark.slow
def test_belief_follows_a_wandering_jack():
    # B4: a Jack who hides where he's going (wanders, then heads home late) must
    # keep real probability on his true spot. A move model that assumes he always
    # heads home (wanderMix=0) scores clearly worse here.
    assert beliefLogScore(0.3) > beliefLogScore(0.0) + 0.15


def test_visited_share_is_the_share_of_particles_through_each_spot():
    env = WhitechapelEnv(singleNight=True)
    env.reset(seed=6)
    rng = random.Random(6)
    for _ in range(40):
        env.step(rng.choice(env.legalActions()))
    share = env.game.trackingFacade.belief.visitedShare()
    assert share.shape == (env.encoding.S,) and share.min() >= 0 and share.max() <= 1
    for loc in env.game.trackingFacade.publicRecord.crimeScenesTonight:
        assert share[loc.idx] == 1  # every imaginary Jack started there


def test_evasive_jack_keeps_his_hideout_reachable():
    dist = None

    def check(env):
        nonlocal dist
        tf, enc = env.game.trackingFacade, env.encoding
        dist = dist if dist is not None else env.game.graphFacade.board.spotDistances
        legal = [a for a in env.legalActions() if enc.isJackMove(a)]
        a = makePolicy(Side.jack, "evasive").act(env, random.Random(0))
        if not enc.isJackMove(a) or not legal:
            return
        left = tf.movesLeft() - 1
        home = tf.getJackGoal().idx
        if any(dist[enc.jackMoveSpot(b), home] <= left for b in legal):
            assert dist[enc.jackMoveSpot(a), home] <= left

    for seed in range(5):
        play(makePolicy(Side.jack, "evasive"), makePolicy(Side.police, "random"), seed, onJackTurn=check)


@pytest.mark.slow
def test_heuristic_police_catch_more_than_random_police():
    def arrests(police):
        envs = [
            play(makePolicy(Side.jack, "shortest_path"), makePolicy(Side.police, police), 300 + s, singleNight=False)
            for s in range(20)
        ]
        return np.mean([e.infos[Side.jack]["outcome"] == Outcome.JACK_ARRESTED for e in envs])

    # whole games: the heuristic police's hideout belief narrows night after night
    assert arrests("heuristic") > arrests("random") + 0.3


# ---------- PolicyMix: one of several policies per episode ----------


def plainNetwork(folder: Path, side: Side) -> Path:
    """A small network with random weights, saved as a checkpoint (needs the train group)."""
    pytest.importorskip("torch")
    from agents.checkpoint import Checkpoint  # torch only here: the other tests here run without it
    from agents.networks import NetworkSpec

    path = folder / f"plain-{side.value}.pt"
    Checkpoint.new(side, NetworkSpec(hidden=8), {"run": path.stem}).save(path)
    return path


def test_policy_mix_draws_one_member_per_episode_and_pickles():
    mix = PolicyMix([makePolicy(Side.police, "random"), makePolicy(Side.police, "heuristic")], [1, 3])
    assert mix.side == Side.police and mix.readsBelief and mix.weights == [0.25, 0.75]
    rng, seen = random.Random(0), set()
    for _ in range(40):
        mix.startEpisode(rng)
        seen.add(mix.current.name)
    assert seen == {"RandomPolicy", "HeuristicPolice"}
    assert pickle.loads(pickle.dumps(mix)).weights == [0.25, 0.75]


def test_policy_mix_draws_follow_the_weights():
    members = [FixedPolicy(Side.jack, i) for i in range(3)]
    mix = PolicyMix(members, [2, 3, 5])
    rng, counts = random.Random(1), [0, 0, 0]
    for _ in range(2000):
        mix.startEpisode(rng)
        counts[mix.act(NO_GAME, rng)] += 1
    assert [c / 2000 for c in counts] == pytest.approx([0.2, 0.3, 0.5], abs=0.035)
    assert [m.episodes for m in members] == counts  # only the drawn member starts an episode


def test_policy_mix_normalises_weights_and_never_draws_a_zero_weight():
    mix = PolicyMix([FixedPolicy(Side.police, 0), FixedPolicy(Side.police, 1)], [0, 7])
    assert mix.weights == [0.0, 1.0] and mix.name == "mix of 2"
    rng = random.Random(0)
    for _ in range(50):
        mix.startEpisode(rng)
        assert mix.act(NO_GAME, rng) == 1
    assert sum(PolicyMix([FixedPolicy(Side.jack, 0)] * 3, [0.1, 0.2, 0.3]).weights) == pytest.approx(1.0)


def test_policy_mix_is_reproducible_for_a_seed():
    def draws(seed):
        mix, rng = PolicyMix([FixedPolicy(Side.jack, i) for i in range(4)], [1, 1, 1, 1]), random.Random(seed)
        out = []
        for _ in range(30):
            mix.startEpisode(rng)
            out.append(mix.act(NO_GAME, rng))
        return out

    assert draws(3) == draws(3) and draws(3) != draws(4)


def test_policy_mix_rejects_bad_members():
    with pytest.raises(ValueError, match="one side"):
        PolicyMix([FixedPolicy(Side.jack, 0), FixedPolicy(Side.police, 0)], [1, 1])
    with pytest.raises(ValueError):
        PolicyMix([], [])
    with pytest.raises(ValueError):
        PolicyMix([FixedPolicy(Side.jack, 0)], [1, 2])


def test_policy_mix_reads_the_belief_iff_a_member_does(tmp_path):
    assert not PolicyMix([makePolicy(Side.police, "random")], [1]).readsBelief
    assert PolicyMix([makePolicy(Side.police, "random"), makePolicy(Side.police, "heuristic")], [9, 1]).readsBelief
    assert not PolicyMix([makePolicy(Side.jack, n) for n in names(Side.jack)], [1] * len(names(Side.jack))).readsBelief
    police = makePolicy(Side.police, str(plainNetwork(tmp_path, Side.police)))
    jack = makePolicy(Side.jack, str(plainNetwork(tmp_path, Side.jack)))
    assert PolicyMix([makePolicy(Side.police, "random"), police], [1, 1]).readsBelief
    assert not PolicyMix([makePolicy(Side.jack, "random"), jack], [1, 1]).readsBelief


def test_policy_mix_plays_real_games_and_pickles(tmp_path):
    net = makePolicy(Side.police, str(plainNetwork(tmp_path, Side.police)))
    mix = PolicyMix([makePolicy(Side.police, "heuristic"), net], [1, 1])
    copy = pickle.loads(pickle.dumps(mix))
    assert copy.weights == mix.weights and [m.name for m in copy.members] == [m.name for m in mix.members]
    assert copy.readsBelief and copy.side == Side.police
    res = matches.play(makePolicy(Side.jack, "shortest_path"), copy, games=2, seed=5)
    assert res.games == 2

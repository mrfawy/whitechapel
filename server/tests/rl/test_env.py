"""The PettingZoo env (doc/rl-review.md S6, R2, R5, B2, B3, B8)."""

import random

import numpy as np
import pytest
from pettingzoo.test import api_test

from commands.police_commands import PoliceActor
from components.track.belief.board_cache import distances
from rl.env import WhitechapelEnv
from rl.outcome import Outcome
from rl.reward_config import RewardConfig
from rl.side import Side


@pytest.fixture(scope="module")
def env():
    return WhitechapelEnv()


def play(env, seed, jack="random", police="random", maxSteps=5000):
    """Play one episode. Policies: 'random' or a function (env, legal) -> action."""
    rng = random.Random(seed)
    env.reset(seed=seed)
    trace, total = [], dict.fromkeys(env.possible_agents, 0.0)
    for agent in env.agent_iter(maxSteps):
        obs, reward, term, trunc, info = env.last()
        total[agent] += reward
        if term or trunc:
            env.step(None)
            continue
        legal = np.flatnonzero(obs["action_mask"])
        policy = jack if agent == Side.jack else police
        a = int(rng.choice(legal)) if policy == "random" else policy(env, legal)
        trace.append((agent, a))
        env.step(a)
    return trace, total, info


@pytest.mark.filterwarnings("ignore::UserWarning")  # style tips: dict obs, agent names
def test_pettingzoo_api(env):
    api_test(env, num_cycles=200)


def test_only_the_side_to_move_gets_legal_actions(env):  # B3
    env.reset(seed=0)
    for _ in range(60):
        agent = env.agent_selection
        other = Side.police if agent == Side.jack else Side.jack
        assert env.observe(agent)["action_mask"].sum() > 0
        assert env.observe(other)["action_mask"].sum() == 0
        env.step(int(np.flatnonzero(env.observe(agent)["action_mask"])[0]))


def test_illegal_action_raises(env):
    env.reset(seed=0)
    mask = env.observe(env.agent_selection)["action_mask"]
    with pytest.raises(ValueError):
        env.step(int(np.flatnonzero(mask == 0)[0]))


def test_jack_sees_no_beliefs_police_critic_gets_the_truth(env):  # B8, R5
    env.reset(seed=0)
    jack = env.observe(Side.jack)["observation"]
    police = env.observe(Side.police)["observation"]
    assert set(jack) == {"spots", "crossings", "globals"}
    assert set(police) == {"spots", "crossings", "globals", "privileged"}
    tf = env.game.trackingFacade
    assert police["privileged"]["jack_location"][tf.getJackLoc().idx] == 1
    assert police["privileged"]["hideout"][tf.getJackGoal().idx] == 1
    assert jack["spots"][tf.getJackLoc().idx, 0] == 1  # jack_here


@pytest.mark.parametrize("seed", range(8))
def test_random_games_end_zero_sum(env, seed):  # B2
    _, total, info = play(env, seed)
    assert info["outcome"] in {Outcome.JACK_ESCAPED, Outcome.JACK_ARRESTED, Outcome.JACK_OUT_OF_MOVES}
    assert info["winner"] == (Side.jack if info["outcome"] == Outcome.JACK_ESCAPED else Side.police)
    assert env.agents == []  # both agents terminated and stepped out


def test_outcome_reward_is_zero_sum():
    env = WhitechapelEnv(rewards=RewardConfig(jack_distance=0, police_distance=0, police_location=0, police_hideout=0))
    _, total, info = play(env, 3)
    assert total[Side.jack] == -total[Side.police] and abs(total[Side.jack]) == 1
    assert (total[Side.jack] > 0) == (info["winner"] == Side.jack)


def test_same_seed_same_game(env):
    a = play(env, 42)[0]
    b = play(env, 42)[0]
    assert a == b


def test_shaping_telescopes():  # R5: with gamma=1, total shaping = -phi(first decision)
    cfg = RewardConfig(outcome=0, police_location=0, police_hideout=0, gamma_jack=1.0)
    env = WhitechapelEnv(rewards=cfg)
    env.reset(seed=5)
    phi0 = env.potentials(Side.jack, env.game)
    _, total, _ = play(env, 5)
    assert total[Side.jack] == pytest.approx(-phi0, abs=1e-6)


def headHome(env, legal):
    enc, tf = env.encoding, env.game.trackingFacade
    if enc.DECLARE in legal:
        return enc.DECLARE
    goal = tf.getJackGoal().idx
    d = distances(env.game.graphFacade)
    return int(min(legal, key=lambda a: d[a % enc.S, goal] if a < enc.DECLARE else 99))


def standStillAndSearch(env, legal):
    enc = env.encoding
    tf = env.game.trackingFacade

    here = tf.getPoliceLocation(PoliceActor(actorType=tf.getActiveActor().actorType)).idx
    if here in legal:
        return here  # stay put (moving phase)
    searches = [a for a in legal if enc.C <= a < enc.C + enc.S]
    return int(searches[0])


def arrestJackIfAdjacent(env, legal):  # cheats with the truth: only to force an arrest
    enc = env.encoding
    arrest = enc.C + enc.S + env.game.trackingFacade.getJackLoc().idx
    return arrest if arrest in legal else int(legal[0])


def test_game_ends_right_at_the_arrest(env):
    for seed in range(30):
        trace, _, info = play(env, seed, police=arrestJackIfAdjacent)
        if info["outcome"] == Outcome.JACK_ARRESTED:
            assert trace[-1][0] == Side.police  # the arrest was the last action
            return
    pytest.fail("no arrest in 30 games")


def test_out_of_moves_ends_the_game(env):
    def avoidHome(env, legal):
        enc = env.encoding
        if enc.SKIP in legal:
            return enc.SKIP
        goal = env.game.trackingFacade.getJackGoal().idx
        safe = [a for a in legal if a % enc.S != goal]
        return int((safe or list(legal))[0])

    trace, _, info = play(env, 2, jack=avoidHome, police=standStillAndSearch)
    assert info["outcome"] == Outcome.JACK_OUT_OF_MOVES
    assert trace[-1][0] == Side.jack  # ended right after Jack's last move


def test_jack_escapes_all_nights(env):
    for seed in range(10):
        _, total, info = play(env, seed, jack=headHome, police=standStillAndSearch)
        if info["outcome"] == Outcome.JACK_ESCAPED:
            assert env.game.trackingFacade.getNight() == 3
            return
    pytest.fail("greedy Jack never escaped in 10 games")


def test_single_night_mode_ends_after_night_one():
    env = WhitechapelEnv(single_night=True)
    for seed in range(10):
        _, total, info = play(env, seed, jack=headHome, police=standStillAndSearch)
        if info["outcome"] == Outcome.JACK_ESCAPED_NIGHT:
            assert env.game.trackingFacade.getNight() == 1
            assert info["winner"] == Side.jack
            return
    pytest.fail("no night escape in 10 games")


def test_without_police_belief_the_game_is_the_same():
    # police_belief=False only skips the belief tracker; the game itself must not change
    def play(env):
        env.reset(seed=8)
        rng, trace = random.Random(8), []
        while not all(env.terminations.values()):
            a = rng.choice(env.legalActions())
            trace.append((env.agent_selection, a))
            env.step(a)
        return trace, env.infos[Side.jack]["outcome"]

    noShaping = RewardConfig(police_location=0.0, police_hideout=0.0)
    assert play(WhitechapelEnv(rewards=noShaping)) == play(WhitechapelEnv(police_belief=False))


def test_without_police_belief_nothing_may_read_it():
    env = WhitechapelEnv(police_belief=False)
    env.reset(seed=1)
    with pytest.raises(RuntimeError, match="belief tracking is off"):
        env.encoding.policeObservation(env.game)
    with pytest.raises(ValueError, match="reads the police belief"):
        WhitechapelEnv(police_belief=False, rewards=RewardConfig())


def test_jack_sees_the_distance_to_his_hideout():
    from rl.encoding import JACK_SPOT_FEATURES

    env = WhitechapelEnv()
    env.reset(seed=2)
    col = JACK_SPOT_FEATURES.index("hideout_distance")
    d = env.observe(Side.jack)["observation"]["spots"][:, col]
    tf = env.game.trackingFacade
    home, here = tf.getJackGoal().idx, tf.getJackLoc().idx
    assert d[home] == 0 and 0 < d[here] <= 1 and d.min() >= 0 and d.max() <= 1
    # a neighbour of the hideout is one step away: the smallest non-zero distance
    assert np.isclose(d[d > 0].min(), d[np.argsort(d)[1]])

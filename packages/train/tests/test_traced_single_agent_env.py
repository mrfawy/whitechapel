"""A learner's env with its games traced (train/traced_single_agent_env.py), as a PPO run's evaluations are with
telemetry on."""

import numpy as np

from whitechapel.core.observation_keys import ACTION_MASK
from whitechapel.telemetry.trace import Trace
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.single_agent_env import SingleAgentEnv
from whitechapel.train.traced_single_agent_env import TracedSingleAgentEnv
from whitechapel.train.weighted_opponent import WeightedOpponent

SPECS = ("greedy", "random")  # the chaser's mix


def runner(*, traced: bool) -> SingleAgentEnv:
    """The runner learning against an even mix of the chaser's bots, traced or not."""
    mix = PolicyMix.of(GAME, ToySide.chaser, [WeightedOpponent(spec) for spec in SPECS])
    if traced:
        return TracedSingleAgentEnv(GAME, ToySide.runner, mix, EnvSettings("full"), SPECS)
    return SingleAgentEnv(GAME, ToySide.runner, mix, EnvSettings("full"))


def play(env: SingleAgentEnv, games: int) -> list[tuple[bytes, float, bool]]:
    """`games` games of random runner moves after a seeded reset: what the learner saw at each step."""
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=4)
    seen = []
    while env.tally.games < games:
        obs, reward, done, _, _ = env.step(rng.choice(np.flatnonzero(obs[ACTION_MASK])))
        seen.append((obs["observation"]["cells"].tobytes(), reward, done))
        if done:
            obs, _ = env.reset()
    return seen


def test_a_traced_learners_games_name_the_learner_and_the_opponent_the_mix_drew():
    env = runner(traced=True)
    assert isinstance(env, TracedSingleAgentEnv)
    env.learner, env.trace = "evaluations/0.pt", Trace.of("eval-0", GAME)
    play(env, games=12)
    games = env.trace.games
    assert len(games) == env.tally.games and {game.players["runner"] for game in games} == {"evaluations/0.pt"}
    drawn = [sum(game.players["chaser"] == spec for game in games) for spec in SPECS]
    assert drawn == [tally.games for tally in env.tallies]


def test_a_traced_learner_sees_what_an_untraced_one_does():
    assert play(runner(traced=True), games=10) == play(runner(traced=False), games=10)

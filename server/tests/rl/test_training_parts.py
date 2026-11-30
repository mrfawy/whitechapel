"""Single-agent wrapper and networks (doc/rl-review.md R6.3, B6, R1, R5)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # needs the train group: uv sync --group train

from rl.side import Side
from rl.networks import Critic, MaskedActor, flatten, inputSize
from rl.single_agent import SingleAgentEnv


def batch(obs):
    """Add a batch dimension to a (nested) observation."""
    if isinstance(obs, dict):
        return {k: batch(v) for k, v in obs.items()}
    return np.asarray(obs)[None]


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_learner_only_sees_its_own_turns(side):
    env = SingleAgentEnv(side, single_night=True)
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(500):
        assert env.env.agent_selection == side and obs["action_mask"].sum() > 0
        obs, reward, done, trunc, info = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
        if done:
            assert info["jack_won"] in (0.0, 1.0) and info["outcome"] > 0
            assert abs(reward) >= 0.5  # the +-1 outcome is in the last reward
            return
    pytest.fail("episode didn't end")


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_actor_never_picks_illegal_actions(side):  # R1 safety net
    env = SingleAgentEnv(side)
    actor = MaskedActor(env.observation_space, env.action_space.n)
    obs, _ = env.reset(seed=2)
    for _ in range(50):
        logits, _ = actor(batch(obs))
        probs = torch.softmax(logits, dim=1)[0].detach().numpy()
        assert probs[obs["action_mask"] == 0].sum() < 1e-6
        a = torch.distributions.Categorical(logits=logits).sample().item()
        assert obs["action_mask"][a] == 1
        obs, _, done, _, _ = env.step(a)
        if done:
            obs, _ = env.reset()


def test_privileged_truth_reaches_the_police_critic_but_not_the_actor():  # R5
    env = SingleAgentEnv(Side.police)
    obs, _ = env.reset(seed=3)
    b = batch(obs)
    assert flatten(b).shape[1] == inputSize(env.observation_space)
    from rl.encoding import PRIVILEGED

    assert flatten(b, privileged=True).shape[1] == inputSize(env.observation_space) + len(PRIVILEGED) * 195
    # changing the hidden truth changes nothing for the actor
    actor = MaskedActor(env.observation_space, env.action_space.n)
    before, _ = actor(b)
    b["observation"]["privileged"]["jack_location"][:] = 1 - b["observation"]["privileged"]["jack_location"]
    after, _ = actor(b)
    assert torch.equal(before, after)
    assert Critic(env.observation_space)(b).shape == (1, 1)


def test_fixed_seed_replays_the_same_game():
    # the pipeline check (R6.1) needs every episode to be the same game
    env = SingleAgentEnv(Side.jack, fixedSeed=3, single_night=True)
    games = []
    for _ in range(3):
        obs, _ = env.reset(seed=None if not games else len(games))  # seeds are ignored
        start = {k: np.copy(v) for k, v in obs["observation"].items() if k != "privileged"}
        trace, done = [], False
        while not done:
            a = int(np.flatnonzero(obs["action_mask"])[0])  # the same Jack play each time
            obs, r, done, _, info = env.step(a)
            trace.append((a, round(float(r), 6)))
        games.append((start, trace, info["outcome"]))
    for start, trace, outcome in games[1:]:
        assert all(np.array_equal(start[k], games[0][0][k]) for k in start)
        assert trace == games[0][1] and outcome == games[0][2]


def test_checkpoint_round_trip_plays_legal_moves(tmp_path):
    from rl import checkpoints
    from rl.env import WhitechapelEnv
    from rl.policies import make
    from rl.policies.trained import TrainedPolicy
    import random

    env = WhitechapelEnv(single_night=True)
    actor = MaskedActor(env.observation_space(Side.jack), env.action_space(Side.jack).n, hidden=32)
    critic = Critic(env.observation_space(Side.jack), hidden=32)
    path = tmp_path / "run" / "best.pt"
    checkpoints.save(path, Side.jack, actor, critic, net="mlp", hidden=32, layers=0,
                     meta={"run": "test", "win_rate": 0.5})

    loaded, side, meta = checkpoints.loadActor(path)
    assert side == Side.jack and meta["win_rate"] == 0.5
    jack = make(Side.jack, str(path), greedy=True)
    assert isinstance(jack, TrainedPolicy) and not jack.readsBelief
    with pytest.raises(ValueError, match="plays jack"):
        make(Side.police, str(path))
    rng = random.Random(0)
    env.reset(seed=4)
    while not all(env.terminations.values()):
        agent = env.agent_selection
        a = jack.act(env, rng) if agent == Side.jack else rng.choice(env.legalActions())
        assert a in env.legalActions()
        env.step(a)


def test_render_draws_the_board(monkeypatch):
    pytest.importorskip("pygame")  # needs the ui group
    pytest.importorskip("scipy")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # no window
    from rl.env import WhitechapelEnv

    env = WhitechapelEnv(single_night=True, render_mode="human")
    env.reset(seed=1)
    for _ in range(5):
        env.step(env.legalActions()[0])
    assert env.ui is not None and env.ui.game is env.game
    env.close()


def test_opponents_are_checked_and_can_go_to_worker_processes(tmp_path):
    import pickle
    from rl import checkpoints
    from rl.policies import make

    with pytest.raises(ValueError, match="reads the police belief"):
        SingleAgentEnv(Side.jack, opponent=make(Side.police, "heuristic"), police_belief=False)
    with pytest.raises(ValueError, match="doesn't play police"):
        SingleAgentEnv(Side.jack, opponent=make(Side.jack, "evasive"))

    env = SingleAgentEnv(Side.police)
    space = env.env.observation_space(Side.jack)
    actor = MaskedActor(space, env.env.action_space(Side.jack).n, hidden=8)
    path = tmp_path / "jack.pt"
    checkpoints.save(path, Side.jack, actor, Critic(space, hidden=8), "mlp", 8, 0, {})
    jack = pickle.loads(pickle.dumps(make(Side.jack, str(path))))  # SubprocVectorEnv pickles opponents
    obs, _ = SingleAgentEnv(Side.police, opponent=jack).reset(seed=2)
    assert obs["action_mask"].sum() > 0


def jackHomeInOneStep() -> int:
    """A seed whose night 1 has Jack's murder spot next to his hideout."""
    from components.track.belief.board_cache import distances
    from rl.env import WhitechapelEnv

    env = WhitechapelEnv(single_night=True)
    for seed in range(3000):
        env.reset(seed=seed)
        tf = env.game.trackingFacade
        if distances(env.game.graphFacade)[tf.getJackLoc().idx, tf.getJackGoal().idx] == 1:
            return seed
    raise AssertionError("no such seed")


def test_an_episode_the_opponent_ends_before_the_learners_first_turn_is_counted_and_skipped():
    # Jack moves first: on a single night, shortest_path Jack next to his hideout
    # steps home and declares before the police ever decide. The learner gets a
    # game it can play; the lost one still counts in the evaluation tallies.
    from rl.policies import make

    env = SingleAgentEnv(Side.police, make(Side.jack, "shortest_path"), single_night=True)
    obs, _ = env.reset(seed=jackHomeInOneStep())
    assert not env.env.terminations[Side.police] and obs["action_mask"].any()
    assert env.finishedEpisodes == 1 and env.jackWins == 1
    env.step(int(np.flatnonzero(obs["action_mask"])[0]))  # and the game goes on


def test_a_fixed_game_that_ends_before_the_learners_first_turn_is_an_error():
    from rl.policies import make

    env = SingleAgentEnv(Side.police, make(Side.jack, "shortest_path"), fixedSeed=jackHomeInOneStep(),
                         single_night=True)
    with pytest.raises(RuntimeError, match="before the learner's first decision"):
        env.reset()

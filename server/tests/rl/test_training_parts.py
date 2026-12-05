"""Single-agent wrapper and networks (doc/rl-review.md R6.3, B6, R1, R5)."""

import pickle

import numpy as np
import pytest

pytest.importorskip("torch")  # needs the train group: uv sync --group train

import torch

import agents
from agents.checkpoint import Checkpoint
from agents.networks import Critic, MaskedActor, NetworkKind, NetworkSpec, batch, flatten, inputSize
from agents.trained_policy import TrainedPolicy
from core.metrics import WIN
from core.policy import Policy
from rl.encoding import PRIVILEGED
from rl.env import WhitechapelEnv
from rl.policies import make
from rl.reads import BELIEF
from rl.side import Side
from rl.whole_game import playWholeGame
from tests.present import present
from tests.rl.fixed_policy import FixedPolicy
from tests.rl.whitechapel import GAME, whitechapelEnv
from training.single_agent_env import SingleAgentEnv


def makePolicy(side: Side, spec: str, greedy: bool = False) -> Policy:
    return agents.makePolicy(GAME, side, spec, greedy)


def learner(side: Side, opponent: str = "random", episode: str = "game", fixedSeed: int | None = None):
    """`side` learning against the other side's `opponent`, as a training run's envs do."""
    return SingleAgentEnv(GAME, side, makePolicy(side.opponent, opponent), episode, fixedSeed)


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_learner_only_sees_its_own_turns(side):
    env = learner(side, episode="night")
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(500):
        assert env.env.agent_selection == side and obs["action_mask"].sum() > 0
        obs, reward, done, trunc, info = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
        if done:
            assert info["won"] in (0.0, 1.0) and env.tally.games == 1
            assert info["won"] == env.tally.rate(WIN, side)  # the info is the learner's
            assert abs(reward) >= 0.5  # the +-1 outcome is in the last reward
            return
        assert info == {"won": 0.0}  # the same keys on every step
    pytest.fail("episode didn't end")


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_actor_never_picks_illegal_actions(side):  # R1 safety net
    env = learner(side)
    actor = MaskedActor(env.observation_space, int(env.action_space.n))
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
    env = learner(Side.police)
    obs, _ = env.reset(seed=3)
    b = batch(obs)
    assert flatten(b).shape[1] == inputSize(env.observation_space)
    spots = whitechapelEnv(env).encoding.S
    assert flatten(b, privileged=True).shape[1] == inputSize(env.observation_space) + len(PRIVILEGED) * spots
    # changing the hidden truth changes nothing for the actor
    actor = MaskedActor(env.observation_space, int(env.action_space.n))
    before, _ = actor(b)
    b["observation"]["privileged"]["jack_location"][:] = 1 - b["observation"]["privileged"]["jack_location"]
    after, _ = actor(b)
    assert torch.equal(before, after)
    assert Critic(env.observation_space)(b).shape == (1, 1)


def test_fixed_seed_replays_the_same_game():
    # the pipeline check (R6.1) needs every episode to be the same game
    env = learner(Side.jack, episode="night", fixedSeed=3)
    games = []
    for _ in range(3):
        obs, _ = env.reset(seed=None if not games else len(games))  # seeds are ignored
        start = {k: np.copy(v) for k, v in obs["observation"].items() if k != "privileged"}
        trace, done = [], False
        while not done:
            a = int(np.flatnonzero(obs["action_mask"])[0])  # the same Jack play each time
            obs, r, done, _, info = env.step(a)
            trace.append((a, round(float(r), 6)))
        games.append((start, trace, info["won"]))
    for start, trace, won in games[1:]:
        assert all(np.array_equal(start[k], games[0][0][k]) for k in start)
        assert trace == games[0][1] and won == games[0][2]
    assert env.tally.games == 3 and env.tally.rate(WIN, Side.jack) in (0.0, 1.0)


def test_checkpoint_round_trip_plays_legal_moves(tmp_path):

    env = WhitechapelEnv(singleNight=True)
    path = tmp_path / "run" / "best.pt"
    spec = NetworkSpec(NetworkKind.mlp, hidden=32)
    Checkpoint.new(GAME, Side.jack, spec, {"run": "test", "win_rate": 0.5}).save(path)

    loaded = Checkpoint.load(path)
    assert loaded.side == "jack" and loaded.meta["win_rate"] == 0.5
    jack = makePolicy(Side.jack, str(path), greedy=True)
    assert isinstance(jack, TrainedPolicy) and not jack.reads
    with pytest.raises(ValueError, match="plays jack"):
        makePolicy(Side.police, str(path))
    game = playWholeGame(env, jack, make(Side.police, "random"), seed=4)  # the env refuses an illegal action
    assert game.actions and game.winner in Side


def test_the_env_draws_nothing():
    with pytest.raises(ValueError, match="draws nothing"):
        WhitechapelEnv(render_mode="human")  # a game is watched with make play
    env = WhitechapelEnv(singleNight=True)
    env.reset(seed=1)
    assert env.render_mode is None and env.render() is None
    env.close()


def test_opponents_are_checked_and_can_go_to_worker_processes(tmp_path):

    with pytest.raises(ValueError, match="doesn't play police"):
        SingleAgentEnv(GAME, Side.jack, makePolicy(Side.jack, "evasive"), "game")

    path = tmp_path / "jack.pt"
    Checkpoint.new(GAME, Side.jack, NetworkSpec(NetworkKind.mlp, hidden=8), {}).save(path)
    jack = pickle.loads(pickle.dumps(makePolicy(Side.jack, str(path))))  # SubprocVectorEnv pickles opponents
    env = SingleAgentEnv(GAME, Side.police, jack, "game")
    obs, _ = pickle.loads(pickle.dumps(env)).reset(seed=2)  # and the env itself, with its game
    assert obs["action_mask"].sum() > 0


def test_the_env_runs_what_the_learner_and_the_opponent_read_and_no_more():
    # the police observe the belief; a Jack learner runs it only for an opponent that reads it
    assert whitechapelEnv(learner(Side.police)).policeBelief
    assert not whitechapelEnv(learner(Side.jack)).policeBelief
    assert whitechapelEnv(learner(Side.jack, opponent="heuristic")).policeBelief
    reader = FixedPolicy(Side.police, 0, reads=frozenset({BELIEF}))
    assert whitechapelEnv(SingleAgentEnv(GAME, Side.jack, reader, "game")).policeBelief


def jackHomeInOneStep() -> int:
    """A seed whose night 1 has Jack's murder spot next to his hideout."""

    env = WhitechapelEnv(singleNight=True)
    for seed in range(3000):
        env.reset(seed=seed)
        tf = env.game.trackingFacade
        if env.game.graphFacade.board.spotDistances[present(tf.getJackLoc()).idx, present(tf.getJackGoal()).idx] == 1:
            return seed
    raise AssertionError("no such seed")


def test_an_episode_the_opponent_ends_before_the_learners_first_turn_is_counted_and_skipped():
    # Jack moves first: on a single night, shortest_path Jack next to his hideout
    # steps home and declares before the police ever decide. The learner gets a
    # game it can play; the lost one still counts in the evaluation tallies.

    env = learner(Side.police, opponent="shortest_path", episode="night")
    obs, _ = env.reset(seed=jackHomeInOneStep())
    assert not env.env.terminations[Side.police] and obs["action_mask"].any()
    assert env.tally.games == 1 and env.tally.winsOf(Side.jack) == 1
    env.step(int(np.flatnonzero(obs["action_mask"])[0]))  # and the game goes on


def test_a_fixed_game_that_ends_before_the_learners_first_turn_is_an_error():

    env = learner(Side.police, opponent="shortest_path", episode="night", fixedSeed=jackHomeInOneStep())
    with pytest.raises(RuntimeError, match="before the learner's first decision"):
        env.reset()
